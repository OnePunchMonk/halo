#!/usr/bin/env python
"""The AdamWBF16 step at Gemma 4 26B-A4B's per-rank parameter shapes on one GPU, one tensor per launch against many:
step time, launches, and whether every launch width leaves the weights and both moments bit for bit as one tensor per
launch does.

    python tests/gpu/profiling/benchmark_adamw_launch.py --output adamw_launch.json
"""

import argparse
import time
from unittest.mock import patch

import torch
from transformers import AutoConfig, AutoModelForImageTextToText

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.models import GEMMA4_26B_A4B
from tests.gpu.profiling.measurement import gpu_state, run_record, summarize, write_record

EP_SIZE = 8
DP_SIZE = 8
STEPS = 12
WARMUP_STEPS = 3
SEED = 0
EXPERT_NDIM = 3
LAUNCH_WIDTHS = (1, 16, 64, 256)


def _rank_shapes() -> list[tuple[str, tuple[int, ...]]]:
    """Each parameter as one rank holds it: routed experts split over the EP group, the rest's first dimension over the
    data-parallel shards."""
    config = AutoConfig.from_pretrained(GEMMA4_26B_A4B)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config)
    shapes = []
    for name, parameter in model.named_parameters():
        split = EP_SIZE if parameter.ndim == EXPERT_NDIM and "experts" in name else DP_SIZE
        shapes.append((name, (-(-parameter.shape[0] // split), *parameter.shape[1:])))
    return shapes


def _run(width: int, shapes, weights0, grads, reference: list[list[torch.Tensor]] | None) -> tuple[dict, list]:
    """The step's timings and whether the weights and both moments equal ``reference`` tensor for tensor (``None``
    makes this run the reference), with the final tensors for a later width to compare against."""
    parameters = [torch.nn.Parameter(w.clone()) for w in weights0]
    for parameter, grad in zip(parameters, grads, strict=True):
        parameter.grad = grad
    # One tensor per launch is the capability table's answer off the listed architectures.
    capabilities = frozenset() if width == 1 else adamw_bf16._MULTI_TENSOR_LAUNCH_CAPABILITIES
    with (
        patch.object(adamw_bf16, "_MULTI_TENSOR_LAUNCH_CAPABILITIES", capabilities),
        patch.object(adamw_bf16, "_MAX_TENSORS_PER_LAUNCH", max(width, 1)),
    ):
        adamw_bf16._tensors_per_launch.cache_clear()
        optimizer = AdamWBF16([(name, p) for (name, _), p in zip(shapes, parameters, strict=True)], lr=1e-4)
        host_ms, device_ms = [], []
        for step in range(STEPS):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            began = time.perf_counter()
            start.record()
            optimizer.step()
            end.record()
            torch.cuda.synchronize()
            if step >= WARMUP_STEPS:
                host_ms.append((time.perf_counter() - began) * 1e3)
                device_ms.append(start.elapsed_time(end))
        adamw_bf16._tensors_per_launch.cache_clear()
    states = [optimizer.state[p] for p in parameters]
    final = [[p.data for p in parameters], [s["exp_avg"] for s in states], [s["exp_avg_sq"] for s in states]]
    equal = reference is None or all(
        torch.equal(got, want)
        for got_group, want_group in zip(final, reference, strict=True)
        for got, want in zip(got_group, want_group, strict=True)
    )
    result = {"host_step_ms": summarize(host_ms), "device_step_ms": summarize(device_ms), "bitwise_equal": equal}
    snapshot = [[t.clone() for t in group] for group in final] if reference is None else []
    del optimizer, parameters, states, final
    torch.cuda.empty_cache()
    return result, snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="JSON file, rewritten after each width")
    parser.add_argument("--widths", type=int, nargs="+", default=LAUNCH_WIDTHS)
    args = parser.parse_args()
    if 1 not in args.widths:
        raise SystemExit("the comparison is against width 1; include it")

    torch.cuda.set_device(0)
    shapes = _rank_shapes()
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    weights0 = [torch.randn(shape, device="cuda", generator=generator, dtype=torch.bfloat16) for _, shape in shapes]
    grads = [
        torch.randn(shape, device="cuda", generator=generator, dtype=torch.bfloat16) * 1e-2 for _, shape in shapes
    ]
    record = {**run_record(), "parameters": len(shapes), "elements": sum(w.numel() for w in weights0), "rows": []}
    reference = None
    for width in sorted(args.widths):
        result, snapshot = _run(width, shapes, weights0, grads, reference)
        reference = reference or snapshot
        row = {"width": width, **result, "state": gpu_state()}
        record["rows"].append(row)
        write_record(args.output, record)
        print(
            f"  width {width:>3}  host {row['host_step_ms']['median']:8.2f} ms  "
            f"device {row['device_step_ms']['median']:8.2f} ms  bitwise={row['bitwise_equal']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
