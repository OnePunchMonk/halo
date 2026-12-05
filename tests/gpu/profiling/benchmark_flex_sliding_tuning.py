#!/usr/bin/env python
"""Hopper tiles for Gemma 4's sliding layers (16 query / 8 KV heads, head_dim 256, window 1,024, bf16): the production
``flex_sliding_attention`` call, forward and forward plus backward, under each candidate ``kernel_options``, with each
candidate's output and gradient gap to FlexAttention's default tiles.

    python tests/gpu/profiling/benchmark_flex_sliding_tuning.py --output flex_sliding_tuning.json
"""

import argparse
import itertools
import math
from unittest.mock import patch

import torch

from halo.hardware import is_hopper_gpu
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.sdpa_flex_sliding import flex_sliding_attention
from tests.common.attention_stubs import causal_attention
from tests.common.numerics import fro_rel_err
from tests.gpu.profiling.measurement import gpu_state, peak_and_seconds, run_record, write_record

HEADS, KV_HEADS, DIM, WINDOW = 16, 8, 256, 1024
PARITY_SEQ = 2048
# Against mem-efficient SDPA, the bound of the production shape's own test (test_sdpa_flex_sliding.py).
PARITY_MAX = 2e-2
REPEAT_SECONDS = 0.3
SEED = 0
# The tiles of the SM100 tuning, whose gap to the default on this architecture is itself a result.
SM100_TILES = {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
FORWARD_TILES = ((64, 64), (128, 64), (128, 128))
BACKWARD_TILES = ((32, 64, 64, 32), (64, 64, 64, 64), (64, 128, 128, 64))
WARPS_AND_STAGES = ((4, 2), (4, 3), (8, 2))


def _candidates() -> dict[str, dict[str, int] | None]:
    candidates: dict[str, dict[str, int] | None] = {"default": None}
    candidates["sm100"] = {**SM100_TILES, "num_warps": 8, "num_stages": 2}
    for (block_m, block_n), (m1, n1, m2, n2), (warps, stages) in itertools.product(
        FORWARD_TILES, BACKWARD_TILES, WARPS_AND_STAGES
    ):
        name = f"f{block_m}x{block_n}_b{m1}x{n1}x{m2}x{n2}_w{warps}s{stages}"
        candidates[name] = {
            "BLOCK_M": block_m,
            "BLOCK_N": block_n,
            "BLOCK_M1": m1,
            "BLOCK_N1": n1,
            "BLOCK_M2": m2,
            "BLOCK_N2": n2,
            "num_warps": warps,
            "num_stages": stages,
        }
    return candidates


def _inputs(seq: int) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cuda").manual_seed(SEED)

    def leaf(heads: int) -> torch.Tensor:
        return torch.randn(1, heads, seq, DIM, device="cuda", generator=generator, dtype=torch.bfloat16)

    positions = torch.arange(seq, device="cuda")
    mask = ((positions[None] <= positions[:, None]) & (positions[:, None] - positions[None] < WINDOW))[None, None]
    return leaf(HEADS), leaf(KV_HEADS), leaf(KV_HEADS), leaf(HEADS), mask


def _attend(q, k, v, mask):
    module = causal_attention(HEADS, KV_HEADS, DIM, sliding_window=WINDOW)
    out, _ = flex_sliding_attention(module, q, k, v, mask, scaling=1.0, sliding_window=WINDOW)
    return out


def _forward_backward(q, k, v, grad, mask):
    leaves = [t.detach().requires_grad_() for t in (q, k, v)]
    out = _attend(*leaves, mask)
    out.backward(grad.transpose(1, 2))
    return out.detach(), [leaf.grad for leaf in leaves]


def _parity_reference() -> tuple[torch.Tensor, list[torch.Tensor]]:
    q, k, v, grad, mask = _inputs(PARITY_SEQ)
    leaves = [t.detach().requires_grad_() for t in (q, k, v)]
    expected = torch.nn.functional.scaled_dot_product_attention(
        leaves[0],
        leaves[1].repeat_interleave(HEADS // KV_HEADS, 1),
        leaves[2].repeat_interleave(HEADS // KV_HEADS, 1),
        attn_mask=mask,
        scale=1.0,
    )
    expected.backward(grad)
    return expected.transpose(1, 2).detach(), [leaf.grad for leaf in leaves]


def _parity_gap(reference: tuple[torch.Tensor, list[torch.Tensor]]) -> float:
    q, k, v, grad, mask = _inputs(PARITY_SEQ)
    out, grads = _forward_backward(q, k, v, grad, mask)
    return max(
        fro_rel_err(out, reference[0]),
        *(fro_rel_err(got, want) for got, want in zip(grads, reference[1], strict=True)),
    )


def _point(seq: int, repeats: int) -> dict:
    q, k, v, grad, mask = _inputs(seq)
    leaves = [t.detach().requires_grad_() for t in (q, k, v)]

    def forward() -> None:
        with torch.no_grad():
            _attend(q, k, v, mask)

    def forward_backward() -> None:
        out = _attend(*leaves, mask)
        out.backward(grad.transpose(1, 2))
        for leaf in leaves:
            leaf.grad = None

    forward_timing = peak_and_seconds(forward, repeats=repeats, repeat_seconds=REPEAT_SECONDS)
    both_timing = peak_and_seconds(forward_backward, repeats=repeats, repeat_seconds=REPEAT_SECONDS)
    forward_s, both_s = forward_timing["seconds_summary"]["median"], both_timing["seconds_summary"]["median"]
    return {
        "forward_ms": forward_s * 1e3,
        "backward_ms": (both_s - forward_s) * 1e3,
        "forward_backward_ms": both_s * 1e3,
    }


def _geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="JSON file, rewritten after each candidate")
    parser.add_argument("--seqs", type=int, nargs="+", default=(2048, 8192, 32768))
    parser.add_argument("--repeats", type=int, default=5, help="Timed repeats per point; each is one sample")
    args = parser.parse_args()

    if not is_hopper_gpu():
        raise SystemExit("the sweep patches the Hopper table, which only Hopper reads")
    torch.cuda.set_device(0)
    record = {**run_record(), "rows": []}
    reference = _parity_reference()
    for name, options in _candidates().items():
        row = {"candidate": name, "options": options}
        try:
            with patch.object(sdpa_flex_sliding, "_SM90_SLIDING_KERNEL_OPTIONS", options):
                torch._dynamo.reset()
                row["parity_gap"] = _parity_gap(reference)
                row["points"] = {seq: _point(seq, args.repeats) for seq in args.seqs}
            row["state"] = gpu_state()
        except Exception as error:  # a tile set the kernel rejects (resources, shape rules) is a result
            row["error"] = f"{type(error).__name__}: {str(error).splitlines()[0][:160]}"
        record["rows"].append(row)
        write_record(args.output, record)
        torch.cuda.empty_cache()
        print(
            f"  {name:>34}  {row.get('error') or {s: round(p['forward_backward_ms'], 2) for s, p in row['points'].items()}}",
            flush=True,
        )

    baseline = record["rows"][0]["points"]
    for row in record["rows"][1:]:
        row["parity_ok"] = "parity_gap" in row and row["parity_gap"] < PARITY_MAX
        if "points" in row and row["parity_ok"]:
            row["geomean_speedup_forward_backward"] = _geomean(
                [baseline[s]["forward_backward_ms"] / p["forward_backward_ms"] for s, p in row["points"].items()]
            )
    write_record(args.output, record)
    ranked = sorted(
        (r for r in record["rows"] if "geomean_speedup_forward_backward" in r),
        key=lambda r: -r["geomean_speedup_forward_backward"],
    )
    for row in ranked[:5]:
        print(
            f"  top {row['candidate']}: {row['geomean_speedup_forward_backward']:.3f}x, parity gap {row['parity_gap']:.4f}"
        )


if __name__ == "__main__":
    main()
