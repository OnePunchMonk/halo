# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: none
- Team lead: @OnePunchMonk
- Branch of the public fork that holds the final code: opt-nemotron-sft

## What changed and why

We combined six targeted optimizations for Nemotron 3.5 Lightning full SFT at EP=8 on H100 (`sm_90`):

1. **Fused Mamba-2 SSD kernels (`halo/kernels/mamba_ssd/`, `halo/models/families/nemotron_h.py`)**: Replaced the eager Mamba-2 scan during unpacked CUDA training with vendored fused `causal_conv1d` + Triton SSD chunk scan + gated group RMSNorm (`conv_scan_gated_norm`), recomputing `x, B, C` in backward to reduce activation memory while keeping `in_proj`/`out_proj` adapter-compatible.
2. **Multi-tensor `AdamWBF16` launch on `sm_90` (`halo/optimizers/adamw_bf16.py`)**: Added `(9, 0)` to `_MULTI_TENSOR_LAUNCH_CAPABILITIES`, stepping up to 256 BF16 parameters per Triton launch instead of one launch per tensor.
3. **Shared-expert overlap by default (`halo/distributed/expert_parallel/families/nemotron_h.py`, `moe_layer/layer.py`)**: Enabled `SHARED_OVERLAP_BY_DEFAULT = True` for Nemotron-H so the shared-expert FFN runs concurrently with DeepEP dispatch (`HALO_EP_SHARED_OVERLAP` still overrides).
4. **Fused Triton `relu2` (`halo/kernels/fused_glu.py`, `families/nemotron_h.py`)**: Replaced eager `F.relu(x).square()` in `EPNemotronHMoELayer._expert_activation` with a bit-exact fused Triton autograd op saving only `x` for backward.
5. **DeepEP arena headroom (`halo/distributed/expert_parallel/deepep/capacity.py`)**: Lowered `ARENA_HEADROOM` from `1.5` to `1.1` to trim over-allocation at large token counts while keeping single-build headroom for growing sequences.
6. **Async bounded-inflight EP grad hooks (`halo/distributed/grad_reduce.py`, `moe_layer/grad_sync.py`, `trainers/parallelism/grad_sync.py`)**: Switched per-parameter replicated EP grad hooks to `async_op=True` (capped at 4 live fp32 buffers and drained via autograd `queue_callback`) to overlap NCCL all-reduces with backward compute.

## Result

Measured on **8× NVIDIA H100 80GB HBM3** (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, row `nemotron-3.5-lightning-sft-ep8`, `seed: 42`, `repeats: 1` alternating base `db5cca3f` vs head after warm-up):

- **Geometric mean across the 5 paired points**: `5,039.4` → **`7,662.2 tokens/s/GPU`** (**1.5205× faster**)
- `1024×1`: `2,714.4` → **`3,033.5 tokens/s/GPU`** (**1.118×**)
- `2048×1`: `4,531.2` → **`6,040.7 tokens/s/GPU`** (**1.333×**)
- `4096×1`: `5,800.2` → **`9,731.6 tokens/s/GPU`** (**1.678×**)
- `8192×1`: `6,617.6` → **`11,808.0 tokens/s/GPU`** (**1.784×**)
- `16384×1`: `6,884.2` → **`12,542.6 tokens/s/GPU`** (**1.822×**)
- `32768×1`: Base OOM → Head **`11,123.5 tokens/s/GPU`** (`65.70 GiB` peak alloc)
- `1024×32` (dataset max batch at 1024): Base OOM → Head **`12,725.0 tokens/s/GPU`** (`65.48 GiB` peak alloc)
- `2048×24`, `4096×12`, `8192×6`, `16384×3` (49,152 tokens/GPU): Both base and head OOM on 80 GB H100.

All 5 paired points matched batch digests identically and stayed well within loss tolerances (max step-1 `|Δ| = 0.00186`, max step-25 `|Δ| = 0.00127` / `0.131%`). 184/184 in-image CPU unit tests passed; `fused_relu2` passed bit-exact (`0.0` max diff fwd and bwd in bf16).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

Requires **8× H100 80GB** on one node (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) after building data with `compare.py data nemotron-3.5-lightning-sft-ep8`; takes about 12 minutes from an empty cache (weights download and compile on the first launch, ~2 minutes per launch once weights are cached).

## What it builds on

- Vendored Apache-2.0 Mamba-2 SSD Triton kernels from `https://github.com/state-spaces/mamba` (`halo/kernels/mamba_ssd/`).

## Limits

- Measured at 1 repeat per side; a full 3-repeat `compare.py run` is needed for official 3-repeat variance bars.
- 49,152-token max-batch points (`2048×24`, `4096×12`, `8192×6`, `16384×3`) still OOM on 80 GB H100 for both base and head (fitting them requires H200/B200/B300 or selective activation checkpointing / allocator changes).
- Fused Mamba-2 SSD path applies to unpacked, unpadded, uncached CUDA training with `silu` activation; packed or cached calls fall back to the eager scan.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @OnePunchMonk, 2026-12-10
