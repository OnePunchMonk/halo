# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep8
- Best-use tracks: modal, lovable
- Team lead: @OnePunchMonk
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

At EP8, Halo gives EP rank `r` the experts `[16r, 16r+16)`. A trained router favours a few experts, so one GPU
gets about 1.6x the mean token load and every MoE combine waits for it. Halo now counts each layer's routing for
two steps, fits a balanced placement, and moves the experts with their weights, grads and AdamW state to new slots
(`halo/distributed/expert_parallel/moe_layer/placement.py`). The router still picks the same logical experts; one
gather maps them to slots before the DeepEP dispatch. Saves and exports move the experts back first, so
checkpoints stay canonical. Four smaller changes: the Gemma 4 router reads its per-expert scale through a one-hot
matmul instead of an index (same forward, faster backward), the LM head projects only label-supervised positions,
SM90 gets its own sliding-window FlexAttention tiles, and AdamWBF16 batches its kernel launches on SM90.

![High-level change: expert load per GPU, before and after, and how rebalancing runs](figures/high-level.png)

![Low-level changes: the code before and after for each of the five changes](figures/low-level.png)

The per-GPU bars in the first figure are illustrative. The 1.59x and 1.00x figures are the busiest rank's load
over the mean, averaged over the 30 MoE layers, as the run logs them.

## Result

`compare.py run` on one node of 8x H200 (Modal), base `db5cca3f` against head `1e8fcee6`, UltraChat 200k, seed
42, 25 steps, 3 interleaved repeats per side. The geometric mean over the 7 points both sides fit goes from
5,831.7 to 7,278.5 tokens/s/GPU, a gain of 1.248 (+24.8%). All 7 points are outside noise, and every repeat
passes finite_loss, batch_digests, order, data, step1_loss, loss_band and loss_mean.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup |
|---|---|---|---|
| seq 1k, batch 1 | 2,713.2 | 3,138.6 | 1.157 |
| seq 1k, largest batch that fits (8) | 7,847.8 | 8,844.5 | 1.127 |
| seq 2k, batch 1 | 4,687.5 | 5,569.5 | 1.188 |
| seq 2k, largest batch that fits (5) | 8,389.2 | 9,851.4 | 1.174 |
| seq 4k, batch 1 | 6,480.2 | 7,983.9 | 1.232 |
| seq 4k, largest batch that fits (2) | 7,007.5 | 9,539.4 | 1.361 |
| seq 8k, batch 1 | 6,032.8 | 9,329.4 | 1.546 |
| seq 8k, largest batch that fits (1) | 6,032.8 | 9,329.4 | 1.546 |
| seq 16k, batch 1 and largest batch | does not fit | does not fit | - |
| seq 32k, batch 1 and largest batch | does not fit | does not fit | - |

No point is slower. Peak memory is the same or lower on every point.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep8 --point 8192x1
```

8 GPUs, measured on H200, about 2.5 minutes per launch. The full row is
`compare.py run gemma4-26b-a4b-sft-ep8 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`, about 3.5 hours with the
max-batch probes.

## What it builds on

Nothing beyond Halo itself. The placement fit is a plain greedy assignment written for this change.

## Limits

- The placement is fitted once, on the first two steps. A run whose routing drifts later keeps that placement.
- A run resumed past step 2 keeps the canonical placement, so it loses the gain until a fresh run.
- Rebalancing stays off under expert tensor parallelism, expert LoRA, frozen expert banks and pipeline
  parallelism. It is on by default only for Gemma 4; `HALO_EP_REBALANCE=0` turns it off.
- The gain is smallest at short sequences (1.13x to 1.19x at 1k and 2k), where the step is short and
  dominated by fixed costs, not by expert imbalance.
- 16k and 32k do not fit on 8x H200 with or without the change. Measured on H200 only.

## Acknowledgment

- Rules read and accepted by: @OnePunchMonk, 2026-12-04
