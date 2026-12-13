# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: lovable (`https://triple-panel-sync-sprint.lovable.app/`)
- Team lead: @OnePunchMonk
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

We removed ten independent bottlenecks in Halo's full-model BF16 weight-sync path (`gpt-oss-20b`, 41.8 GB, EP=2 to `vLLM 0.32.0`):

1. **Direct EP2 gather (`halo/runtime/collectives.py`)**: Replaced 64 MiB windowed `dist.reduce(SUM)` with a single `nccl_safe_broadcast` per tensor for 2-rank EP groups and skipped destination-only windows for `ep_size > 2`, cutting EP gather traffic in half (35.6 GB to 17.8 GB) and reducing 720 NCCL calls to 72.
2. **Zero-copy ownership handoff (`halo/trainers/grpo/rollout/weight_push.py`)**: Passed `owned=True` for freshly gathered experts and materialized DTensors (unwrapping `DTensor.to_local()`), eliminating 41.8 GB of redundant snapshot copies on the forwarding GPU.
3. **6 GiB default chunk budget (`halo/weight_sync/chunking.py`)**: Decoupled chunk size from `PACKED_BUFFER_BYTES` (1 GiB to 6 GiB default, 3 packed buffers per stream), fitting four full MoE layers per chunk, cutting `/update_weights` HTTP RPCs from about 55 to about 7, and saturating both vLLM packed streams.
4. **Side-stream expert re-interleaving (`halo/distributed/expert_parallel/moe_layer/gather.py`, `halo/models/moe/expert_layout.py`)**: Moved `to_hub_expert_tensors` onto the gather side stream and replaced two stride-2 slice writes in `interleave_gate_up` with single-pass `torch.stack(...).reshape(...)`.
5. **Host-sync and polling cleanup (`halo/weight_sync/update_stream.py`, `halo/weight_sync/transport/bounded_waits.py`)**: Skipped redundant post-quiesce `complete_snapshots()` host syncs, short-circuited empty `scope_co_load_groups`, and replaced fixed 1 ms poll sleeps with 50 us to 1 ms adaptive backoff.
6. **HTTP keep-alive (`halo/weight_sync/clients/base.py`)**: Replaced per-RPC `requests.request` with a persistent zero-retry `requests.Session`.
7. **Reusable packed byte arena (`halo/weight_sync/staging.py`, `halo/weight_sync/clients/vllm.py`)**: Replaced per-chunk `torch.empty` allocations in `PackedChunkStager` with a reusable byte arena gated by CUDA reader completion events (`staged.add_reader`), removing repeated allocator churn.
8. **1-chunk-ahead async declare & send pipelining (`halo/weight_sync/clients/base.py`)**: Overlapped chunk `N+1` EP gather and staging on the trainer with chunk `N`'s `/update_weights` HTTP RPC and NCCL broadcast on CUDA sync devices.
9. **Parallel pre-gather `interleave_gate_up` (`halo/distributed/expert_parallel/moe_layer/gather.py`)**: Interleaved each EP rank's local 16 experts in parallel before the EP gather, halving rank 0 interleave work, cutting gate/up collectives from two to one per layer, and making `to_hub_expert_tensors` zero-copy for `gate_up_proj`.
10. **Fast-start 1 GiB chunk-0 flush (`halo/weight_sync/clients/base.py`)**: Capped the synchronous replayable chunk 0 to one packed buffer (1 GiB) on CUDA syncs so the engine opens immediately after `embed_tokens` and all 24 MoE layers ride in pipelined async chunks.

## Result

Measured on 3× H100 80 GB SXM5 (full NV18 NVSwitch: vLLM 0.32.0 on GPU 0, EP=2 trainer on GPUs 1–2, `unsloth/gpt-oss-20b-BF16` rev `cc89b3e7fd423253264883a80a4fa5abc619649f`, `flex_attention`, 1×1):

- **Steady-state median sync (6 GiB default)**: `0.7471 s` to **`0.3996 s`** (**1.870× faster**, −46.5%, 56.0 to **104.6 GB/s**)
- **Step 1 sync (6 GiB default)**: `0.9514 s` to **`0.6483 s`** (**1.468× faster**, −31.9%)
- **4 GiB chunk budget (`HALO_WEIGHT_SYNC_CHUNK_MB=4096`)**: `0.7471 s` to **`0.4276 s`** (1.747× faster, 35.99 / 41.19 GiB peak)
- **Exact parity**: `test_weight_push_exact.py --family gpt_oss --backend vllm --ep-size 2` passed (`0.0` max diff across all 411 tensors on unchanged and restored pushes). 113/113 in-image CPU unit tests passed.

On an earlier 3× H100 PCIe host (PHB between vLLM GPU 0 and NV12 trainer pair GPUs 2–3), the Phase 1 checkpoint (`ec270159`, optimizations 1–6) reduced steps 3–20 median sync from `1.7404 s` to `1.3557 s` (1.284× faster, −22.1%).

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --output_dir=/tmp/halo-gptoss-sync
```

Requires 3 GPUs on one node (1 vLLM server + 2 EP=2 trainer GPUs; H200/B200 for full-FT online GRPO, or direct 20-push `sync_weights_to_client` on 80 GB H100). This is the trainer launch line of the reference row `gpt-oss-20b-weight-sync-ep2`; the full run fits on H200 or B200, not on 80 GB H100. The numbers above come from a direct 20-push `sync_weights_to_client` benchmark on 3x H100 SXM5, which is not the row's full training run; the timing script for it was not kept, so only its result files (`competition/artifacts/h100-sync/`) are included. A 20-push comparison takes about 5 minutes once images and model are cached.

## What it builds on

Nothing beyond Halo 1.3.x (`f46dfdbb0bd1217101ed308fd449485d0602d01e`).

## Limits

- Full-FT `gpt-oss-20b-online-grpo-ep2` (`use_peft: false`, `AdamWBF16`) needs ~77.9 GB per rank for parameters, gradients, and optimizer states alone, so it OOMs on 80 GB H100s; our H100 measurement is a 1×1 direct 20-push `sync_weights_to_client` run rather than a 3×3 full-FT online GRPO run.
- Rank 0 peak allocated memory during sync increases from `26.59 GiB` to `41.43 GiB` (+14.84 GiB; reserved `28.34 GiB` to `45.36 GiB`) at the 6 GiB default chunk budget; set `HALO_WEIGHT_SYNC_CHUNK_MB=4096` (`0.4276 s`, `35.99 / 41.19 GiB`) or `1024` to reduce the staging footprint.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @OnePunchMonk, 2026-12-04
