# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): nemotron-3.5-lightning-tokenization-cpu16
- Best-use tracks: lovable (demo: https://halo-tokenization-opt-nemotron.lovable.app/)
- Team lead: @OnePunchMonk
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

In text mode under the `hf` backend, Halo tokenized each row with its own tokenizer call inside `datasets.map`,
which also computes character offsets nobody reads, wrote a shard per worker, concatenated the shards and then
read every row back into Python for the rejected-row filter. A fast tokenizer now encodes in a pool of its own
(`halo/data/pipeline/text_encode_pool.py`): forked workers each take a contiguous range of equal text bytes, 16
ranges per worker, call the Rust `encode_batch_fast` once per range, leave empty and non-string rows out, and
return Arrow list columns that the parent writes in order to one cache file. Ids, rows and order are the row
map's, so the batch digest does not change. Slow tokenizers, the gigatoken backend, chat and vision data keep the
row map.

![Before and after](figures/tokenize.png)

## Result

`compare.py run` on HF Jobs `cpu-performance` (32 vCPU, the row pins 16), base `db5cca3f` against head
`c72d780a`, 3 interleaved repeats per side. The whole sample goes from 3,813,742.2 to 7,054,214.6 text-tokens/s,
a gain of 1.850 (+85.0%), outside noise. Every repeat passes inputs, batch_digests, cold_launches and
whole_launch; launch to exit drops from 43.6 s to 30.6 s.

| Point | Base text-tokens/s | Head text-tokens/s | Speedup |
|---|---|---|---|
| whole sample | 3,813,742.2 | 7,054,214.6 | 1.850 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

CPU only, 16 pinned CPUs, no GPU. About 2 minutes from an empty scratch root and HF cache.

## What it builds on

Nothing beyond Halo and the `tokenizers` library it already uses.

## Limits

Only text mode with a fast (Rust) HF tokenizer takes the new path. About 94% of worker time is now the Rust
encoder, so further gains would have to come from inside the tokenizer. Measured on HF Jobs CPUs, not on the
judges' machine.

## Acknowledgment

- Rules read and accepted by: @OnePunchMonk, 2026-12-04
