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
map's, so the batch digest does not change. Slow tokenizers, the gigatoken backend, chat and vision data keep the row map.

Where gigatoken is installed (it is in Halo's image) and gives the tokenizer's exact ids on Halo's equivalence probes,
every added token and the split's first 32 rows, the pool is skipped: one threaded gigatoken `encode_batch` call
encodes the whole split (`halo/data/pipeline/text_bulk_encode.py`), and numpy truncates, appends EOS and drops empty
rows on the flat ids before the same Arrow columns are written. If gigatoken cannot load the tokenizer or differs from it on those
checks, the pool runs.

![Before and after](figures/tokenize.png)

## Result

`compare.py run` on HF Jobs `cpu-performance` (32 vCPU, the row pins 16), base `db5cca3f` against head
`593212c0`, 3 interleaved repeats per side. The whole sample goes from 3,837,925.9 to 19,623,595.6 text-tokens/s,
a gain of 5.113 (+411.3%), outside noise. Every repeat passes inputs, batch_digests, cold_launches and
whole_launch; launch to exit drops from 43.7 s to 21.8 s.

| Point | Base text-tokens/s | Head text-tokens/s | Speedup |
|---|---|---|---|
| whole sample | 3,837,925.9 | 19,623,595.6 | 5.113 |

| Step | Text-tokens/s | vs base |
|---|---|---|
| Own fork pool (earlier submission, official run) | 7,054,214.6 | 1.850 |
| gigatoken bulk encode (this submission, official run) | 19,623,595.6 | 5.113 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

CPU only, 16 pinned CPUs, no GPU. About 2 minutes from an empty scratch root and HF cache.

## What it builds on

Halo, the `tokenizers` library it already uses, and gigatoken 0.9.0 with awkward, both already in Halo's image
(`public.ecr.aws/whitecircle/halo:hopper-1.3.0`). Nothing new is installed.

## Limits

Only text mode with a fast (Rust) HF tokenizer takes the new paths.

The code does not compare gigatoken with the HF tokenizer on every row. Before switching, it compares them on
Halo's fixed probe texts, a text holding every added token, and the split's first 32 rows; the remaining rows are
encoded by gigatoken alone. So a config that asks for `tokenizer_backend: hf` gets gigatoken's ids instead (logged at info level), and if
gigatoken differed on a row past those checks, Halo would not notice and would bake different ids.

For this row only, every row was checked, by the judge rather than by the code: `compare.py` compares the batch
digest of all 100,000 rows against base on every launch, and it matched on all of them. That says nothing about
other tokenizers or data.

What is left of the 21.8 s launch is mostly process start, imports, tokenizer and data load, not encoding. Measured
on HF Jobs CPUs, not on the judges' machine.

## Acknowledgment

- Rules read and accepted by: @OnePunchMonk, 2026-12-04
