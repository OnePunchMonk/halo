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

In text mode under the `hf` backend, base Halo tokenized each row with its own call inside `datasets.map`. That call
also computed character offsets nobody reads. Each worker wrote a shard, the shards were concatenated, and a second
pass read every row back into Python to drop rejected rows.

Steps 1 to 4 replaced this with a fork pool of Halo's own (`halo/data/pipeline/text_encode_pool.py`). Each worker
takes contiguous ranges of equal text bytes, 16 ranges per worker. It calls the Rust `encode_batch_fast` once per
range, leaves empty and non-string rows out, and returns Arrow columns that the parent writes to one file in row order.

Step 5 skips the pool when gigatoken, which is already in Halo's image, gives the tokenizer's exact ids on Halo's
probe texts, a text holding every added token, and the split's first 32 rows. One threaded gigatoken
`encode_batch` call then encodes the whole split (`halo/data/pipeline/text_bulk_encode.py`). If gigatoken cannot load
the tokenizer or differs on those checks, the pool runs.

Steps 6 to 8 cut the serial work left around gigatoken:
- When rows are not truncated, as on this row, row batching marks end-of-sequence positions with a 1-byte yes/no
  array and reuses one read-only buffer of ones for the attention mask, instead of building 7 temporary `int64`
  index arrays. The 25 batches run on threads.
- With caching off (`scratch_dataset_maps`), the result stays in memory as a `Dataset` built with a fingerprint,
  instead of a 525 MB Arrow file written and then deleted. Cached runs keep the atomic `ArrowWriter` path.
- A single local `.parquet` file up to 2 GiB loads with `pyarrow.parquet.read_table`, memory-mapped, on the pinned
  CPUs, with a fingerprint from its path, size and modification time (`halo/data/sources/loading.py`).
- `resolve_gigatoken_bulk_encoder` reads `tokenizer.json` directly and batches the reference probes
  (`halo/model_loading/tokenizer_backend.py`). With caching off, as on this row, it runs on a background thread
  while the texts are extracted.
- When gigatoken wins with caching off, the HF encoder's 17.3 MB `to_str()` and its SHA-256 are skipped
  (`halo/data/preprocessed/tokenization.py`).

**Disclosure:** on this row the config asks for `tokenizer_backend: hf`, and the encoder behind it is replaced by
gigatoken after the checks above. The token ids stay bit-identical: the batch digest of all 100,000 rows matched
base on every launch.

Ids, rows and order stay those of the per-row map, so the batch digest does not change. Slow tokenizers, the
gigatoken backend, chat and vision data keep the per-row map.

![Before and after](figures/tokenize.png)
![Steps 0 to 5](figures/steps.png)
![Steps 6 to 8](figures/followup_step6.png)

## Result

`compare.py run` on HF Jobs `cpu-performance` (32 vCPU, the row pins 16), base `db5cca3f` against head
`9355ef08`, 3 interleaved repeats per side. The whole sample goes from **3,715,507.5 to 27,831,053.7 text-tokens/s**,
a gain of **7.491x (+649.1%)**, outside noise. Every repeat passes `inputs`, `batch_digests`, `cold_launches` and
`whole_launch`. The median `tokenize_s` in the results file drops from 28.163 s to 3.760 s, and launch to exit drops
from 44.6 s to 20.3 s.

| Point | Base text-tokens/s | Head text-tokens/s | Speedup |
|---|---|---|---|
| whole sample | 3,715,507.5 | **27,831,053.7** | **7.491** |

Each step's speedup is against the base measured in that step's own run, so the ratios do not divide by the
3,715,507.5 above.

| Step | Text-tokens/s | vs base |
|---|---|---|
| Own fork pool (earlier submission, official run) | 7,054,214.6 | 1.850 |
| gigatoken bulk encode (Step 5, `c69390cb`, official run) | 19,623,595.6 | 5.113 |
| + fast `_row_batches`, direct parquet & `fingerprint` (Step 6, `bab0e310`, head-to-head run against Step 5) | 24,810,234.8 | 1.304x vs Step 5, which measured 19.03 M in that run |
| + overlap init ‖ texts, direct `tokenizer.json`, pinned PyArrow (Step 7, `29207e97`, official run) | 26,436,098.6 | 7.152 |
| + lazy `fast_text_encoder` & threaded `_row_batches` (Step 8, `9355ef08`, official run) | **27,831,053.7** | **7.491** |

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

What is left of the 20.3 s launch is mostly process start, imports, tokenizer load and digest hashing. Measured
on HF Jobs CPUs, not on the judges' machine.

## Acknowledgment

- Rules read and accepted by: @OnePunchMonk, 2026-12-04
