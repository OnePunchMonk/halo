# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: lovable (demo: https://huggingface.co/spaces/OnePunchMonk101010/halo-tokenization-mistral)
- Team lead: @OnePunchMonk
- Branch of the public fork that holds the final code: opt-mistral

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
encodes the whole split (`halo/data/pipeline/text_bulk_encode.py`). If gigatoken cannot load the tokenizer or differs
from it on those checks, the pool runs.

Follow-up Steps 6–8 removed the remaining serial wrapper around gigatoken:
- Contiguous untruncated batches replace 7 `int64` index-scatter arrays with a 1-byte boolean EOS mask and a shared
  read-only `attention_mask` ones buffer built across threads (`halo/data/pipeline/text_bulk_encode.py`).
- Under disabled caching (`scratch_dataset_maps`), bulk encode returns an in-memory `Dataset(..., fingerprint=...)`
  instead of writing and deleting a 525 MB Arrow file; cached runs keep the atomic `ArrowWriter` path.
- Single local `.parquet` inputs (<= 2 GiB) load directly via `pyarrow.parquet.read_table(use_threads=True, memory_map=True)`
  with PyArrow threads pinned to `os.sched_getaffinity(0)` and a deterministic `fingerprint` passed at `Dataset` init
  (`halo/data/sources/loading.py`).
- `resolve_gigatoken_bulk_encoder` loads local `tokenizer.json` directly, batches HF reference probes with
  `encode_batch_fast` (when truncation is unset) and `parallel=True` (`halo/model_loading/tokenizer_backend.py`), and
  runs concurrently on a background thread with `extract_kept_texts` while deferring `fast_text_encoder`'s 17.3 MB
  `to_str()` + SHA-256 when gigatoken wins in scratch mode (`halo/data/preprocessed/tokenization.py`).

![Before and after](figures/tokenize.png)
![Steps 6-8: Cutting the serial wrapper around gigatoken](figures/followup_step6.png)

## Result

`compare.py run` on HF Jobs `cpu-performance` (32 vCPU, the row pins 16), base `db5cca3f` against head
`b4f04a12`, 3 interleaved repeats per side. The whole sample goes from **3,861,295.3 to 26,236,100.1 text-tokens/s**,
a gain of **6.795x (+579.5%)**, outside noise. Every repeat passes `inputs`, `batch_digests`, `cold_launches` and
`whole_launch`; `tokenize_s` drops from 27.100 s to 3.988 s, and launch to exit drops from 43.5 s to 20.6 s.
The full output is `competition/results/mistral-small-4-tokenization-cpu16.json`. An earlier run of the same row,
before the last doc-only commits, measured 3,815,688.2 to 26,641,288.5 (6.982x); the 2.7% gap between the two is
run-to-run variation on shared HF CPUs.

| Point | Base text-tokens/s | Head text-tokens/s | Speedup |
|---|---|---|---|
| whole sample | 3,861,295.3 | **26,236,100.1** | **6.795** |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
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

What is left of the 20.6 s launch is mostly process start, imports, tokenizer load and digest hashing. Measured
on HF Jobs CPUs, not on the judges' machine.

## Acknowledgment

- Rules read and accepted by: @OnePunchMonk, 2026-12-04
