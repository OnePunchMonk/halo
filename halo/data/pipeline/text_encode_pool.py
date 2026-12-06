"""Raw-text encoding in a pool of its own: each forked worker encodes a contiguous range of rows into the Arrow list
columns, and the parent writes them in row order. Skips what ``Dataset.map`` adds around a cheap batched function: a
cache file per worker, the shards' concatenation and the Python lists of every row."""

import itertools
import multiprocessing
import os
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Features
from datasets.arrow_writer import ArrowWriter

# Chunks per worker, cut at equal text bytes, so no worker is left encoding while the rest wait.
_CHUNKS_PER_WORKER = 16

# Set in the parent before the fork and read by the workers, which inherit it: nothing is pickled to them.
_fork_state: dict[str, Any] = {}


def _encode_range(bounds: tuple[int, int]) -> pa.RecordBatch:
    """The kept rows of ``bounds`` as the ``input_ids`` and ``attention_mask`` list columns."""
    start, end = bounds
    state = _fork_state
    texts = state["dataset"][start:end][state["text_field"]].to_pylist()
    texts = [text for text in texts if isinstance(text, str) and text]
    eos_id, cap, truncate = state["eos_id"], state["cap"], state["truncate"]
    rows = []
    for encoding in state["encoder"].encode_batch_fast(texts, add_special_tokens=False):
        ids = encoding.ids
        if truncate and len(ids) > cap:
            ids = ids[:cap]
        if eos_id is not None:
            ids.append(eos_id)
        if ids:
            rows.append(ids)
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    np.cumsum(np.fromiter(map(len, rows), dtype=np.int64, count=len(rows)), out=offsets[1:])
    total = int(offsets[-1])
    if total > np.iinfo(np.int32).max:
        raise ValueError(
            f"Rows {start}-{end} hold {total} token ids, past the int32 offsets of an Arrow list column. "
            f"Raise _CHUNKS_PER_WORKER so each chunk holds fewer."
        )
    flat = np.fromiter(itertools.chain.from_iterable(rows), dtype=np.int32, count=total)
    list_offsets = pa.array(offsets.astype(np.int32))
    return pa.record_batch(
        {
            "input_ids": pa.ListArray.from_arrays(list_offsets, pa.array(flat)),
            "attention_mask": pa.ListArray.from_arrays(list_offsets, pa.array(np.ones(total, dtype=np.int8))),
        }
    )


def _byte_balanced_bounds(column: pa.ChunkedArray, pieces: int) -> list[tuple[int, int]]:
    """``pieces`` contiguous row ranges of about equal text bytes, none empty; by row count for a non-string column."""
    total = len(column)
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        weights = pc.fill_null(pc.binary_length(column), 0).to_numpy().astype(np.int64) + 1
    else:
        weights = np.ones(total, dtype=np.int64)
    cumulative = np.cumsum(weights)
    targets = cumulative[-1] * np.arange(1, pieces) / pieces
    cuts = np.unique(np.searchsorted(cumulative, targets, side="right"))
    edges = [0, *(int(cut) for cut in cuts if 0 < cut < total), total]
    return list(itertools.pairwise(edges))


def _write_chunks(chunks: Iterable[pa.RecordBatch], features: Features, cache_file_name: str) -> None:
    """Every chunk in order into one Arrow file, written to a temporary name first so no reader sees half of it."""
    partial = f"{cache_file_name}.partial-{os.getpid()}"
    writer = ArrowWriter(features=features, path=partial)
    try:
        for batch in chunks:
            writer.write_table(pa.Table.from_batches([batch]))
        writer.finalize()
    except BaseException:
        writer.close()
        os.remove(partial)
        raise
    writer.close()
    os.replace(partial, cache_file_name)


def build_text_encode_operation(
    dataset: Dataset,
    encoder: Any,
    features: Features,
    *,
    eos_id: int | None,
    max_length: int,
    text_field: str,
    truncate: bool,
) -> Callable[..., Dataset]:
    """The work :func:`coordinated_dataset_operation` runs: encode every row of ``dataset`` into ``cache_file_name``,
    or load that file when an earlier rank or run wrote it. ``eos_id`` None appends none. A row with non-string or
    empty text, or no ids, is left out, as the per-row map's rejection and filter leave it."""
    cap = max_length - 1 if eos_id is not None else max_length

    def run(*, num_proc: int | None, load_from_cache_file: bool, cache_file_name: str) -> Dataset:
        if load_from_cache_file and os.path.exists(cache_file_name):
            return Dataset.from_file(cache_file_name)
        arrow_rows = dataset.with_format("arrow")
        bounds = []
        if len(dataset):
            bounds = _byte_balanced_bounds(arrow_rows[:][text_field], max(1, (num_proc or 1) * _CHUNKS_PER_WORKER))
        if _fork_state:
            raise RuntimeError("A text encode pool is already running in this process; runs cannot nest.")
        try:
            # Safe to fork: Halo turns tokenizers' parallelism off at import, so the encoder holds no Rust thread pool.
            _fork_state.update(
                dataset=arrow_rows,
                text_field=text_field,
                encoder=encoder,
                eos_id=eos_id,
                cap=cap,
                truncate=truncate,
            )
            if num_proc and bounds:
                pool = multiprocessing.get_context("fork").Pool(min(num_proc, len(bounds)))
                try:
                    chunks = pool.imap(_encode_range, bounds)
                    _write_chunks(chunks, features, cache_file_name)
                    pool.close()
                finally:
                    pool.terminate()
                    pool.join()
            else:
                _write_chunks(map(_encode_range, bounds), features, cache_file_name)
        finally:
            _fork_state.clear()
        return Dataset.from_file(cache_file_name)

    return run
