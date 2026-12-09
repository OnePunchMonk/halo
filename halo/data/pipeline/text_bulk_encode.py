"""Raw-text encoding in one gigatoken call: the encoder threads the whole split in Rust and returns flat ids with row
offsets, which numpy truncates, extends with EOS and cuts into Arrow list columns written in row order. The same
rows and ids as the per-row map, without a Python list per row."""

import hashlib
import os
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Features, is_caching_enabled
from datasets.arrow_writer import ArrowWriter

try:
    import awkward
except ImportError:
    awkward = None

# Rows per written batch: bounds the index arrays numpy builds for one batch.
_ROWS_PER_BATCH = 4096


def _kept_texts(column: pa.ChunkedArray) -> list[str]:
    """The non-empty strings of ``column`` in row order: what the per-row map does not reject."""
    if pa.types.is_dictionary(column.type):
        column = column.cast(column.type.value_type)
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return []
    kept = pc.and_(pc.is_valid(column), pc.greater(pc.binary_length(column), 0))
    return pc.filter(column, pc.fill_null(kept, False)).to_pylist()


def _build_row_batch(
    offsets: np.ndarray,
    flat: np.ndarray,
    first: int,
    last: int,
    *,
    eos_id: int | None,
    cap: int,
    truncate: bool,
    ones_buf: np.ndarray | None = None,
) -> tuple[pa.RecordBatch, np.ndarray]:
    """Build one Arrow RecordBatch for rows ``[first, last)``."""
    extra = 0 if eos_id is None else 1
    starts = offsets[first:last]
    ends = offsets[first + 1 : last + 1]
    lengths = ends - starts
    # As ``ids[:cap]`` slices, a negative cap included.
    keep = (np.minimum(lengths, cap) if cap >= 0 else np.maximum(lengths + cap, 0)) if truncate else lengths
    kept = keep + extra > 0
    starts, keep = starts[kept], keep[kept]
    row_offsets = np.zeros(len(keep) + 1, dtype=np.int64)
    np.cumsum(keep + extra, out=row_offsets[1:])
    if row_offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError(
            f"Rows {first}-{first + len(lengths)} hold {int(row_offsets[-1])} token ids, past the int32 offsets of "
            f"an Arrow list column. Lower _ROWS_PER_BATCH so each batch holds fewer."
        )
    if not truncate and bool(kept.all()):
        # Every row kept and untruncated: the batch is one contiguous slice of ``flat``.
        seg = flat[int(offsets[first]) : int(offsets[last])]
        if eos_id is None:
            ids = np.ascontiguousarray(seg, dtype=np.int32)
        else:
            ids = np.empty(int(row_offsets[-1]), dtype=np.int32)
            is_eos = np.zeros(len(ids), dtype=bool)
            is_eos[row_offsets[1:] - 1] = True
            ids[is_eos] = eos_id
            ids[~is_eos] = seg
    else:
        ids = np.empty(int(row_offsets[-1]), dtype=np.int32)
        # Each kept id moves by its row's shift: the row's output start minus its source start.
        starts32 = starts.astype(np.int32)
        keep32 = keep.astype(np.int32)
        row_offsets32 = row_offsets.astype(np.int32)
        source_starts = np.repeat(starts32, keep32)
        within_row = np.arange(len(source_starts), dtype=np.int32) - np.repeat(
            np.cumsum(keep32) - keep32, keep32
        )
        ids[np.repeat(row_offsets32[:-1], keep32) + within_row] = flat[source_starts + within_row]
        if eos_id is not None:
            ids[row_offsets32[1:] - 1] = eos_id
    if ones_buf is None or len(ones_buf) < len(ids):
        ones_buf = np.ones(len(ids), dtype=np.int8)
    list_offsets = pa.array(row_offsets.astype(np.int32))
    batch = pa.record_batch(
        {
            "input_ids": pa.ListArray.from_arrays(list_offsets, pa.array(ids)),
            "attention_mask": pa.ListArray.from_arrays(list_offsets, pa.array(ones_buf[: len(ids)])),
        }
    )
    return batch, ones_buf


def _row_batches(
    offsets: np.ndarray, flat: np.ndarray, *, eos_id: int | None, cap: int, truncate: bool
) -> Iterator[pa.RecordBatch]:
    """``input_ids`` and ``attention_mask`` batches of the encoded rows, each truncated to ``cap`` when ``truncate``,
    then given ``eos_id``; a row left with no ids is dropped, as the per-row map drops it."""
    rows = len(offsets) - 1
    ones_buf: np.ndarray | None = None
    for first in range(0, rows, _ROWS_PER_BATCH):
        last = min(first + _ROWS_PER_BATCH, rows)
        batch, ones_buf = _build_row_batch(
            offsets, flat, first, last, eos_id=eos_id, cap=cap, truncate=truncate, ones_buf=ones_buf
        )
        yield batch


def _build_all_row_batches(
    offsets: np.ndarray,
    flat: np.ndarray,
    *,
    eos_id: int | None,
    cap: int,
    truncate: bool,
    workers: int,
) -> list[pa.RecordBatch]:
    """Build all RecordBatches in row order, using threads when multiple batches and workers are available."""
    rows = len(offsets) - 1
    ranges = [(first, min(first + _ROWS_PER_BATCH, rows)) for first in range(0, rows, _ROWS_PER_BATCH)]
    if workers <= 1 or len(ranges) <= 1:
        return list(_row_batches(offsets, flat, eos_id=eos_id, cap=cap, truncate=truncate))
    extra = 0 if eos_id is None else 1
    max_tokens = max(int(offsets[last] - offsets[first]) + (last - first) * extra for first, last in ranges)
    shared_ones = np.ones(max_tokens, dtype=np.int8)
    with ThreadPoolExecutor(max_workers=min(8, workers, len(ranges))) as pool:
        return list(
            pool.map(
                lambda r: _build_row_batch(
                    offsets, flat, r[0], r[1], eos_id=eos_id, cap=cap, truncate=truncate, ones_buf=shared_ones
                )[0],
                ranges,
            )
        )


def _write_batches(batches: Iterator[pa.RecordBatch], features: Features, cache_file_name: str) -> None:
    """Every batch in order into one Arrow file, written to a temporary name first so no reader sees half of it."""
    partial = f"{cache_file_name}.partial-{os.getpid()}"
    writer = ArrowWriter(features=features, path=partial)
    try:
        for batch in batches:
            writer.write_table(pa.Table.from_batches([batch]))
        writer.finalize()
    except BaseException:
        writer.close()
        os.remove(partial)
        raise
    writer.close()
    os.replace(partial, cache_file_name)


def extract_kept_texts(dataset: Dataset, text_field: str) -> list[str]:
    """The non-empty strings of ``dataset[text_field]`` in row order."""
    if not len(dataset):
        return []
    if getattr(dataset, "_indices", None) is None:
        return _kept_texts(dataset.data.column(text_field))
    return _kept_texts(dataset.select_columns(text_field).with_format("arrow")[:][text_field])


def build_bulk_text_encode_operation(
    dataset: Dataset,
    encoder: Any,
    features: Features,
    *,
    eos_id: int | None,
    max_length: int,
    text_field: str,
    truncate: bool,
    prefetched_texts: list[str] | None = None,
) -> Callable[..., Dataset]:
    """The work :func:`coordinated_dataset_operation` runs: encode every row of ``dataset`` with gigatoken's
    ``encode_batch`` into ``cache_file_name``, or load that file when an earlier rank or run wrote it. ``eos_id`` None
    appends none. A row with non-string or empty text, or no ids, is left out, as the per-row map leaves it."""
    cap = max_length - 1 if eos_id is not None else max_length

    def run(*, num_proc: int | None, load_from_cache_file: bool, cache_file_name: str) -> Dataset:
        if load_from_cache_file and os.path.exists(cache_file_name):
            return Dataset.from_file(cache_file_name)
        texts = extract_kept_texts(dataset, text_field) if prefetched_texts is None else prefetched_texts
        encoded = awkward.to_packed(encoder.encode_batch(texts, parallel=bool(num_proc and num_proc > 1)))
        layout = awkward.to_layout(encoded)
        offsets = np.asarray(layout.offsets.data, dtype=np.int64)
        flat = np.asarray(layout.content.data)
        if flat.size and flat.dtype != np.int32 and int(flat.max()) > np.iinfo(np.int32).max:
            raise ValueError(f"gigatoken returned id {int(flat.max())}, past the int32 input_ids column.")
        batches = _build_all_row_batches(
            offsets, flat, eos_id=eos_id, cap=cap, truncate=truncate, workers=num_proc or 1
        )
        if not is_caching_enabled():
            fingerprint = hashlib.md5(cache_file_name.encode()).hexdigest()
            return Dataset(pa.Table.from_batches(batches, schema=features.arrow_schema), fingerprint=fingerprint)
        _write_batches(iter(batches), features, cache_file_name)
        return Dataset.from_file(cache_file_name)

    return run
