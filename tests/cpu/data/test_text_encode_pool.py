#!/usr/bin/env python
"""Text mode over a fast tokenizer encodes in Halo's own pool: its rows, ids, order and types must be the per-row map's,
the rejected rows left out, at any worker count and with truncation on or off."""

import dataclasses

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.text_rows import build_text_row_processor, fast_text_encoder
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

_CORPUS = [f"document {i} holds {'many ' * (i % 13)}words and digits {i * 7919} ending here." for i in range(400)]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the encode under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerFast:
    """A small byte-level BPE trained on the corpus, so ids are real merges, not one id per character."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.train_from_iterator(_CORPUS, trainers.BpeTrainer(vocab_size=600, special_tokens=["<eos>"]))
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")


def _expected_ids(tokenizer, texts, max_length, truncate):
    process = build_text_row_processor(tokenizer, max_length, append_eos=True, truncate=truncate)
    rows = [process({"text": text}) for text in texts]
    return [row["input_ids"] for row in rows if any(row["attention_mask"])]


@pytest.mark.parametrize("num_proc", [1, 3])
@pytest.mark.parametrize("pack_sequences", [True, False])
def test_the_pool_bakes_the_per_row_maps_rows(tokenizer, num_proc, pack_sequences):
    texts = ["", None, *_CORPUS[:150], "", *_CORPUS[150:]]
    dataset = Dataset.from_dict({"text": texts, "id": list(range(len(texts)))})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=12, num_proc=num_proc, pack_sequences=pack_sequences
    )

    tokenized = tokenize_dataset(dataset, tokenizer, config)

    expected = _expected_ids(tokenizer, texts, 12, truncate=not pack_sequences)
    assert tokenized["input_ids"] == expected
    assert tokenized["attention_mask"] == [[1] * len(ids) for ids in expected]
    assert tokenized.column_names == ["input_ids", "attention_mask"]
    assert str(tokenized.features["input_ids"].feature.dtype) == "int32"
    if not pack_sequences:
        assert max(map(len, tokenized["input_ids"])) == 12
    else:
        assert max(map(len, tokenized["input_ids"])) > 12


def test_a_tokenizer_left_truncating_encodes_whole_and_stays_as_it_was(tokenizer):
    tokenizer.backend_tokenizer.enable_truncation(max_length=3)
    try:
        encoder, _ = fast_text_encoder(tokenizer)
        assert encoder.truncation is None
        assert tokenizer.backend_tokenizer.truncation is not None
        assert (
            encoder.encode(_CORPUS[12], add_special_tokens=False).ids
            == tokenizer(_CORPUS[12], add_special_tokens=False, truncation=False)["input_ids"]
        )
    finally:
        tokenizer.backend_tokenizer.no_truncation()


def test_every_row_rejected_still_fails_loud(tokenizer):
    dataset = Dataset.from_dict({"text": ["", "", None]})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=2)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(dataset, tokenizer, config)


def test_an_empty_split_bakes_no_rows(tokenizer):
    dataset = Dataset.from_dict({"text": []})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=2)
    assert len(tokenize_dataset(dataset, tokenizer, config)) == 0


def test_without_eos_and_under_another_text_field(tokenizer):
    texts = [None, *_CORPUS[:40]]
    dataset = Dataset.from_dict({"body": texts})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", text_field="body", append_eos=False, max_length=9, num_proc=2
    )

    tokenized = tokenize_dataset(dataset, tokenizer, config)

    process = build_text_row_processor(tokenizer, 9, text_field="body", append_eos=False, truncate=True)
    rows = [process({"body": text}) for text in texts]
    assert tokenized["input_ids"] == [row["input_ids"] for row in rows if any(row["attention_mask"])]
    assert tokenizer.eos_token_id not in {ids[-1] for ids in tokenized["input_ids"]}


def test_fewer_rows_than_chunks_keeps_every_row_in_order(tokenizer):
    dataset = Dataset.from_dict({"text": _CORPUS[:2]})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=64, num_proc=4)

    assert tokenize_dataset(dataset, tokenizer, config)["input_ids"] == _expected_ids(tokenizer, _CORPUS[:2], 64, True)


def test_a_second_bake_reads_the_first_ones_rows(tokenizer):
    dataset = Dataset.from_dict({"text": _CORPUS[:60]})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=10, num_proc=2)

    first = tokenize_dataset(dataset, tokenizer, config)
    second = tokenize_dataset(dataset, tokenizer, config)
    longer = tokenize_dataset(dataset, tokenizer, dataclasses.replace(config, max_length=11))

    assert second.cache_files == first.cache_files
    assert second["input_ids"] == first["input_ids"]
    assert longer.cache_files != first.cache_files
    assert max(map(len, longer["input_ids"])) == 11


def test_a_missing_text_column_names_the_field(tokenizer):
    dataset = Dataset.from_dict({"content": ["words"]})
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=1)
    with pytest.raises(ValueError, match="no 'text' column"):
        tokenize_dataset(dataset, tokenizer, config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
