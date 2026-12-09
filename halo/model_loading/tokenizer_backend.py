"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids."""

from __future__ import annotations

import importlib.metadata
import logging
import os
from typing import TYPE_CHECKING, Any, Literal, get_args

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

# Keys a bake's cache, since another gigatoken release may encode differently.
GIGATOKEN_VERSION = importlib.metadata.version("gigatoken") if gigatoken is not None else None

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_gigatoken_bulk_encoder(tokenizer: PreTrainedTokenizer, samples: list[str]) -> Any | None:
    """A ``gigatoken.Tokenizer`` whose ``encode_batch`` gives ``tokenizer``'s ids without special tokens on every
    equivalence probe and on ``samples`` (texts of the data it will encode), or None when gigatoken is not installed,
    cannot load the tokenizer or differs on one, so the caller keeps the HF encoder."""
    if gigatoken is None:
        return None
    source: Any = tokenizer
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, str):
        local_json = os.path.join(name_or_path, "tokenizer.json")
        if os.path.isfile(local_json):
            source = local_json
    try:
        encoder = gigatoken.Tokenizer(source)
    except Exception:
        if source is tokenizer:
            logger.info("gigatoken cannot load %s; encoding with the HF tokenizer.", name_or_path)
            return None
        try:
            encoder = gigatoken.Tokenizer(tokenizer)
        except Exception as exc:  # gigatoken refuses a tokenizer it cannot rebuild; the HF encoder still serves it
            logger.info("gigatoken cannot load %s (%s); encoding with the HF tokenizer.", name_or_path, exc)
            return None
    # Every added token, special or not, between words: where an encoder that splits them differently would show it.
    added = [token.content for token in tokenizer.added_tokens_decoder.values()]
    probes = [*_equivalence_probes(tokenizer), " text between ".join(added), *samples]
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    encode_batch_fast = getattr(backend_tokenizer, "encode_batch_fast", None)
    expected: list[list[int]] | None = None
    if encode_batch_fast is not None and getattr(backend_tokenizer, "truncation", None) is None:
        try:
            expected = [enc.ids for enc in encode_batch_fast(probes, add_special_tokens=False)]
        except Exception:  # fall back to the HF tokenizer's per-text call
            expected = None
    if expected is None:
        expected = [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in probes]
    actual = encoder.encode_batch(probes, parallel=True).to_list()
    if expected != actual:
        logger.warning("gigatoken differs from %s on a probe; encoding with the HF tokenizer.", tokenizer.name_or_path)
        return None
    logger.info("Encoding text with gigatoken (ids matched %s on %d probes).", tokenizer.name_or_path, len(probes))
    return encoder


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor
