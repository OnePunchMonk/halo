#!/usr/bin/env python
"""Gemma 4's patches: the router routes and weighs bit for bit as upstream's, and the supervised-rows head gives
upstream's loss and gradients without logits."""

import pytest
import torch
from transformers.models.gemma4 import Gemma4Config, modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.families import gemma4
from tests.common.models import TINY_GEMMA4_MOE_CONFIG

TOKENS = 64


def _router(dtype: torch.dtype) -> modeling_gemma4.Gemma4TextRouter:
    torch.manual_seed(0)
    config = Gemma4TextConfig(**{**TINY_GEMMA4_MOE_CONFIG, "num_experts": 16, "top_k_experts": 4})
    router = modeling_gemma4.Gemma4TextRouter(config).to(dtype)
    with torch.no_grad():
        router.per_expert_scale.uniform_(0.5, 1.5)
        # A trained router's skew: two experts take most tokens, the case the patch exists for.
        router.proj.weight[:2] += 1.0
    return router


def _run(forward, router, hidden):
    router.zero_grad(set_to_none=True)
    leaf = hidden.clone().requires_grad_()
    probabilities, weights, index = forward(router, leaf)
    (probabilities.sum() + (weights * torch.arange(1, weights.shape[-1] + 1)).sum()).backward()
    grads = {name: p.grad.clone() for name, p in router.named_parameters()}
    return probabilities.detach(), weights.detach(), index, grads, leaf.grad


@pytest.fixture
def stock_forwards(monkeypatch):
    """Upstream's router and composite forwards, both classes left patched for the test and restored after it."""
    classes = (modeling_gemma4.Gemma4TextRouter, modeling_gemma4.Gemma4ForConditionalGeneration)
    stock = [cls.forward for cls in classes]
    for cls, forward in zip(classes, stock, strict=True):
        monkeypatch.setattr(cls, "forward", forward)
    gemma4.apply_gemma4_patches()
    assert all(cls.forward is not forward for cls, forward in zip(classes, stock, strict=True))
    return stock


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_routing_matches_upstream_bitwise_and_gradients_match(stock_forwards, dtype):
    router = _router(dtype)
    hidden = torch.randn(TOKENS, router.hidden_size, dtype=dtype)
    want = _run(stock_forwards[0], router, hidden)
    got = _run(modeling_gemma4.Gemma4TextRouter.forward, router, hidden)
    for got_tensor, want_tensor in zip(got[:3], want[:3], strict=True):
        assert torch.equal(got_tensor, want_tensor)
    assert got[3].keys() == want[3].keys()
    # The scale's gradient sums the same terms in another order.
    tolerance = {"rtol": 1e-6, "atol": 1e-6} if dtype == torch.float32 else {"rtol": 1e-2, "atol": 1e-2}
    for name, want_grad in want[3].items():
        torch.testing.assert_close(got[3][name], want_grad, **tolerance, msg=name)
    torch.testing.assert_close(got[4], want[4], **tolerance)


def _composite() -> modeling_gemma4.Gemma4ForConditionalGeneration:
    torch.manual_seed(0)
    text = {**TINY_GEMMA4_MOE_CONFIG, "final_logit_softcapping": 30.0, "pad_token_id": 0}
    config = Gemma4Config(text_config=text, vision_config=None, audio_config=None)
    return modeling_gemma4.Gemma4ForConditionalGeneration(config).train()


def _batch(masked_prefix: int) -> dict:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(1, TINY_GEMMA4_MOE_CONFIG["vocab_size"], (2, 24), generator=generator)
    labels = input_ids.clone()
    labels[:, :masked_prefix] = LABEL_IGNORE_INDEX
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}


def _step(forward, model, batch: dict, **extra):
    model.zero_grad(set_to_none=True)
    output = forward(model, **batch, **extra)
    output.loss.backward()
    return output, {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("num_items_in_batch", [None, torch.tensor(17)], ids=["mean", "normalizer"])
def test_the_supervised_rows_head_matches_upstreams_loss_and_gradients(stock_forwards, num_items_in_batch):
    model, batch = _composite(), _batch(masked_prefix=9)
    patched = modeling_gemma4.Gemma4ForConditionalGeneration.forward
    got, got_grads = _step(patched, model, batch, num_items_in_batch=num_items_in_batch)
    want, want_grads = _step(stock_forwards[1], model, batch, num_items_in_batch=num_items_in_batch)
    assert got.logits is None and want.logits is not None
    torch.testing.assert_close(got.loss, want.loss, rtol=1e-5, atol=1e-6)
    assert got_grads.keys() == want_grads.keys()
    for name, want_grad in want_grads.items():
        torch.testing.assert_close(got_grads[name], want_grad, rtol=1e-4, atol=1e-6, msg=name)
    supervised = batch["labels"][:, 1:] != LABEL_IGNORE_INDEX
    accuracy = ((want.logits[:, :-1].argmax(-1) == batch["labels"][:, 1:]) & supervised).sum() / supervised.sum()
    torch.testing.assert_close(got.token_accuracy, accuracy)


def test_eval_no_grad_and_tuple_calls_keep_upstreams_forward(stock_forwards):
    model, batch = _composite(), _batch(masked_prefix=9)
    patched = modeling_gemma4.Gemma4ForConditionalGeneration.forward
    with torch.no_grad():
        assert patched(model, **batch).logits is not None
    assert patched(model.eval(), **batch).logits is not None
    assert isinstance(patched(model.train(), **batch, return_dict=False), tuple)
    assert patched(model, **batch, skip_logits=False).logits is not None


def test_applying_twice_keeps_one_patched_forward_each(stock_forwards):
    router, composite = (
        modeling_gemma4.Gemma4TextRouter.forward,
        modeling_gemma4.Gemma4ForConditionalGeneration.forward,
    )
    gemma4.apply_gemma4_patches()
    assert modeling_gemma4.Gemma4TextRouter.forward is router
    assert modeling_gemma4.Gemma4ForConditionalGeneration.forward is composite


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
