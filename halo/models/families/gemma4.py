"""Toolkit patches for the upstream Gemma 4 modeling. Idempotent; a renamed upstream internal fails loud."""

import functools

import torch
import torch.nn.functional as F
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_SUPERVISED_HEAD_MARKER = "_halo_supervised_head"

_stock_router_forward = gemma4_modeling.Gemma4TextRouter.forward


def _route(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upstream's router, with each token's expert scales read through a one-hot product: indexing
    ``per_expert_scale`` backpropagates through a sort that serializes repeated experts, about 3x slower at a trained
    router's skew. The forward is bitwise the same."""
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    router_probabilities = F.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
    scale = self.per_expert_scale
    one_hot = torch.zeros(*top_k_index.shape, scale.shape[0], device=scale.device, dtype=scale.dtype)
    one_hot.scatter_(-1, top_k_index.unsqueeze(-1), 1)
    return router_probabilities, top_k_weights * (one_hot @ scale), top_k_index


def _scores_supervised_rows(model, args: tuple, kwargs: dict) -> bool:
    """A labelled forward over every position, recording gradients, that the trainer wants without logits (a
    training forward unless ``skip_logits`` says otherwise) and that asks for neither a tuple nor a loss option the
    upstream loss would read."""
    labels, skip_logits, logits_to_keep = (
        kwargs.get("labels"),
        kwargs.get("skip_logits"),
        kwargs.get("logits_to_keep", 0),
    )
    return (
        not args
        and labels is not None
        and torch.is_grad_enabled()
        and (model.training if skip_logits is None else skip_logits)
        and isinstance(logits_to_keep, int)
        and logits_to_keep == 0
        and kwargs.get("return_dict", True)
        and kwargs.get("ignore_index", LABEL_IGNORE_INDEX) == LABEL_IGNORE_INDEX
        and "shift_labels" not in kwargs
        and not kwargs.get("use_token_scaling")
    )


def _build_supervised_head_forward(stock):
    """Upstream's forward, projecting only the positions a label supervises: the head's ``[tokens, vocab]`` product
    over prompt and padding positions feeds nothing. Each projected row, its softcap and upstream's own loss function
    are kept; the output carries no logits and the token accuracy the trainer reads in their place."""

    @functools.wraps(stock)
    def forward(self, *args, **kwargs):
        if not _scores_supervised_rows(self, args, kwargs):
            return stock(self, *args, **kwargs)
        labels, num_items_in_batch = kwargs["labels"], kwargs.get("num_items_in_batch")
        outputs = self.model(**{"logits_to_keep": 0, **kwargs, "return_dict": True})
        hidden = outputs.last_hidden_state
        if labels.shape != hidden.shape[:2]:
            raise ValueError(f"labels {tuple(labels.shape)} do not match the hidden states {tuple(hidden.shape[:2])}")
        # Each position scores the next label; the last one has none.
        targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[:, 1:].reshape(-1).to(hidden.device)
        rows = (targets != LABEL_IGNORE_INDEX).nonzero().squeeze(-1)
        logits = self.lm_head(hidden.reshape(-1, hidden.shape[-1]).index_select(0, rows))
        if (softcap := self.config.get_text_config().final_logit_softcapping) is not None:
            logits = torch.tanh(logits / softcap) * softcap
        picked = targets.index_select(0, rows)
        count = rows.numel()
        # Before the loss: Liger's cross-entropy, which Halo routes upstream's loss through, overwrites its input.
        with torch.no_grad():
            token_accuracy = (logits.argmax(dim=-1) == picked).sum() / max(count, 1)
        loss = self.loss_function(
            logits[None],
            None,
            self.config.get_text_config().vocab_size,
            num_items_in_batch=num_items_in_batch,
            shift_labels=picked[None],
        )
        output = gemma4_modeling.Gemma4CausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            shared_kv_states=outputs.shared_kv_states,
            router_logits=outputs.router_logits,
        )
        output.token_accuracy = token_accuracy
        return output

    setattr(forward, _SUPERVISED_HEAD_MARKER, True)
    return forward


def apply_gemma4_patches() -> None:
    verify_upstream_parameters(_stock_router_forward, ("self", "hidden_states"), "_route")
    patch_layer_forward(gemma4_modeling.Gemma4TextRouter, _route)
    composite = gemma4_modeling.Gemma4ForConditionalGeneration
    if not getattr(composite.forward, _SUPERVISED_HEAD_MARKER, False):
        patch_layer_forward(composite, _build_supervised_head_forward(composite.forward))
