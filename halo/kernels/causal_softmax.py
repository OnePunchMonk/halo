"""A causal softmax over a tile's fp32 scores as one launch: the visible keys' online max and sum, then the weights in
the output dtype and the log-sum-exp the backward reads. Its separate passes (mask, max, shift, exp, sum, divide, cast)
run at memory bandwidth."""

import torch
import triton
import triton.language as tl

_BLOCK_KEYS = 4096
_NUM_WARPS = 8


# Tile shapes and the first query change on every call; specialized, each class of them would compile its own binary
# mid-step.
@triton.jit(do_not_specialize=["n_queries", "n_keys", "first_query"])
def _causal_softmax_kernel(
    scores_ptr, probs_ptr, lse_ptr, n_queries, n_keys, first_query, scale, BLOCK_KEYS: tl.constexpr
):
    # int64, as rows * n_keys can exceed 2**31.
    row = tl.program_id(0).to(tl.int64)
    visible_keys = first_query + row % n_queries + 1  # key 0 is always visible
    scores_row = scores_ptr + row * n_keys
    probs_row = probs_ptr + row * n_keys
    offsets = tl.arange(0, BLOCK_KEYS)
    peak = tl.full((), float("-inf"), tl.float32)
    total = tl.zeros((), tl.float32)
    for start in range(0, visible_keys, BLOCK_KEYS):
        keys = start + offsets
        scores = tl.load(scores_row + keys, mask=keys < visible_keys, other=float("-inf")) * scale
        new_peak = tl.maximum(peak, tl.max(scores, 0))
        total = total * tl.exp(peak - new_peak) + tl.sum(tl.exp(scores - new_peak), 0)
        peak = new_peak
    inverse = 1.0 / total
    for start in range(0, n_keys, BLOCK_KEYS):
        keys = start + offsets
        visible = keys < visible_keys
        scores = tl.load(scores_row + keys, mask=visible, other=float("-inf")) * scale
        probs = tl.where(visible, tl.exp(scores - peak) * inverse, 0.0)
        tl.store(probs_row + keys, probs.to(probs_ptr.dtype.element_ty), mask=keys < n_keys)
    tl.store(lse_ptr + row, peak + tl.log(total))


def causal_softmax(
    scores: torch.Tensor, first_query: int, scale: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """``softmax(scores * scale)`` over each query's keys up to its own position, for a contiguous fp32 ``[H, Q, K]``
    tile whose query ``i`` sits at position ``first_query + i``: the weights ``[H, Q, K]`` in ``dtype`` (zero past a
    query's keys) and the fp32 log-sum-exp ``[H, Q]`` of the scaled scores."""
    heads, n_queries, n_keys = scores.shape
    if scale <= 0 or first_query + n_queries > n_keys or scores.dtype != torch.float32 or not scores.is_contiguous():
        raise ValueError(
            f"causal_softmax takes a contiguous fp32 tile with scale > 0 and first_query + queries <= keys, got "
            f"{scores.dtype} {tuple(scores.shape)} (contiguous={scores.is_contiguous()}), scale {scale}, "
            f"first_query {first_query}"
        )
    probs = torch.empty(scores.shape, dtype=dtype, device=scores.device)
    lse = torch.empty(heads, n_queries, dtype=torch.float32, device=scores.device)
    _causal_softmax_kernel[(heads * n_queries,)](
        scores, probs, lse, n_queries, n_keys, first_query, scale, BLOCK_KEYS=_BLOCK_KEYS, num_warps=_NUM_WARPS
    )
    return probs, lse


def warm_causal_softmax_kernel(dtype: torch.dtype, device: torch.device) -> None:
    """Compile the kernel for ``dtype`` weights, so no rank compiles it mid-run. Rank-local."""
    causal_softmax(torch.zeros(1, 8, 8, dtype=torch.float32, device=device), 0, 1.0, dtype)
