"""Causal attention over wide heads as per-query-tile GEMMs, for the call mem-efficient SDPA alone serves: fp32 scores
one tile of queries at a time through the keys up to the tile's last query, a fused causal softmax, and a backward
that recomputes each tile's scores, so only the log-sum-exp is saved. A KV group's query heads stack on the query axis,
so no KV copy is made."""

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.causal_softmax import causal_softmax
from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, bmm_fp32, to_autocast_dtype
from halo.kernels.masked_softmax import masked_softmax_backward

# fp32 scores a tile holds (heads x queries x keys): 2 GiB. Tile sizes from 1 to 8 GiB time alike.
SCORES_PER_TILE = 1 << 29
# At least this many tiles per row, so the causal crop leaves at most 1/(2 * MIN_TILES) of the square unused.
_MIN_TILES = 8
_MIN_TILE_QUERIES = 256


def plan_tiles(batch: int, heads: int, seq: int) -> list[tuple[int, int]]:
    """Query spans cut from the row's end, the first over every key: the largest block any tile asks of the
    allocator. Every start is a multiple of ``GEMM_ALIGNMENT``, so only the first tile's widths can be off it."""
    by_budget = SCORES_PER_TILE // (batch * heads * seq) - (GEMM_ALIGNMENT - 1)  # the first tile may stretch by that
    step = min(by_budget, max(_MIN_TILE_QUERIES, -(-seq // _MIN_TILES)))
    step = max(GEMM_ALIGNMENT, step // GEMM_ALIGNMENT * GEMM_ALIGNMENT)
    tiles, stop = [], seq
    while stop > 0:
        start = max(0, (stop - step) // GEMM_ALIGNMENT * GEMM_ALIGNMENT)
        tiles.append((start, stop))
        stop = start
    return tiles


def _group_queries(t: torch.Tensor, kv_heads: int, start: int, stop: int) -> torch.Tensor:
    """``[B, H, S, D]`` -> the tile's ``[B * Hkv, G * Q, D]``, the G query heads of a KV group stacked."""
    batch, heads, _, dim = t.shape
    return t[:, :, start:stop].reshape(batch * kv_heads, (heads // kv_heads) * (stop - start), dim)


def _causal_mask(start: int, stop: int, device: torch.device) -> torch.Tensor:
    """``[Q, K]`` for the tile's queries over keys ``0 .. stop - 1``."""
    return torch.arange(stop, device=device)[None] <= torch.arange(start, stop, device=device)[:, None]


def _forward_tile(query, k, v, out, lse, start, stop, scale):
    """Its own frame, so the tile's fp32 scores are freed before the next tile's."""
    batch, heads, _, _ = query.shape
    kv_heads = k.shape[0] // batch
    scores = bmm_fp32(_group_queries(query, kv_heads, start, stop), k[:, :stop].transpose(1, 2))
    probs, tile_lse = causal_softmax(scores.view(batch * heads, stop - start, stop), start, scale, query.dtype)
    del scores
    tile_out = torch.bmm(probs.view(batch * kv_heads, -1, stop), v[:, :stop])
    out[:, :, start:stop] = tile_out.view(batch, heads, stop - start, -1)
    lse[:, :, start:stop] = tile_lse.view(batch, heads, stop - start)


def _backward_tile(query, k, v, out, lse, grad, grad_query, grad_key, grad_value, start, stop, scale):
    """Each gradient buffer is ``None`` when its input records none."""
    batch, heads, _, dim = query.shape
    kv_heads = k.shape[0] // batch
    n_queries = stop - start
    q = _group_queries(query, kv_heads, start, stop)
    upstream = _group_queries(grad, kv_heads, start, stop)
    scores = bmm_fp32(q, k[:, :stop].transpose(1, 2)).view(batch * heads, n_queries, stop)
    upstream_scores = delta = None
    if grad_query is not None or grad_key is not None:  # the scores' own gradient
        upstream_scores = bmm_fp32(upstream, v[:, :stop].transpose(1, 2)).view(batch * heads, n_queries, stop)
        delta = (upstream.float() * _group_queries(out, kv_heads, start, stop).float()).sum(-1)
        delta = delta.view(batch * heads, n_queries)
    probs, d_scores = masked_softmax_backward(
        scores,
        _causal_mask(start, stop, query.device),
        lse[:, :, start:stop].reshape(batch * heads, n_queries),
        scale,
        upstream_scores,
        delta,
        grad_value is not None,
        query.dtype,
    )
    del scores, upstream_scores
    if d_scores is not None:
        d_scores = d_scores.view(batch * kv_heads, -1, stop)
    if grad_query is not None:
        grad_query[:, :, start:stop] = (
            bmm_fp32(d_scores, k[:, :stop]).view(batch, heads, n_queries, dim).to(query.dtype)
        )
    if grad_key is not None:
        bmm_fp32(d_scores.transpose(1, 2), q, out=grad_key[:, :stop])
    if grad_value is not None:
        bmm_fp32(probs.view(batch * kv_heads, -1, stop).transpose(1, 2), upstream, out=grad_value[:, :stop])


class _TiledCausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, scale: float):
        batch, heads, seq, _ = query.shape
        kv_heads = key.shape[1]
        tiles = plan_tiles(batch, heads, seq)
        k = key.reshape(batch * kv_heads, seq, key.shape[-1])
        v = value.reshape(batch * kv_heads, seq, value.shape[-1])
        out = torch.empty(batch, heads, seq, value.shape[-1], dtype=value.dtype, device=value.device)
        lse = torch.empty(batch, heads, seq, dtype=torch.float32, device=query.device)
        for start, stop in tiles:
            _forward_tile(query, k, v, out, lse, start, stop, scale)
        ctx.save_for_backward(query, k, v, out, lse)
        ctx.tiles, ctx.scale, ctx.shapes = tiles, scale, (key.shape, value.shape)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, k, v, out, lse = ctx.saved_tensors
        key_shape, value_shape = ctx.shapes
        needs_query, needs_key, needs_value = ctx.needs_input_grad[:3]
        grad = grad.to(query.dtype).contiguous()
        grad_query = torch.empty_like(query) if needs_query else None
        grad_key = torch.zeros(k.shape, dtype=torch.float32, device=k.device) if needs_key else None
        grad_value = torch.zeros(v.shape, dtype=torch.float32, device=v.device) if needs_value else None
        with torch.autocast(query.device.type, enabled=False):
            for start, stop in ctx.tiles:
                _backward_tile(query, k, v, out, lse, grad, grad_query, grad_key, grad_value, start, stop, ctx.scale)
        return (
            grad_query,
            None if grad_key is None else grad_key.view(key_shape).to(k.dtype),
            None if grad_value is None else grad_value.view(value_shape).to(v.dtype),
            None,
        )


def tiled_causal_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """Causal attention with no mask, ``query [B, H, S, D]`` over ``key``/``value [B, Hkv, S, D]`` of one 16-bit dtype
    and the same ``S``, ``H`` a multiple of ``Hkv``: ``[B, S, H, D]``, as the attention interface returns it."""
    batch, heads, seq, _ = query.shape
    if key.shape[0] != batch or key.shape[2] != seq or value.shape[:3] != key.shape[:3] or heads % key.shape[1]:
        raise ValueError(
            f"tiled causal attention needs one batch and length and heads divisible by KV heads, got query "
            f"{tuple(query.shape)}, key {tuple(key.shape)}, value {tuple(value.shape)}"
        )
    query, key, value = to_autocast_dtype(query, key, value)
    with torch.autocast(query.device.type, enabled=False):
        return _TiledCausalAttention.apply(query, key, value, scale).transpose(1, 2).contiguous()


def warm_tiled_causal_attention_kernels(*, dtype: torch.dtype, device: torch.device) -> None:
    """Compile the softmax kernel and the backward's launch for ``dtype``, so no rank compiles one mid-step.
    Rank-local; the caller fences it."""
    side = 2 * GEMM_ALIGNMENT
    query = torch.zeros(1, 2, side, side, dtype=dtype, device=device, requires_grad=True)
    key = torch.zeros(1, 1, side, side, dtype=dtype, device=device, requires_grad=True)
    value = torch.zeros(1, 1, side, side, dtype=dtype, device=device, requires_grad=True)
    tiled_causal_attention(query, key, value, 1.0).sum().backward()
