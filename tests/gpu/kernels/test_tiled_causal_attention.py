#!/usr/bin/env python
"""Tiled causal attention, the global layers' path from a few thousand tokens: as close to fp64 as mem-efficient SDPA
at Gemma 4's shape, tight in fp32, taken by exactly the calls it serves, and compiled at the warm-up."""

from unittest.mock import patch

import torch
import torch.utils.checkpoint
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel

from halo.kernels import causal_softmax, masked_softmax
from halo.models.attention import sdpa_flex_sliding, tiled_causal_attention
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.sdpa_flex_sliding import TILED_MIN_TOKENS, flex_sliding_attention
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

HEADS, KV_HEADS, DIM = 16, 2, 512


def _rms_normed(generator, *shape, dtype=torch.bfloat16):
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).to(dtype).requires_grad_()


def _fp64_reference(q, k, v, grad):
    q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
    seq, group = q.shape[2], q.shape[1] // k.shape[1]
    scores = q64 @ k64.repeat_interleave(group, 1).transpose(-1, -2)
    causal = torch.ones(seq, seq, dtype=torch.bool, device="cuda").tril()
    out = torch.softmax(scores.masked_fill(~causal, float("-inf")), -1) @ v64.repeat_interleave(group, 1)
    out = out.transpose(1, 2)
    out.backward(grad.double())
    return out, (q64, k64, v64)


def _errors(out, leaves, grad, reference):
    expected, leaves64 = reference
    out.backward(grad)
    errs = [fro_rel_err(out, expected)] + [
        fro_rel_err(t.grad, t64.grad) for t, t64 in zip(leaves, leaves64, strict=True)
    ]
    for t in leaves:
        t.grad = None
    return errs


def test_warm_up_compiles_the_kernels_and_later_shapes_compile_none():
    # Fresh wrappers, so no earlier launch's in-memory binary hides a compile.
    forward, backward = causal_softmax._causal_softmax_kernel, masked_softmax._softmax_backward_kernel
    fresh = [
        triton.jit(
            kernel.fn,
            do_not_specialize=kernel.do_not_specialize,
            do_not_specialize_on_alignment=kernel.do_not_specialize_on_alignment,
        )
        for kernel in (forward, backward)
    ]
    compiled = []

    def hook(*, fn, **_):
        if fn.jit_function in fresh:
            compiled.append(fn.jit_function.__name__)
        return False  # a truthy return would skip the compile

    previous = triton.knobs.runtime.jit_cache_hook
    triton.knobs.runtime.jit_cache_hook = hook
    try:
        with (
            patch.object(causal_softmax, "_causal_softmax_kernel", fresh[0]),
            patch.object(masked_softmax, "_softmax_backward_kernel", fresh[1]),
        ):
            tiled_causal_attention.warm_tiled_causal_attention_kernels(
                dtype=torch.bfloat16, device=torch.device("cuda")
            )
            assert sorted(compiled) == sorted(kernel.fn.__name__ for kernel in (forward, backward)), compiled
            compiled.clear()
            generator = torch.Generator(device="cuda").manual_seed(0)
            for batch, seq, scale in ((1, 3072, 1.0), (2, 3080, 1.0), (1, 4105, 0.125)):
                q = _rms_normed(generator, batch, HEADS, seq, 64)
                k, v = (_rms_normed(generator, batch, KV_HEADS, seq, 64) for _ in range(2))
                tiled_causal_attention.tiled_causal_attention(q, k, v, scale).sum().backward()
    finally:
        triton.knobs.runtime.jit_cache_hook = previous
    assert compiled == [], f"compiled after the warm-up: {compiled}"


def test_error_against_fp64_stays_within_mem_efficient_sdpa():
    """Gemma 4's global logits reach the tens, where bf16 rounding moves a weight by percents: fp32 scores keep the
    error at mem-efficient SDPA's."""
    seq, group = 4096, HEADS // KV_HEADS
    assert len(tiled_causal_attention.plan_tiles(1, HEADS, seq)) > 1
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = _rms_normed(generator, 1, HEADS, seq, DIM)
    k, v = (_rms_normed(generator, 1, KV_HEADS, seq, DIM) for _ in range(2))
    grad = torch.randn(1, seq, HEADS, DIM, device="cuda", generator=generator).bfloat16()
    reference = _fp64_reference(q, k, v, grad)
    tiled = _errors(tiled_causal_attention.tiled_causal_attention(q, k, v, 1.0), (q, k, v), grad, reference)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        sdpa_out = torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(group, 1), v.repeat_interleave(group, 1), is_causal=True, scale=1.0
        ).transpose(1, 2)
    sdpa = _errors(sdpa_out, (q, k, v), grad, reference)
    for name, got, floor in zip(("output", "query grad", "key grad", "value grad"), tiled, sdpa, strict=True):
        assert got <= 1.5 * floor, f"{name}: tiled error {got:.2e} against mem-efficient SDPA's {floor:.2e}"


def test_fp32_matches_fp64_across_many_tiles():
    torch.backends.cuda.matmul.allow_tf32 = False
    heads, kv_heads, dim, seq = 8, 2, 64, 301  # off the GEMM alignment
    generator = torch.Generator(device="cuda").manual_seed(1)
    for scale in (1.0, 0.125):
        q = _rms_normed(generator, 2, heads, seq, dim, dtype=torch.float32)
        k, v = (_rms_normed(generator, 2, kv_heads, seq, dim, dtype=torch.float32) for _ in range(2))
        grad = torch.randn(2, seq, heads, dim, device="cuda", generator=generator)
        q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
        causal = torch.ones(seq, seq, dtype=torch.bool, device="cuda").tril()
        scores = (q64 @ k64.repeat_interleave(heads // kv_heads, 1).transpose(-1, -2)) * scale
        expected = torch.softmax(scores.masked_fill(~causal, float("-inf")), -1)
        expected = (expected @ v64.repeat_interleave(heads // kv_heads, 1)).transpose(1, 2)
        expected.backward(grad.double())
        with patch.object(tiled_causal_attention, "SCORES_PER_TILE", 1 << 14):
            assert len(tiled_causal_attention.plan_tiles(2, heads, seq)) > 4
            out = tiled_causal_attention.tiled_causal_attention(q, k, v, scale)
        out.backward(grad)
        pairs = [("output", out, expected)] + [
            (name, t.grad, t64.grad) for name, t, t64 in zip("qkv", (q, k, v), (q64, k64, v64), strict=True)
        ]
        for name, got, want in pairs:
            assert fro_rel_err(got, want) < 1e-5, (scale, name, fro_rel_err(got, want))


def test_tiles_cover_the_row_with_aligned_starts():
    for batch, heads, seq in ((1, 16, 3072), (1, 16, 3081), (6, 16, 8192), (1, 16, 32768), (3, 16, 43690), (1, 4, 9)):
        tiles = tiled_causal_attention.plan_tiles(batch, heads, seq)
        assert tiles[0][1] == seq and tiles[-1][0] == 0
        assert all(a[0] == b[1] for a, b in zip(tiles, tiles[1:], strict=False)), tiles
        assert all(start % 8 == 0 for start, _ in tiles), tiles
        assert all(
            batch * heads * (stop - start) * stop <= tiled_causal_attention.SCORES_PER_TILE for start, stop in tiles
        ), tiles


def test_partial_gradients_match_the_full_ones():
    heads, kv_heads, dim, seq = 8, 2, 64, 200
    generator = torch.Generator(device="cuda").manual_seed(2)
    inputs = [_rms_normed(generator, 1, h, seq, dim, dtype=torch.float32) for h in (heads, kv_heads, kv_heads)]
    grad = torch.randn(1, seq, heads, dim, device="cuda", generator=generator)
    with patch.object(tiled_causal_attention, "SCORES_PER_TILE", 1 << 13):
        tiled_causal_attention.tiled_causal_attention(*inputs, 1.0).backward(grad)
        full = [t.grad.clone() for t in inputs]
        for wanted in range(3):
            leaves = [t.detach().clone().requires_grad_(i == wanted) for i, t in enumerate(inputs)]
            tiled_causal_attention.tiled_causal_attention(*leaves, 1.0).backward(grad)
            assert [t.grad is not None for t in leaves] == [i == wanted for i in range(3)]
            torch.testing.assert_close(leaves[wanted].grad, full[wanted], rtol=1e-5, atol=1e-6)


def test_recompute_and_a_second_backward_match():
    heads, kv_heads, dim, seq = 4, 2, 64, 160
    generator = torch.Generator(device="cuda").manual_seed(3)
    inputs = [_rms_normed(generator, 1, h, seq, dim, dtype=torch.float32) for h in (heads, kv_heads, kv_heads)]
    grad = torch.randn(1, seq, heads, dim, device="cuda", generator=generator)
    out = tiled_causal_attention.tiled_causal_attention(*inputs, 1.0)
    out.backward(grad, retain_graph=True)
    first = [t.grad.clone() for t in inputs]
    out.backward(grad)
    for t, once in zip(inputs, first, strict=True):
        torch.testing.assert_close(t.grad, 2 * once, rtol=1e-5, atol=1e-6)
        t.grad = None
    leaves = [t.detach().clone().requires_grad_() for t in inputs]
    torch.utils.checkpoint.checkpoint(
        tiled_causal_attention.tiled_causal_attention, *leaves, 1.0, use_reentrant=False
    ).backward(grad)
    for t, want in zip(leaves, first, strict=True):
        torch.testing.assert_close(t.grad, want, rtol=1e-5, atol=1e-6)


def test_dispatch_takes_only_the_calls_it_serves():
    patch_sdpa_for_wide_heads()
    module = causal_attention(HEADS, KV_HEADS, DIM)
    tiled_calls, matmul_calls = [], []
    real_tiled, real_matmul = sdpa_flex_sliding.tiled_causal_attention, sdpa_flex_sliding._matmul_global_attention

    def run(seq, *, mask=None, dtype=torch.bfloat16, is_causal=None):
        tiled_calls.clear()
        matmul_calls.clear()
        generator = torch.Generator(device="cuda").manual_seed(seq)
        q = _rms_normed(generator, 1, HEADS, seq, DIM, dtype=dtype)
        k, v = (_rms_normed(generator, 1, KV_HEADS, seq, DIM, dtype=dtype) for _ in range(2))
        with (
            patch.object(
                sdpa_flex_sliding, "tiled_causal_attention", lambda *a: tiled_calls.append(1) or real_tiled(*a)
            ),
            patch.object(
                sdpa_flex_sliding, "_matmul_global_attention", lambda *a: matmul_calls.append(1) or real_matmul(*a)
            ),
        ):
            flex_sliding_attention(module, q, k, v, mask, scaling=1.0, is_causal=is_causal)

    run(TILED_MIN_TOKENS)
    assert (tiled_calls, matmul_calls) == ([1], []), "an unmasked causal call at the minimum takes the tiled path"
    run(TILED_MIN_TOKENS - 8)
    assert (tiled_calls, matmul_calls) == ([], [1]), "a shorter row keeps the matmul path"
    run(TILED_MIN_TOKENS, dtype=torch.float32)
    assert tiled_calls == [], "an fp32 call keeps the other paths"
    run(TILED_MIN_TOKENS, is_causal=False)
    assert tiled_calls == [], "a bidirectional call keeps the other paths"
    with torch.autocast("cuda", dtype=torch.bfloat16):
        run(TILED_MIN_TOKENS, dtype=torch.float32)
    assert tiled_calls == [1], "fp32 inputs under bf16 autocast run the tiled path at the autocast dtype"
    narrow = causal_attention(HEADS, KV_HEADS, 128)
    q = _rms_normed(torch.Generator(device="cuda").manual_seed(0), 1, HEADS, TILED_MIN_TOKENS, 128)
    k, v = (q.detach()[:, :KV_HEADS].clone() for _ in range(2))
    tiled_calls.clear()
    with patch.object(sdpa_flex_sliding, "tiled_causal_attention", lambda *a: tiled_calls.append(1)):
        flex_sliding_attention(narrow, q, k, v, None, scaling=1.0)
    assert tiled_calls == [], "heads of 256 or less keep the other paths"
    mask = torch.ones(TILED_MIN_TOKENS, TILED_MIN_TOKENS, dtype=torch.bool, device="cuda").tril()[None, None]
    run(TILED_MIN_TOKENS, mask=mask)
    assert tiled_calls == [], "a masked call keeps the other paths"


def test_unequal_shapes_are_refused():
    q = torch.randn(1, HEADS, 64, 32, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, KV_HEADS, 48, 32, device="cuda", dtype=torch.bfloat16)
    try:
        tiled_causal_attention.tiled_causal_attention(q, k, k, 1.0)
    except ValueError:
        return
    raise AssertionError("a key shorter than the query was accepted")


@gpu_test_main(exact_world_size=1, prefix="tiled_causal_attention")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "warm_up_compiles_the_kernels_and_later_shapes_compile_none",
        test_warm_up_compiles_the_kernels_and_later_shapes_compile_none,
    )
    record_check(
        checks,
        "error_against_fp64_stays_within_mem_efficient_sdpa",
        test_error_against_fp64_stays_within_mem_efficient_sdpa,
    )
    record_check(checks, "fp32_matches_fp64_across_many_tiles", test_fp32_matches_fp64_across_many_tiles)
    record_check(checks, "tiles_cover_the_row_with_aligned_starts", test_tiles_cover_the_row_with_aligned_starts)
    record_check(checks, "partial_gradients_match_the_full_ones", test_partial_gradients_match_the_full_ones)
    record_check(checks, "recompute_and_a_second_backward_match", test_recompute_and_a_second_backward_match)
    record_check(checks, "dispatch_takes_only_the_calls_it_serves", test_dispatch_takes_only_the_calls_it_serves)
    record_check(checks, "unequal_shapes_are_refused", test_unequal_shapes_are_refused)
    return {"checks": checks}


if __name__ == "__main__":
    run()
