#!/usr/bin/env python
"""Runtime expert placement: the fit balances and is deterministic, a move carries each expert's weights, grads and
optimizer state to the slot the router's remap sends its tokens to, and the canonical scope restores slot = id."""

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.placement import (
    COUNTS_ATTR,
    SLOT_ATTR,
    ExpertPlacement,
    fit_balanced_placement,
    record_routing,
    require_canonical,
    start_counting,
    to_physical,
)
from tests.common.gloo import run_gloo_ranks

NUM_RANKS = 2
NUM_EXPERTS = 8


class _Layer(nn.Module):
    """The attributes placement reads off an EP layer; row ``i`` of each tensor is tagged with its expert id."""

    def __init__(self, rank: int):
        super().__init__()
        self.num_experts, self.experts_per_rank, self.ep_size = NUM_EXPERTS, NUM_EXPERTS // NUM_RANKS, NUM_RANKS
        self.expert_start = rank * self.experts_per_rank
        self.ep_config = type("EPConfig", (), {"dispatch_ep_group": None})()
        ids = torch.arange(self.expert_start, self.expert_start + self.experts_per_rank, dtype=torch.float32)
        self.gate_up_proj = nn.Parameter(ids[:, None, None].expand(-1, 2, 3).clone())
        self.down_proj = nn.Parameter(ids[:, None, None].expand(-1, 3, 2).clone())
        self.gate_up_proj.grad = self.gate_up_proj.detach() * 100

    def _base_expert_named_params(self):
        return [("gate_up_proj", self.gate_up_proj), ("down_proj", self.down_proj)]

    def _resident_device(self):
        return torch.device("cpu")


def _row_ids(tensor: torch.Tensor, scale: float = 1.0) -> list[int]:
    return [int(v) for v in (tensor.reshape(tensor.shape[0], -1)[:, 0] / scale).tolist()]


def test_fit_is_a_balanced_permutation():
    counts = [100, 90, 10, 10, 5, 5, 1, 1]
    perm = fit_balanced_placement(counts, NUM_RANKS)
    assert sorted(perm) == list(range(NUM_EXPERTS))
    loads = [sum(counts[e] for e in perm[r * 4 : (r + 1) * 4]) for r in range(NUM_RANKS)]
    # Canonical placement puts 210 on rank 0 and 12 on rank 1; the two heaviest experts must split.
    # Greedy, not optimal: within one small expert of the 111 an even split gives.
    assert loads == [112, 110], loads
    assert {0, 1} - set(perm[:4]) and {0, 1} - set(perm[4:])
    assert fit_balanced_placement(counts, NUM_RANKS) == perm


def test_fit_refuses_an_uneven_split():
    with pytest.raises(ValueError, match="do not split"):
        fit_balanced_placement([1, 2, 3], NUM_RANKS)


def test_routing_counts_skip_unrouted_and_remap_keeps_them():
    layer = _Layer(rank=0)
    layer.train()
    start_counting([layer])
    record_routing(layer, torch.tensor([[0, 3], [3, -1]]))
    assert getattr(layer, COUNTS_ATTR).tolist() == [1, 0, 0, 2, 0, 0, 0, 0]
    setattr(layer, SLOT_ATTR, torch.tensor([7, 6, 5, 4, 3, 2, 1, 0]))
    assert to_physical(layer, torch.tensor([[0, 3], [3, -1]])).tolist() == [[7, 4], [4, -1]]
    with pytest.raises(RuntimeError, match="canonical_expert_placement"):
        require_canonical(layer)


def _move_and_restore(rank: int) -> None:
    layer = _Layer(rank)
    state = {
        p: {"step": torch.tensor(3.0), "exp_avg": p.detach() * 10, "exp_avg_sq": p.detach() * 1000}
        for _, p in layer._base_expert_named_params()
    }
    optimizer = type("Optimizer", (), {"state": state})()
    placement = ExpertPlacement([layer], optimizer)
    perm = [5, 0, 7, 2, 1, 6, 3, 4]
    placement.apply([perm])
    mine = perm[rank * 4 : (rank + 1) * 4]
    for _, param in layer._base_expert_named_params():
        assert _row_ids(param) == mine
        assert _row_ids(state[param]["exp_avg"], 10) == mine
        assert _row_ids(state[param]["exp_avg_sq"], 1000) == mine
    assert _row_ids(layer.gate_up_proj.grad, 100) == mine
    # The remap sends each logical expert's tokens to the slot now holding it.
    slots = to_physical(layer, torch.arange(NUM_EXPERTS)).tolist()
    assert [perm[slot] for slot in slots] == list(range(NUM_EXPERTS))
    canonical = list(range(rank * 4, (rank + 1) * 4))
    with placement.canonical(), placement.canonical():
        assert _row_ids(layer.down_proj) == canonical
        assert _row_ids(state[layer.down_proj]["exp_avg"], 10) == canonical
        require_canonical(layer)
    assert _row_ids(layer.down_proj) == mine
    assert state[layer.down_proj]["step"].item() == 3.0
    dist.barrier()


def test_move_carries_weights_grads_and_optimizer_state_across_ranks():
    run_gloo_ranks(_move_and_restore, NUM_RANKS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
