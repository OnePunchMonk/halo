"""Runtime expert placement: after a few training steps, each EP layer's experts move to the slots a load-balanced
assignment gives them, so the busiest EP rank stops setting every layer's combine wait. The router keeps choosing
logical experts; one gather before the dispatch maps each choice to its physical slot. Every path that reads expert
weights for export (saves, weight pushes) runs inside :func:`canonical_expert_placement`, which moves the experts back
for its duration, so nothing outside this module sees a non-canonical layout and every checkpoint stays canonical."""

from __future__ import annotations

import contextlib
import logging
import zlib
from collections.abc import Iterator

import torch
import torch.distributed as dist

from halo.models.gradient_checkpointing import counts_toward_expert_load
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Plain layer attributes (not buffers): unseen by state_dict, FSDP2 and the loaders.
SLOT_ATTR = "_expert_slot"  # [E] long, logical expert -> physical slot; None while canonical
COUNTS_ATTR = "_placement_counts"  # [E] int64, logical routing counts while counting; None otherwise
PLACEMENT_ATTR = "_expert_placement"


def fit_balanced_placement(counts: list[int], num_ranks: int) -> list[int]:
    """Physical slot -> logical expert. Experts in descending load (ties by id) go to the least-loaded rank that still
    has a free slot (ties by rank); rank ``r`` holds slots ``[r * per_rank, (r + 1) * per_rank)``. Deterministic, so
    every rank fitting the same counts derives the same placement."""
    num_experts = len(counts)
    if num_experts % num_ranks:
        raise ValueError(f"{num_experts} experts do not split over {num_ranks} ranks")
    per_rank = num_experts // num_ranks
    load = [0] * num_ranks
    members: list[list[int]] = [[] for _ in range(num_ranks)]
    for expert in sorted(range(num_experts), key=lambda e: (-counts[e], e)):
        rank = min((r for r in range(num_ranks) if len(members[r]) < per_rank), key=lambda r: (load[r], r))
        members[rank].append(expert)
        load[rank] += counts[expert]
    return [expert for rank_members in members for expert in sorted(rank_members)]


def eligible_for_placement(layer) -> str | None:
    """Why ``layer`` cannot be re-placed, or ``None``: every expert tensor is a trained, dense, EP-sharded parameter."""
    if layer.ep_size <= 1 or layer.ep_config.dispatch_ep_group is None:
        return "no expert parallelism"
    if layer.expert_tp_size > 1:
        return "expert tensor parallelism"
    if layer._expert_lora_attrs:
        return "expert LoRA"
    if layer.ep_size * layer.experts_per_rank != layer.num_experts:
        return "experts not split evenly over the dispatch group"
    params = layer._base_expert_named_params()
    if not params or not all(p.requires_grad and p.shape[0] == layer.experts_per_rank for _, p in params):
        return "frozen or non-expert-major expert weights"
    if any(getattr(layer, name, None) is not None for name in ("_frozen_data_gate_up_proj", "_frozen_data_down_proj")):
        return "frozen expert banks"
    return None


def start_counting(layers) -> None:
    for layer in layers:
        setattr(layer, COUNTS_ATTR, torch.zeros(layer.num_experts, dtype=torch.int64, device=layer._resident_device()))


def record_routing(layer, experts: torch.Tensor) -> None:
    """Add a training forward's logical top-k choices (``-1`` = none) to the layer's counts; no host sync."""
    counts = getattr(layer, COUNTS_ATTR, None)
    if counts is None or not layer.training or not counts_toward_expert_load():
        return
    with torch.no_grad():
        flat = experts.reshape(-1)
        counts += torch.bincount(
            flat.clamp_min(0), weights=(flat >= 0).to(torch.float32), minlength=layer.num_experts
        ).to(counts.dtype)


def to_physical(layer, experts: torch.Tensor) -> torch.Tensor:
    """Logical expert ids to the slots holding them; identity while canonical. ``-1`` stays ``-1``."""
    slot = getattr(layer, SLOT_ATTR, None)
    if slot is None:
        return experts
    return torch.where(experts >= 0, slot[experts.clamp_min(0)].to(experts.dtype), experts)


def require_canonical(layer) -> None:
    if getattr(layer, SLOT_ATTR, None) is not None:
        raise RuntimeError(
            f"{type(layer).__name__}'s experts are re-placed for load balance; read them for export only inside "
            f"canonical_expert_placement(model), or the export writes experts under the wrong ids."
        )


class ExpertPlacement:
    """The layers re-placed together, and the optimizer whose per-parameter state moves with their weights."""

    def __init__(self, layers, optimizer):
        self.layers = list(layers)
        self.optimizer = optimizer
        # Per layer, physical slot -> logical expert; None = canonical.
        self.perms: list[list[int] | None] = [None] * len(self.layers)
        self._canonical_depth = 0

    def _moving_tensors(self, layer) -> list[torch.Tensor]:
        """The layer's expert weights, their grads, and each optimizer state tensor shaped like its weight, in a
        rank-uniform order."""
        state = self.optimizer.state if self.optimizer is not None else {}
        out = []
        for _name, param in layer._base_expert_named_params():
            out.append(param.data)
            if param.grad is not None:
                out.append(param.grad)
            param_state = state.get(param, {})
            out += [
                param_state[key]
                for key in sorted(param_state)
                if torch.is_tensor(param_state[key]) and param_state[key].shape == param.shape
            ]
        return out

    @torch.no_grad()
    def _move(self, index: int, new_perm: list[int] | None) -> None:
        """COLLECTIVE over the layer's dispatch group: rewrite this rank's slots in place to ``new_perm``."""
        layer = self.layers[index]
        num_experts, per_rank = layer.num_experts, layer.experts_per_rank
        old_perm = self.perms[index] or list(range(num_experts))
        target = new_perm or list(range(num_experts))
        old_slot_of = [0] * num_experts
        for slot, expert in enumerate(old_perm):
            old_slot_of[expert] = slot
        mine = target[layer.expert_start : layer.expert_start + per_rank]
        tensors = self._moving_tensors(layer)
        device = tensors[0].device
        sources = torch.tensor([old_slot_of[e] for e in mine], device=device)
        group = layer.ep_config.dispatch_ep_group
        for tensor in tensors:
            full = torch.empty((num_experts, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
            dist.all_gather_into_tensor(full, tensor.contiguous(), group=group)
            tensor.copy_(full.index_select(0, sources))
            del full
        self.perms[index] = new_perm
        if new_perm is None:
            setattr(layer, SLOT_ATTR, None)
        else:
            slot = [0] * num_experts
            for physical, expert in enumerate(new_perm):
                slot[expert] = physical
            setattr(layer, SLOT_ATTR, torch.tensor(slot, dtype=torch.long, device=device))

    def apply(self, perms: list[list[int]]) -> None:
        for index, perm in enumerate(perms):
            self._move(index, perm)

    @contextlib.contextmanager
    def canonical(self) -> Iterator[None]:
        """Canonical placement for the body; re-entrant, the outermost scope moves."""
        if self._canonical_depth or all(perm is None for perm in self.perms):
            self._canonical_depth += 1
            try:
                yield
            finally:
                self._canonical_depth -= 1
            return
        fitted = list(self.perms)
        for index in range(len(self.layers)):
            self._move(index, None)
        self._canonical_depth += 1
        try:
            yield
        finally:
            self._canonical_depth -= 1
            for index, perm in enumerate(fitted):
                self._move(index, perm)


def placement_of(model) -> ExpertPlacement | None:
    for module in model.modules():
        placement = getattr(module, PLACEMENT_ATTR, None)
        if placement is not None:
            return placement
    return None


@contextlib.contextmanager
def canonical_expert_placement(model) -> Iterator[None]:
    """COLLECTIVE when experts are re-placed. Expert weights and optimizer state in canonical slots for the body."""
    placement = placement_of(model)
    if placement is None:
        yield
        return
    with placement.canonical():
        yield


def _peak_over_mean(counts: list[int], perm: list[int], num_ranks: int) -> float:
    per_rank = len(perm) // num_ranks
    loads = [sum(counts[e] for e in perm[r * per_rank : (r + 1) * per_rank]) for r in range(num_ranks)]
    return max(loads) * num_ranks / max(sum(loads), 1)


def rebalance(layers, optimizer) -> ExpertPlacement:
    """COLLECTIVE over the world. Fit each layer's placement on its all-reduced counts and move its experts there."""
    if optimizer is None:
        raise ValueError("rebalance needs the optimizer: its state moves with the expert weights it belongs to.")
    counts = torch.stack([getattr(layer, COUNTS_ATTR) for layer in layers])
    if dist.is_initialized():
        dist.all_reduce(counts)
    num_ranks = layers[0].ep_size
    rows = counts.tolist()
    perms = [fit_balanced_placement(row, num_ranks) for row in rows]
    # Every rank fitted the same counts; a placement that differed would scramble the experts.
    signature = torch.tensor(
        [zlib.crc32(bytes(str(p), "ascii")) for p in perms], dtype=torch.int64, device=counts.device
    )
    if dist.is_initialized():
        low, high = signature.clone(), signature.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        if not torch.equal(low, high):
            raise RuntimeError("expert placement differs across ranks")
    placement = ExpertPlacement(layers, optimizer)
    placement.apply(perms)
    for layer in layers:
        setattr(layer, COUNTS_ATTR, None)
        setattr(layer, PLACEMENT_ATTR, placement)
    if is_global_main_process():
        before = sum(_peak_over_mean(row, list(range(len(row))), num_ranks) for row in rows) / len(rows)
        after = sum(_peak_over_mean(row, perm, num_ranks) for row, perm in zip(rows, perms, strict=True)) / len(rows)
        logger.info(
            f"Expert placement rebalanced over {len(layers)} EP layers: the busiest EP rank's load went from "
            f"{before:.2f}x to {after:.2f}x the mean on the counted steps."
        )
    return placement
