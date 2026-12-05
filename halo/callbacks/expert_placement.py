"""Rebalances expert placement once, after the family's counted training steps (see the placement module)."""

from __future__ import annotations

import logging

from transformers import TrainerCallback

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.moe_layer.placement import eligible_for_placement, rebalance, start_counting
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


class ExpertPlacementCallback(TrainerCallback):
    """COLLECTIVE at the end of step ``after_steps``: fits and applies each EP layer's placement on the routing
    counted since training began."""

    def __init__(self, after_steps: int):
        if after_steps < 1:
            raise ValueError(f"after_steps must be >= 1, got {after_steps}")
        self.after_steps = after_steps
        self._layers = []

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self._layers = [layer for _name, layer in named_ep_layers(model)]
        reasons = {reason for layer in self._layers if (reason := eligible_for_placement(layer))}
        if reasons or state.global_step >= self.after_steps:
            if is_global_main_process():
                why = ", ".join(sorted(reasons)) or f"resumed at step {state.global_step}"
                logger.info(f"Expert placement stays canonical: {why}.")
            self._layers = []
            return
        start_counting(self._layers)

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        if self._layers and state.global_step == self.after_steps:
            rebalance(self._layers, optimizer)
            self._layers = []
