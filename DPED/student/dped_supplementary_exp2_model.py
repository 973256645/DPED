"""Ground-truth auxiliary ranking with the DPED state and final-state losses."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient import (
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
)


def _ce_sum(states, item_weights, labels):
    scores = F.linear(states, item_weights)
    return F.cross_entropy(scores.float(), labels, reduction="sum")


def auxiliary_next_item_ce(student_states, item_weights, items, lengths, endpoints, mask, chunk_size):
    """Apply exact full-catalog CE at the same distinct auxiliary endpoints as DPED."""
    valid = mask[:, :-1] & (endpoints[:, :-1] < lengths[:, None])
    rows, columns = valid.nonzero(as_tuple=True)
    if rows.numel() == 0:
        return student_states.new_zeros(())

    # Endpoints count visible items. Index t therefore selects item x_(t+1).
    labels = items[rows, endpoints[rows, columns]]
    if (labels <= 0).any():
        raise ValueError("An auxiliary target points to padding instead of a real next item.")
    states = student_states[rows, columns]
    valid_weights = item_weights[1:]
    losses = []
    for state_chunk, label_chunk in zip(states.split(chunk_size), (labels - 1).split(chunk_size)):
        if torch.is_grad_enabled():
            # Recompute each catalog score block during backpropagation to cap memory.
            loss = checkpoint(
                _ce_sum, state_chunk, valid_weights, label_chunk,
                use_reentrant=False, preserve_rng_state=False,
            )
        else:
            loss = _ce_sum(state_chunk, valid_weights, label_chunk)
        losses.append(loss)
    return torch.stack(losses).sum() / rows.numel()


class Mamba4RecDPEDPrefixCE(Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient):
    """Keep DPED state alignment and replace auxiliary ranking KL with next-item CE."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if self.prefix_distribution_enabled or self.direction_magnitude_enabled:
            raise ValueError("Prefix-CE must have the auxiliary teacher ranking objectives disabled.")
        if not self.trajectory_enabled or self.trajectory_weight <= 0:
            raise ValueError("Prefix-CE keeps the DPED state-alignment term.")
        self.prefix_ce_chunk_size = int(config["prefix_ce_chunk_size"])
        self.last_prefix_ce_loss = None
        self._batch_prefix_ce = None

    def _trajectory_losses_from_preloaded_teacher(
        self, item_seq, item_seq_len, sample_ids, pos_items, student_states, trajectory_batch, device
    ):
        losses = super()._trajectory_losses_from_preloaded_teacher(
            item_seq, item_seq_len, sample_ids, pos_items, student_states, trajectory_batch, device
        )
        endpoints, mask, _ = trajectory_batch
        self._batch_prefix_ce = auxiliary_next_item_ce(
            student_states, self.item_embedding.weight, item_seq, item_seq_len,
            endpoints, mask, self.prefix_ce_chunk_size,
        )
        return losses

    def calculate_loss(self, interaction):
        try:
            base_and_state_losses = super().calculate_loss(interaction)
            self.last_prefix_ce_loss = self._batch_prefix_ce.detach()
            return (*base_and_state_losses, self.prefix_distribution_weight * self._batch_prefix_ce)
        finally:
            self._batch_prefix_ce = None
