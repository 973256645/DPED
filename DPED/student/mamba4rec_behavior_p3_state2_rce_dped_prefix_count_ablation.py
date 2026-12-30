"""Prefix-count ablation for efficient SharedTeacher RCE-DPED.

The existing 25%, 50%, 75%, and 100% teacher artifacts are reused.  A nested
suffix of these prefixes is activated so that increasing the prefix count only
adds earlier trajectory observations:

``final_only``: 100%
``early_2``:    25%, 100%
``middle_2``:   50%, 100%
``late_2``:     75%, 100%
``late_3``:     50%, 75%, 100%
``all_4``:      25%, 50%, 75%, 100% (the proposed method)

The same selection is applied to hidden-state supervision, auxiliary prefix
KL, and adjacent-transition masks.  RCE-KD and the student architecture are
unchanged, and no new teacher export is required.
"""

import torch
import torch.nn.functional as F

from mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient import (
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
)


class Mamba4RecBehaviorP3State2RCEDPEDPrefixCountAblation(
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient
):
    """Efficient RCE-DPED with a nested selectable prefix subset."""

    PREFIX_SELECTIONS = {
        "final_only": (False, False, False, True),
        "early_2": (True, False, False, True),
        "middle_2": (False, True, False, True),
        "late_2": (False, False, True, True),
        "late_3": (False, True, True, True),
        "all_4": (True, True, True, True),
    }

    def __init__(self, config, dataset):
        super(
            Mamba4RecBehaviorP3State2RCEDPEDPrefixCountAblation,
            self,
        ).__init__(config, dataset)
        self.prefix_subset_mode = str(
            config["prefix_subset_mode"]
        ).strip().lower()
        if self.prefix_subset_mode not in self.PREFIX_SELECTIONS:
            raise ValueError(
                "prefix_subset_mode must be one of "
                f"{tuple(self.PREFIX_SELECTIONS)}, got "
                f"{self.prefix_subset_mode!r}."
            )

    def _selected_prefix_mask(self, reference_mask):
        if reference_mask.dim() != 2 or reference_mask.size(1) != 4:
            raise ValueError("Expected a [B, 4] prefix mask.")
        selection = torch.tensor(
            self.PREFIX_SELECTIONS[self.prefix_subset_mode],
            dtype=torch.bool,
            device=reference_mask.device,
        ).unsqueeze(0)
        return reference_mask & selection

    def _selected_transition_mask(self, transition_mask):
        if transition_mask.dim() != 2 or transition_mask.size(1) != 3:
            raise ValueError("Expected a [B, 3] transition mask.")
        # Use the configured positions rather than the de-duplicated point
        # mask. A transition can remain valid when its current endpoint is a
        # duplicate point (e.g. in very short sequences). This also guarantees
        # that all_4 is exactly equivalent to the production transition mask.
        # Non-adjacent two-prefix settings intentionally have no adjacent
        # direction edge; the current formal configuration assigns direction
        # and magnitude weights of zero, so their objectives remain a clean
        # state-plus-prefix-location comparison.
        selection = torch.tensor(
            self.PREFIX_SELECTIONS[self.prefix_subset_mode],
            dtype=torch.bool,
            device=transition_mask.device,
        )
        selected_pairs = selection[:-1] & selection[1:]
        return transition_mask & selected_pairs.unsqueeze(0)

    def _prefix_count_diagnostics(
        self,
        original_prefix_mask,
        selected_prefix_mask,
        original_transition_mask,
        selected_transition_mask,
    ):
        return {
            "configured_prefix_count": original_prefix_mask.new_tensor(
                float(sum(self.PREFIX_SELECTIONS[self.prefix_subset_mode])),
                dtype=torch.float32,
            ),
            "selected_valid_prefix_count_mean": (
                selected_prefix_mask.sum(dim=-1).to(torch.float32).mean()
            ).detach(),
            "original_valid_prefix_count_mean": (
                original_prefix_mask.sum(dim=-1).to(torch.float32).mean()
            ).detach(),
            "selected_valid_transition_count_mean": (
                selected_transition_mask.sum(dim=-1).to(torch.float32).mean()
            ).detach(),
            "original_valid_transition_count_mean": (
                original_transition_mask.sum(dim=-1).to(torch.float32).mean()
            ).detach(),
        }

    def _trajectory_losses_from_preloaded_teacher(
        self,
        item_seq,
        item_seq_len,
        sample_ids,
        pos_items,
        student_states,
        trajectory_batch,
        device,
    ):
        """Compute DPED after consistently masking the selected prefixes."""
        need_state = self.trajectory_enabled and self.trajectory_weight > 0
        need_prefix = (
            self.prefix_distribution_enabled
            and self.prefix_distribution_weight > 0
        )
        need_direction = (
            self.direction_magnitude_enabled
            and self.direction_trajectory_weight > 0
        )
        need_magnitude = (
            self.direction_magnitude_enabled
            and self.magnitude_trajectory_weight > 0
        )
        need_prediction = need_prefix or need_direction or need_magnitude
        zero = student_states.new_zeros(())
        if not need_state and not need_prediction:
            return zero, zero, zero, zero, None
        if trajectory_batch is None:
            raise ValueError(
                "DPED requires the preloaded teacher trajectory batch."
            )

        (
            state_prefix_lengths,
            state_prefix_mask,
            teacher_states,
        ) = trajectory_batch
        selected_state_prefix_mask = self._selected_prefix_mask(
            state_prefix_mask
        )

        unified_data = None
        if need_prediction:
            unified_data = self.teacher_unified_prefix_store.get_batch(
                sample_ids=sample_ids,
                sequence_lengths=item_seq_len,
                target_items=pos_items,
                device=device,
            )
            (
                unified_prefix_lengths,
                unified_prefix_mask,
                transition_mask,
                candidate_items,
                candidate_mask,
                teacher_logits,
            ) = unified_data
            if not torch.equal(
                unified_prefix_lengths,
                state_prefix_lengths,
            ):
                raise ValueError(
                    "State and unified prediction files use different "
                    "prefixes."
                )
            if not torch.equal(unified_prefix_mask, state_prefix_mask):
                raise ValueError(
                    "State and unified prediction prefix masks differ."
                )

        state_loss = zero
        if need_state:
            projected_student_states = self.trajectory_projector(
                student_states
            )
            point_teacher_states = teacher_states
            if self.trajectory_normalize:
                hidden_size = projected_student_states.size(-1)
                projected_student_states = F.layer_norm(
                    projected_student_states,
                    (hidden_size,),
                )
                point_teacher_states = F.layer_norm(
                    point_teacher_states,
                    (hidden_size,),
                )
            point_losses = F.mse_loss(
                projected_student_states,
                point_teacher_states,
                reduction="none",
            ).mean(dim=-1)
            valid_points = selected_state_prefix_mask.to(
                dtype=point_losses.dtype
            )
            state_loss = (point_losses * valid_points).sum() / (
                valid_points.sum().clamp_min(1.0)
            )

        prefix_loss = zero
        direction_loss = zero
        magnitude_loss = zero
        diagnostics = None
        if need_prediction:
            candidate_embeddings = self.item_embedding(candidate_items)
            student_logits = torch.einsum(
                "bph,buh->bpu",
                student_states,
                candidate_embeddings,
            )
            prefix_candidate_mask = self._prefix_candidate_availability(
                item_seq=item_seq,
                prefix_lengths=unified_prefix_lengths,
                candidate_items=candidate_items,
                candidate_mask=candidate_mask,
                item_num=self.n_items,
            )
            valid_counts = prefix_candidate_mask.sum(dim=-1)
            if torch.any(valid_counts < self.prefix_distribution_topk):
                raise ValueError(
                    "A prefix has fewer available unified candidates than "
                    "Top-K; teacher and student sequences may be misaligned."
                )

            selected_unified_prefix_mask = self._selected_prefix_mask(
                unified_prefix_mask
            )
            selected_transition_mask = self._selected_transition_mask(
                transition_mask=transition_mask,
            )
            auxiliary_prefix_mask = selected_unified_prefix_mask & (
                unified_prefix_lengths < item_seq_len.unsqueeze(1)
            )
            auxiliary_prefix_mask[:, -1] = False

            (
                prefix_loss,
                direction_loss,
                magnitude_loss,
                diagnostics,
            ) = self.direction_magnitude_loss_fct(
                student_logits=student_logits,
                teacher_logits=teacher_logits,
                candidate_items=candidate_items,
                candidate_mask=candidate_mask,
                prefix_candidate_mask=prefix_candidate_mask,
                prefix_mask=selected_unified_prefix_mask,
                auxiliary_prefix_mask=auxiliary_prefix_mask,
                transition_mask=selected_transition_mask,
            )
            diagnostics.update(
                self._prefix_count_diagnostics(
                    original_prefix_mask=unified_prefix_mask,
                    selected_prefix_mask=selected_unified_prefix_mask,
                    original_transition_mask=transition_mask,
                    selected_transition_mask=selected_transition_mask,
                )
            )

        return (
            state_loss,
            prefix_loss,
            direction_loss,
            magnitude_loss,
            diagnostics,
        )
