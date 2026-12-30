"""Efficient RCE-DPED with an independently selected teacher seed.

The original RCE-DPED implementation evaluates the causal student encoder
once for the full sequence and three more times for the 25%, 50%, and 75%
prefixes.  P3-State2 uses a causal Mamba encoder, so the hidden state at a
prefix endpoint is already available in the single full-sequence forward
pass.  This implementation exposes those position-wise hidden states and
gathers all four prefix states without rerunning the encoder.

The teacher trajectory batch is also fetched only once and is shared by the
RCE-KD final-state loss and all DPED trajectory objectives.
"""

import torch
import torch.nn.functional as F

from mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher import (
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacher,
)


class Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient(
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacher
):
    """Single-pass causal-prefix implementation of SharedTeacher RCE-DPED."""

    def __init__(self, config, dataset):
        super(
            Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
            self,
        ).__init__(config, dataset)
        self.last_efficiency_diagnostics = {}

    def _forward_all_positions(self, item_seq, behavior_seq):
        """Run P3-State2 once and retain every causal position state.

        This mirrors ``Mamba4RecBehaviorP3State2.forward`` exactly up to its
        final ``gather_indexes`` call.  No new parameters or alternative
        operations are introduced.
        """
        device = self.item_embedding.weight.device
        item_seq = item_seq.to(device)
        behavior_seq = behavior_seq.to(device)

        item_emb = self.item_embedding(item_seq)
        behavior_emb = self.behavior_embedding(behavior_seq)
        hidden_states = item_emb + behavior_emb

        behavior_state = self.behavior_state_proj(behavior_emb)
        behavior_state = self.behavior_state_scale * behavior_state

        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        for layer in self.mamba_layers:
            hidden_states = layer(hidden_states, behavior_state)
        return hidden_states

    @staticmethod
    def _gather_causal_prefix_states(hidden_states, prefix_lengths):
        """Gather [B, P, D] states at one-indexed causal prefix lengths."""
        if hidden_states.dim() != 3:
            raise ValueError("hidden_states must have shape [B, L, D].")
        if prefix_lengths.dim() != 2:
            raise ValueError("prefix_lengths must have shape [B, P].")
        if hidden_states.size(0) != prefix_lengths.size(0):
            raise ValueError(
                "Hidden-state and prefix-length batch sizes differ."
            )
        if torch.any(prefix_lengths <= 0):
            raise ValueError("All stored prefix lengths must be positive.")
        if torch.any(prefix_lengths > hidden_states.size(1)):
            raise ValueError(
                "A stored prefix length exceeds the student sequence width."
            )

        gather_indices = prefix_lengths.to(torch.long) - 1
        gather_indices = gather_indices.unsqueeze(-1).expand(
            -1,
            -1,
            hidden_states.size(-1),
        )
        return hidden_states.gather(dim=1, index=gather_indices)

    def _rce_loss_from_preloaded_teacher(
        self,
        student_logits,
        sample_ids,
        item_seq,
        item_seq_len,
        pos_items,
        teacher_states,
        device,
    ):
        if not self.rce_kd_enabled or self.rce_kd_weight == 0:
            self.last_rce_kd_diagnostics = {}
            return student_logits.new_zeros(())
        if teacher_states is None:
            raise ValueError(
                "RCE-KD requires the preloaded teacher trajectory batch."
            )

        teacher_top_items, teacher_top_scores = (
            self.teacher_topk_store.get_batch(
                sample_ids=sample_ids,
                sequence_lengths=item_seq_len,
                target_items=pos_items,
                device=device,
                validate_targets=self.rce_kd_validate_targets,
            )
        )
        teacher_final_state = teacher_states[:, -1, :]
        rce_kd_loss = self.rce_kd_loss_fct(
            student_logits=student_logits,
            teacher_state=teacher_final_state,
            teacher_top_items=teacher_top_items,
            teacher_top_scores=teacher_top_scores,
            history_items=item_seq,
            target_items=pos_items,
        )
        self.last_rce_kd_diagnostics = dict(
            self.rce_kd_loss_fct.last_diagnostics
        )
        return rce_kd_loss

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
        """Compute all DPED losses without another trajectory-store lookup."""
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
            valid_points = state_prefix_mask.to(dtype=point_losses.dtype)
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

            auxiliary_prefix_mask = unified_prefix_mask & (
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
                prefix_mask=unified_prefix_mask,
                auxiliary_prefix_mask=auxiliary_prefix_mask,
                transition_mask=transition_mask,
            )

        return (
            state_loss,
            prefix_loss,
            direction_loss,
            magnitude_loss,
            diagnostics,
        )

    def calculate_loss(self, interaction):
        item_seq, item_seq_len, behavior_seq = self._get_sequence_inputs(
            interaction
        )
        device = self.item_embedding.weight.device
        item_seq = item_seq.to(device)
        item_seq_len = item_seq_len.to(device)
        behavior_seq = behavior_seq.to(device)
        pos_items = interaction[self.POS_ITEM_ID].to(device)
        sample_ids = interaction[self.sample_id_field]

        need_state = self.trajectory_enabled and self.trajectory_weight > 0
        need_prediction = (
            (
                self.prefix_distribution_enabled
                and self.prefix_distribution_weight > 0
            )
            or (
                self.direction_magnitude_enabled
                and self.direction_trajectory_weight > 0
            )
            or (
                self.direction_magnitude_enabled
                and self.magnitude_trajectory_weight > 0
            )
        )
        need_student_prefixes = need_state or need_prediction
        need_rce = self.rce_kd_enabled and self.rce_kd_weight > 0
        need_teacher_trajectory = need_student_prefixes or need_rce

        trajectory_batch = None
        if need_teacher_trajectory:
            trajectory_batch = self.teacher_trajectory_store.get_batch(
                sample_ids=sample_ids,
                sequence_lengths=item_seq_len,
                target_items=pos_items,
                device=device,
            )

        student_states = None
        if need_student_prefixes:
            prefix_lengths = trajectory_batch[0]
            if not torch.equal(prefix_lengths[:, -1], item_seq_len):
                raise ValueError(
                    "The final teacher prefix is not the full sequence."
                )
            hidden_states = self._forward_all_positions(
                item_seq=item_seq,
                behavior_seq=behavior_seq,
            )
            student_states = self._gather_causal_prefix_states(
                hidden_states=hidden_states,
                prefix_lengths=prefix_lengths,
            )
            full_sequence_state = student_states[:, -1, :]
            encoder_forward_count = 1.0
            avoided_prefix_forward_count = float(
                max(prefix_lengths.size(1) - 1, 0)
            )
        else:
            full_sequence_state = self.forward(
                item_seq,
                item_seq_len,
                behavior_seq,
            )
            encoder_forward_count = 1.0
            avoided_prefix_forward_count = 0.0

        student_logits = torch.matmul(
            full_sequence_state,
            self.item_embedding.weight.transpose(0, 1),
        )
        rec_loss = self.loss_fct(student_logits, pos_items)

        teacher_states = (
            trajectory_batch[2] if trajectory_batch is not None else None
        )
        rce_kd_loss = self._rce_loss_from_preloaded_teacher(
            student_logits=student_logits,
            sample_ids=sample_ids,
            item_seq=item_seq,
            item_seq_len=item_seq_len,
            pos_items=pos_items,
            teacher_states=teacher_states,
            device=device,
        )

        if need_student_prefixes:
            (
                state_trajectory_loss,
                prefix_distribution_loss,
                direction_trajectory_loss,
                magnitude_trajectory_loss,
                diagnostics,
            ) = self._trajectory_losses_from_preloaded_teacher(
                item_seq=item_seq,
                item_seq_len=item_seq_len,
                sample_ids=sample_ids,
                pos_items=pos_items,
                student_states=student_states,
                trajectory_batch=trajectory_batch,
                device=device,
            )
        else:
            zero = full_sequence_state.new_zeros(())
            state_trajectory_loss = zero
            prefix_distribution_loss = zero
            direction_trajectory_loss = zero
            magnitude_trajectory_loss = zero
            diagnostics = None

        self.last_rec_loss = rec_loss.detach()
        self.last_rce_kd_loss = rce_kd_loss.detach()
        self.last_kd_loss = self.last_rce_kd_loss
        self.last_trajectory_loss = state_trajectory_loss.detach()
        self.last_prefix_distribution_loss = (
            prefix_distribution_loss.detach()
        )
        self.last_direction_trajectory_loss = (
            direction_trajectory_loss.detach()
        )
        self.last_magnitude_trajectory_loss = (
            magnitude_trajectory_loss.detach()
        )
        self.last_direction_magnitude_diagnostics = diagnostics
        self.last_efficiency_diagnostics = {
            "student_encoder_forward_count": encoder_forward_count,
            "avoided_prefix_forward_count": avoided_prefix_forward_count,
            "teacher_trajectory_fetch_count": (
                1.0 if trajectory_batch is not None else 0.0
            ),
            "single_pass_prefix_extraction": (
                1.0 if need_student_prefixes else 0.0
            ),
        }

        losses = [rec_loss]
        if need_rce:
            losses.append(self.rce_kd_weight * rce_kd_loss)
        if need_state:
            losses.append(self.trajectory_weight * state_trajectory_loss)
        if (
            self.prefix_distribution_enabled
            and self.prefix_distribution_weight > 0
        ):
            losses.append(
                self.prefix_distribution_weight * prefix_distribution_loss
            )
        if (
            self.direction_magnitude_enabled
            and self.direction_trajectory_weight > 0
        ):
            losses.append(
                self.direction_trajectory_weight * direction_trajectory_loss
            )
        if (
            self.direction_magnitude_enabled
            and self.magnitude_trajectory_weight > 0
        ):
            losses.append(
                self.magnitude_trajectory_weight * magnitude_trajectory_loss
            )
        return tuple(losses) if len(losses) > 1 else losses[0]
