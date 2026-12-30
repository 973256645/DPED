from pathlib import Path

import torch
import torch.nn.functional as F

from direction_magnitude_trajectory_loss import (
    DirectionMagnitudeTrajectoryLoss,
)
from mamba4rec_behavior_p3_state2_kd_trajectory import (
    Mamba4RecBehaviorP3State2KDTrajectory,
)
from teacher_unified_prefix_topk_loader_SharedTeacher import (
    TeacherUnifiedPrefixTopKStoreSharedTeacher,
)


class Mamba4RecBehaviorP3State2KDDirectionMagnitudeTrajectorySharedTeacher(
    Mamba4RecBehaviorP3State2KDTrajectory
):
    """State KD plus unified prefix, direction, and magnitude trajectory KD."""

    def __init__(self, config, dataset):
        super(
            Mamba4RecBehaviorP3State2KDDirectionMagnitudeTrajectorySharedTeacher,
            self,
        ).__init__(config, dataset)

        self.prefix_distribution_enabled = bool(
            config["prefix_distribution_enabled"]
        )
        self.prefix_distribution_topk = int(
            config["prefix_distribution_topk"]
        )
        self.prefix_distribution_temperature = float(
            config["prefix_distribution_temperature"]
        )
        self.prefix_distribution_weight = float(
            config["prefix_distribution_weight"]
        )
        self.direction_magnitude_enabled = bool(
            config["direction_magnitude_enabled"]
        )
        self.evolution_temperature = float(config["evolution_temperature"])
        self.direction_trajectory_weight = float(
            config["direction_trajectory_weight"]
        )
        self.magnitude_trajectory_weight = float(
            config["magnitude_trajectory_weight"]
        )
        if self.direction_trajectory_weight or self.magnitude_trajectory_weight:
            raise ValueError("This paper release covers zero transition-loss weights only.")
        self.magnitude_smooth_l1_beta = float(
            config["magnitude_smooth_l1_beta"]
        )

        if self.prefix_distribution_topk <= 0:
            raise ValueError("prefix_distribution_topk must be positive.")
        if self.prefix_distribution_temperature <= 0:
            raise ValueError(
                "prefix_distribution_temperature must be positive."
            )
        if self.evolution_temperature <= 0:
            raise ValueError("evolution_temperature must be positive.")
        if self.magnitude_smooth_l1_beta <= 0:
            raise ValueError("magnitude_smooth_l1_beta must be positive.")
        if (
            self.prefix_distribution_weight < 0
            or self.direction_trajectory_weight < 0
            or self.magnitude_trajectory_weight < 0
        ):
            raise ValueError("New trajectory weights cannot be negative.")

        new_trajectory_enabled = (
            self.prefix_distribution_enabled
            or self.direction_magnitude_enabled
        )
        if new_trajectory_enabled and not self.trajectory_enabled:
            raise ValueError(
                "Direction-magnitude KD requires trajectory_enabled=True."
            )

        self.teacher_unified_prefix_store = None
        self.direction_magnitude_loss_fct = None
        if new_trajectory_enabled:
            self.teacher_unified_prefix_store = TeacherUnifiedPrefixTopKStoreSharedTeacher(
                file_path=config["teacher_unified_prefix_topk_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
                expected_topk=self.prefix_distribution_topk,
            )
            self.direction_magnitude_loss_fct = (
                DirectionMagnitudeTrajectoryLoss(
                    prefix_temperature=(
                        self.prefix_distribution_temperature
                    ),
                    evolution_temperature=self.evolution_temperature,
                    magnitude_smooth_l1_beta=(
                        self.magnitude_smooth_l1_beta
                    ),
                )
            )
            self._validate_teacher_sources(config)

        self.last_prefix_distribution_loss = None
        self.last_direction_trajectory_loss = None
        self.last_magnitude_trajectory_loss = None
        self.last_direction_magnitude_diagnostics = None

    def _validate_teacher_sources(self, config):
        expected_seed = int(config["teacher_seed"])
        sources = {
            "final Top-K": self.teacher_topk_store,
            "state trajectory": self.teacher_trajectory_store,
            "unified prefix logits": self.teacher_unified_prefix_store,
        }
        checkpoints = {}
        for name, store in sources.items():
            if store is None:
                raise ValueError(f"Missing required teacher source: {name}.")
            metadata = getattr(store, "metadata", None)
            if not isinstance(metadata, dict):
                raise ValueError(f"{name} metadata is unavailable.")
            source_seed = int(metadata.get("seed", -1))
            if source_seed != expected_seed:
                raise ValueError(
                    f"{name} seed={source_seed}, expected teacher seed="
                    f"{expected_seed}, student seed={config['seed']}."
                )
            checkpoint = str(metadata.get("checkpoint", ""))
            checkpoints[name] = Path(checkpoint).name if checkpoint else ""

        if any(not checkpoint for checkpoint in checkpoints.values()):
            raise ValueError(
                "A teacher source is missing checkpoint metadata: "
                f"{checkpoints}"
            )
        if len(set(checkpoints.values())) != 1:
            raise ValueError(
                "All teacher data must come from one checkpoint: "
                f"{checkpoints}"
            )
        if self.teacher_topk_store.topk != self.teacher_unified_prefix_store.topk:
            raise ValueError(
                "Final and unified-prefix stores use different Top-K sizes."
            )
        if len({len(store) for store in sources.values()}) != 1:
            raise ValueError(
                "Teacher sources contain different numbers of training samples."
            )

    @staticmethod
    def _prefix_candidate_availability(
        item_seq,
        prefix_lengths,
        candidate_items,
        candidate_mask,
        item_num,
    ):
        """Mask unified candidates already observed at each causal prefix."""
        if candidate_items.size(1) == 0:
            raise ValueError("Unified candidate width cannot be zero.")
        searchable_items = candidate_items.masked_fill(
            ~candidate_mask,
            item_num,
        )
        insertion_positions = torch.searchsorted(
            searchable_items,
            item_seq.contiguous(),
        )
        safe_positions = insertion_positions.clamp_max(
            candidate_items.size(1) - 1
        )
        located_items = candidate_items.gather(1, safe_positions)
        located_valid = candidate_mask.gather(1, safe_positions)
        history_item_in_union = (
            (item_seq != 0)
            & located_valid
            & (located_items == item_seq)
            & (insertion_positions < candidate_items.size(1))
        )

        sequence_positions = torch.arange(
            item_seq.size(1),
            device=item_seq.device,
        ).unsqueeze(0)
        availability = []
        for prefix_index in range(prefix_lengths.size(1)):
            included_history = history_item_in_union & (
                sequence_positions
                < prefix_lengths[:, prefix_index].unsqueeze(1)
            )
            seen_counts = torch.zeros_like(
                candidate_items,
                dtype=torch.int32,
            )
            seen_counts.scatter_add_(
                dim=1,
                index=safe_positions,
                src=included_history.to(torch.int32),
            )
            availability.append(candidate_mask & (seen_counts == 0))
        return torch.stack(availability, dim=1)

    def _combined_trajectory_losses(
        self,
        item_seq,
        item_seq_len,
        behavior_seq,
        full_sequence_state,
        sample_ids,
        pos_items,
        device,
    ):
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
        zero = full_sequence_state.new_zeros(())
        if not need_state and not need_prediction:
            return zero, zero, zero, zero, None

        state_prefix_lengths, state_prefix_mask, teacher_states = (
            self.teacher_trajectory_store.get_batch(
                sample_ids=sample_ids,
                sequence_lengths=item_seq_len,
                target_items=pos_items,
                device=device,
            )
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
                    "State and unified prediction files use different prefixes."
                )
            if not torch.equal(unified_prefix_mask, state_prefix_mask):
                raise ValueError(
                    "State and unified prediction prefix masks differ."
                )

        # All trajectory objectives share these four student prefix states.
        student_states = self._student_prefix_states(
            item_seq=item_seq,
            item_seq_len=item_seq_len,
            behavior_seq=behavior_seq,
            prefix_lengths=state_prefix_lengths,
            full_sequence_state=full_sequence_state,
        )

        state_loss = zero
        if need_state:
            projected_student_states = self.trajectory_projector(student_states)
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
                    "A prefix has fewer available unified candidates than Top-K; "
                    "teacher and student sequences may be misaligned."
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

        full_sequence_state = self.forward(
            item_seq,
            item_seq_len,
            behavior_seq,
        )
        logits = torch.matmul(
            full_sequence_state,
            self.item_embedding.weight.transpose(0, 1),
        )
        rec_loss = self.loss_fct(logits, pos_items)
        final_kd_loss = self._logit_kd_loss(
            full_sequence_state,
            sample_ids,
            item_seq_len,
            pos_items,
            device,
        )
        (
            state_trajectory_loss,
            prefix_distribution_loss,
            direction_trajectory_loss,
            magnitude_trajectory_loss,
            diagnostics,
        ) = self._combined_trajectory_losses(
            item_seq=item_seq,
            item_seq_len=item_seq_len,
            behavior_seq=behavior_seq,
            full_sequence_state=full_sequence_state,
            sample_ids=sample_ids,
            pos_items=pos_items,
            device=device,
        )

        self.last_rec_loss = rec_loss.detach()
        self.last_kd_loss = final_kd_loss.detach()
        self.last_trajectory_loss = state_trajectory_loss.detach()
        self.last_prefix_distribution_loss = prefix_distribution_loss.detach()
        self.last_direction_trajectory_loss = direction_trajectory_loss.detach()
        self.last_magnitude_trajectory_loss = magnitude_trajectory_loss.detach()
        self.last_direction_magnitude_diagnostics = diagnostics

        losses = [rec_loss]
        if self.kd_enabled and self.kd_weight > 0:
            losses.append(self.kd_weight * final_kd_loss)
        if self.trajectory_enabled and self.trajectory_weight > 0:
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
