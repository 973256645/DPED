"""Candidate-space ablation for efficient SharedTeacher RCE-DPED.

The production model distils every auxiliary prefix on the global union of
the four exported teacher Top-K lists.  This ablation keeps RCE-KD, hidden
state trajectory KD, model architecture, teacher artifacts, and all loss
weights unchanged, and varies only the support of the auxiliary prefix KL:

``global_union``
    Every auxiliary prefix uses the complete four-prefix union (the proposed
    method and exact reference behaviour).
``adjacent_union``
    Prefix p uses the union of the reconstructed teacher Top-K lists at p and
    p+1.  The final prefix uses its own Top-K for diagnostic computations.
``final_topk``
    Every prefix uses the reconstructed teacher Top-K at the final prefix.

All supports are intersected with the original causal availability mask, so
items already observed at a prefix never enter its distillation distribution.
No additional teacher export is required.
"""

import torch
import torch.nn.functional as F

from mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient import (
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
)


class Mamba4RecBehaviorP3State2RCEDPEDCandidateSpaceAblation(
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient
):
    """Efficient RCE-DPED with a selectable prefix-KL candidate support."""

    SUPPORTED_CANDIDATE_SPACE_MODES = (
        "global_union",
        "adjacent_union",
        "final_topk",
    )

    def __init__(self, config, dataset):
        super(
            Mamba4RecBehaviorP3State2RCEDPEDCandidateSpaceAblation,
            self,
        ).__init__(config, dataset)
        self.candidate_space_mode = str(
            config["candidate_space_mode"]
        ).strip().lower()
        if (
            self.candidate_space_mode
            not in self.SUPPORTED_CANDIDATE_SPACE_MODES
        ):
            raise ValueError(
                "candidate_space_mode must be one of "
                f"{self.SUPPORTED_CANDIDATE_SPACE_MODES}, got "
                f"{self.candidate_space_mode!r}."
            )

        config_dict = getattr(config, "final_config_dict", {})
        self.equal_candidate_count_enabled = bool(
            config_dict.get("equal_candidate_count_enabled", False)
        )
        self.equal_candidate_target_count = int(
            config_dict.get(
                "equal_candidate_target_count",
                self.prefix_distribution_topk,
            )
        )
        self.equal_candidate_hash_seed = int(
            config_dict.get("equal_candidate_hash_seed", 20260924)
        )
        if self.equal_candidate_target_count <= 1:
            raise ValueError(
                "equal_candidate_target_count must be greater than one."
            )
        self._last_equal_candidate_raw = None
        self._equal_candidate_running = {
            name: {
                "count": 0,
                "sum": 0.0,
                "sum_sq": 0.0,
                "min": float("inf"),
                "max": float("-inf"),
            }
            for name in (
                "selected",
                "global_source",
                "adjacent_source",
                "final_source",
            )
        }
        self._equal_candidate_shortage_count = 0
        self._equal_candidate_low_support_count = 0
        self._candidate_axis_checked = False

    def _check_candidate_axis_once(
        self,
        candidate_items,
        candidate_mask,
        teacher_logits,
        student_logits,
    ):
        """Recheck de-duplication and logit alignment at model integration."""
        if self._candidate_axis_checked:
            return
        if not torch.equal(candidate_mask, candidate_items != 0):
            raise ValueError(
                "candidate_mask is inconsistent with padding item zero."
            )
        active_pairs = candidate_mask[:, 1:] & candidate_mask[:, :-1]
        non_increasing = candidate_items[:, 1:] <= candidate_items[:, :-1]
        if torch.any(active_pairs & non_increasing):
            raise ValueError(
                "Candidate IDs must be strictly increasing and de-duplicated."
            )
        expected_shape = (
            candidate_items.size(0),
            teacher_logits.size(1),
            candidate_items.size(1),
        )
        if teacher_logits.shape != expected_shape:
            raise ValueError(
                "Teacher logits do not use the candidate-item axis."
            )
        if student_logits.shape != teacher_logits.shape:
            raise ValueError(
                "Teacher and student logits are not positionally aligned."
            )
        self._candidate_axis_checked = True

    def _reconstruct_teacher_prefix_topk_mask(
        self,
        teacher_logits,
        prefix_candidate_mask,
    ):
        """Recover each exported prefix's history-masked teacher Top-K."""
        valid_counts = prefix_candidate_mask.sum(dim=-1)
        if torch.any(valid_counts < self.prefix_distribution_topk):
            raise ValueError(
                "A prefix has fewer available candidates than the exported "
                "Top-K; the teacher artifacts and student data may be "
                "misaligned."
            )
        masked_logits = teacher_logits.detach().to(torch.float32).masked_fill(
            ~prefix_candidate_mask,
            -float("inf"),
        )
        # The artifact loader verifies that active candidate IDs are strictly
        # increasing.  Stable sorting therefore resolves equal logits by the
        # smaller item ID, making reconstruction deterministic across runs.
        ranked_indices = torch.argsort(
            masked_logits,
            dim=-1,
            descending=True,
            stable=True,
        )
        topk_indices = ranked_indices[..., : self.prefix_distribution_topk]
        topk_mask = torch.zeros_like(prefix_candidate_mask)
        topk_mask.scatter_(dim=-1, index=topk_indices, value=True)
        return topk_mask & prefix_candidate_mask

    @staticmethod
    def _candidate_source_masks(
        prefix_candidate_mask,
        teacher_prefix_topk_mask,
    ):
        """Return all three history-valid source pools on one item axis."""
        global_source = prefix_candidate_mask
        final_topk = teacher_prefix_topk_mask[:, -1:].expand_as(
            prefix_candidate_mask
        )
        final_source = prefix_candidate_mask & final_topk

        adjacent_source = torch.zeros_like(prefix_candidate_mask)
        adjacent_union = (
            teacher_prefix_topk_mask[:, :-1]
            | teacher_prefix_topk_mask[:, 1:]
        )
        adjacent_source[:, :-1] = (
            prefix_candidate_mask[:, :-1] & adjacent_union
        )
        adjacent_source[:, -1] = (
            prefix_candidate_mask[:, -1]
            & teacher_prefix_topk_mask[:, -1]
        )
        return global_source, adjacent_source, final_source

    def _fixed_candidate_priority(
        self,
        candidate_items,
        sample_ids,
        prefix_count,
    ):
        """Label-free deterministic priority shared by all three strategies."""
        modulus = 2147483647
        items = candidate_items.to(torch.long).unsqueeze(1)
        samples = sample_ids.detach().to(
            device=candidate_items.device,
            dtype=torch.long,
        ).reshape(-1, 1, 1)
        base_priority = (
            items * 1103515245
            + samples * 12345
            + self.equal_candidate_hash_seed
        ).remainder(modulus)
        return base_priority.expand(-1, prefix_count, -1)

    @staticmethod
    def _select_by_priority(source_mask, budget, priority):
        """Select exactly ``budget`` entries per row without changing axes."""
        sentinel = 2147483647
        ranked = torch.argsort(
            priority.masked_fill(~source_mask, sentinel),
            dim=-1,
            descending=False,
            stable=True,
        )
        ranks_to_keep = torch.arange(
            source_mask.size(-1),
            device=source_mask.device,
        ).reshape(1, 1, -1) < budget.unsqueeze(-1)
        ranks_to_keep = ranks_to_keep.expand_as(ranked)
        selected = torch.zeros_like(source_mask)
        selected.scatter_(dim=-1, index=ranked, src=ranks_to_keep)
        return selected & source_mask

    def _select_prefix_candidate_mask(
        self,
        prefix_candidate_mask,
        teacher_prefix_topk_mask,
        candidate_items=None,
        sample_ids=None,
    ):
        """Construct a [B, 4, U] aligned support for the chosen mode."""
        (
            global_source,
            adjacent_source,
            final_source,
        ) = self._candidate_source_masks(
            prefix_candidate_mask=prefix_candidate_mask,
            teacher_prefix_topk_mask=teacher_prefix_topk_mask,
        )
        sources = {
            "global_union": global_source,
            "adjacent_union": adjacent_source,
            "final_topk": final_source,
        }

        if not self.equal_candidate_count_enabled:
            self._last_equal_candidate_raw = None
            return sources[self.candidate_space_mode]

        if candidate_items is None or sample_ids is None:
            raise ValueError(
                "Equal-candidate control requires candidate_items and "
                "sample_ids for deterministic label-free selection."
            )
        expected = (
            prefix_candidate_mask.size(0),
            prefix_candidate_mask.size(2),
        )
        if candidate_items.shape != expected:
            raise ValueError(
                "candidate_items and prefix masks use different item axes."
            )

        source_counts = torch.stack(
            (
                global_source.sum(dim=-1),
                adjacent_source.sum(dim=-1),
                final_source.sum(dim=-1),
            ),
            dim=-1,
        )
        budget = source_counts.min(dim=-1).values.clamp_max(
            self.equal_candidate_target_count
        )
        priority = self._fixed_candidate_priority(
            candidate_items=candidate_items,
            sample_ids=sample_ids,
            prefix_count=prefix_candidate_mask.size(1),
        )
        selected = self._select_by_priority(
            source_mask=sources[self.candidate_space_mode],
            budget=budget,
            priority=priority,
        )
        selected_counts = selected.sum(dim=-1)
        if not torch.equal(selected_counts, budget):
            raise RuntimeError(
                "Equal-candidate selection did not match the common budget."
            )
        if torch.any(selected & ~prefix_candidate_mask):
            raise RuntimeError(
                "A selected candidate is unavailable after history masking."
            )

        self._last_equal_candidate_raw = {
            "budget": budget.detach(),
            "selected_counts": selected_counts.detach(),
            "global_source_counts": source_counts[..., 0].detach(),
            "adjacent_source_counts": source_counts[..., 1].detach(),
            "final_source_counts": source_counts[..., 2].detach(),
        }
        return selected

    def _update_equal_candidate_running(
        self,
        auxiliary_prefix_mask,
    ):
        raw = self._last_equal_candidate_raw
        if raw is None:
            return
        values = torch.stack(
            (
                raw["selected_counts"],
                raw["global_source_counts"],
                raw["adjacent_source_counts"],
                raw["final_source_counts"],
            ),
            dim=-1,
        )[auxiliary_prefix_mask]
        if values.numel() == 0:
            return
        values = values.detach().to(device="cpu", dtype=torch.float64)
        names = (
            "selected",
            "global_source",
            "adjacent_source",
            "final_source",
        )
        for index, name in enumerate(names):
            column = values[:, index]
            stat = self._equal_candidate_running[name]
            stat["count"] += int(column.numel())
            stat["sum"] += float(column.sum().item())
            stat["sum_sq"] += float(column.square().sum().item())
            stat["min"] = min(stat["min"], float(column.min().item()))
            stat["max"] = max(stat["max"], float(column.max().item()))

        active_budget = raw["budget"][auxiliary_prefix_mask]
        self._equal_candidate_shortage_count += int(
            (
                active_budget < self.equal_candidate_target_count
            ).sum().item()
        )
        self._equal_candidate_low_support_count += int(
            (active_budget < 2).sum().item()
        )

    def get_equal_candidate_statistics(self):
        """Return aggregate training-time candidate-count diagnostics."""
        if not self.equal_candidate_count_enabled:
            return None
        result = {
            "target_count": self.equal_candidate_target_count,
            "hash_seed": self.equal_candidate_hash_seed,
            "selection_rule": (
                "fixed_hash(sample_id,item_id); common budget is "
                "min(target, Final, Adjacent, Global source counts)"
            ),
        }
        for name, stat in self._equal_candidate_running.items():
            count = stat["count"]
            if count == 0:
                result[name] = None
                continue
            mean = stat["sum"] / count
            variance = max(stat["sum_sq"] / count - mean * mean, 0.0)
            result[name] = {
                "observations": count,
                "mean": mean,
                "population_std": variance ** 0.5,
                "min": stat["min"],
                "max": stat["max"],
            }
        observations = self._equal_candidate_running["selected"]["count"]
        result["shortage_count"] = self._equal_candidate_shortage_count
        result["shortage_rate"] = (
            self._equal_candidate_shortage_count / observations
            if observations
            else 0.0
        )
        result["low_support_count"] = self._equal_candidate_low_support_count
        return result

    def _candidate_space_diagnostics(
        self,
        selected_mask,
        global_mask,
        teacher_prefix_topk_mask,
        auxiliary_prefix_mask,
    ):
        selected_counts = selected_mask.sum(dim=-1).to(torch.float32)
        global_counts = global_mask.sum(dim=-1).to(torch.float32)
        selected_ratio = selected_counts / global_counts.clamp_min(1.0)
        topk_counts = teacher_prefix_topk_mask.sum(dim=-1).to(torch.float32)
        topk_coverage = (
            selected_mask & teacher_prefix_topk_mask
        ).sum(dim=-1).to(torch.float32) / topk_counts.clamp_min(1.0)

        active_counts = selected_counts[auxiliary_prefix_mask]
        if active_counts.numel() == 0:
            selected_min = selected_counts.new_zeros(())
            selected_max = selected_counts.new_zeros(())
        else:
            selected_min = active_counts.min()
            selected_max = active_counts.max()

        masked_mean = self.direction_magnitude_loss_fct._masked_mean
        result = {
            "candidate_space_selected_count_mean": masked_mean(
                selected_counts,
                auxiliary_prefix_mask,
            ).detach(),
            "candidate_space_selected_count_min": selected_min.detach(),
            "candidate_space_selected_count_max": selected_max.detach(),
            "candidate_space_selected_to_global_ratio": masked_mean(
                selected_ratio,
                auxiliary_prefix_mask,
            ).detach(),
            "candidate_space_current_topk_coverage": masked_mean(
                topk_coverage,
                auxiliary_prefix_mask,
            ).detach(),
        }
        if self.equal_candidate_count_enabled:
            self._update_equal_candidate_running(auxiliary_prefix_mask)
            raw = self._last_equal_candidate_raw
            budget = raw["budget"].to(torch.float32)
            shortage = (
                raw["budget"] < self.equal_candidate_target_count
            ).to(torch.float32)
            result.update(
                {
                    "equal_candidate_budget_mean": masked_mean(
                        budget,
                        auxiliary_prefix_mask,
                    ).detach(),
                    "equal_candidate_shortage_rate": masked_mean(
                        shortage,
                        auxiliary_prefix_mask,
                    ).detach(),
                    "equal_candidate_index_alignment_checked": (
                        selected_counts.new_ones(())
                    ).detach(),
                }
            )
        return result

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
        """Compute DPED with only the prefix-KL support changed."""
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
            self._check_candidate_axis_once(
                candidate_items=candidate_items,
                candidate_mask=candidate_mask,
                teacher_logits=teacher_logits,
                student_logits=student_logits,
            )
            global_prefix_candidate_mask = (
                self._prefix_candidate_availability(
                    item_seq=item_seq,
                    prefix_lengths=unified_prefix_lengths,
                    candidate_items=candidate_items,
                    candidate_mask=candidate_mask,
                    item_num=self.n_items,
                )
            )
            teacher_prefix_topk_mask = (
                self._reconstruct_teacher_prefix_topk_mask(
                    teacher_logits=teacher_logits,
                    prefix_candidate_mask=global_prefix_candidate_mask,
                )
            )
            selected_prefix_candidate_mask = (
                self._select_prefix_candidate_mask(
                    prefix_candidate_mask=global_prefix_candidate_mask,
                    teacher_prefix_topk_mask=teacher_prefix_topk_mask,
                    candidate_items=candidate_items,
                    sample_ids=sample_ids,
                )
            )

            auxiliary_prefix_mask = unified_prefix_mask & (
                unified_prefix_lengths < item_seq_len.unsqueeze(1)
            )
            auxiliary_prefix_mask[:, -1] = False
            selected_counts = selected_prefix_candidate_mask.sum(dim=-1)
            common_transition_counts = (
                selected_prefix_candidate_mask[:, :-1]
                & selected_prefix_candidate_mask[:, 1:]
            ).sum(dim=-1)
            if self.equal_candidate_count_enabled:
                # A rare undersized pool is handled identically for all modes:
                # use the common available budget and skip only objectives that
                # would have fewer than two support items.  The event remains
                # visible in the accumulated shortage diagnostics.
                loss_auxiliary_prefix_mask = auxiliary_prefix_mask & (
                    selected_counts >= 2
                )
                loss_transition_mask = transition_mask & (
                    common_transition_counts >= 2
                )
            else:
                if torch.any(
                    auxiliary_prefix_mask & (selected_counts < 2)
                ):
                    raise ValueError(
                        "The selected candidate-space mode produced fewer "
                        "than two candidates at an active auxiliary prefix."
                    )
                if torch.any(
                    transition_mask & (common_transition_counts < 2)
                ):
                    raise ValueError(
                        "The selected candidate-space mode produced fewer "
                        "than two common candidates for an active transition."
                    )
                loss_auxiliary_prefix_mask = auxiliary_prefix_mask
                loss_transition_mask = transition_mask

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
                prefix_candidate_mask=selected_prefix_candidate_mask,
                prefix_mask=unified_prefix_mask,
                auxiliary_prefix_mask=loss_auxiliary_prefix_mask,
                transition_mask=loss_transition_mask,
            )
            diagnostics.update(
                self._candidate_space_diagnostics(
                    selected_mask=selected_prefix_candidate_mask,
                    global_mask=global_prefix_candidate_mask,
                    teacher_prefix_topk_mask=teacher_prefix_topk_mask,
                    auxiliary_prefix_mask=auxiliary_prefix_mask,
                )
            )

        return (
            state_loss,
            prefix_loss,
            direction_loss,
            magnitude_loss,
            diagnostics,
        )
