"""Candidate-space control for the efficient SharedTeacher DPED model.

The cached teacher scores have shape [batch, prefix, global-candidate].
For each auxiliary prefix, Local-prefix selects that teacher's highest-scoring
K *available* items from the cached union. Matched Global Union selects K
available items from the same union using a fixed, label-independent hash.
Recommendation, final-state RCE-KD, and state-alignment terms are inherited.
Prefix KL uses the original loss function's prefix-only computation so the
disabled direction/magnitude objectives are never evaluated. The original
full Global Union is also available.

Exact reconstruction of full-catalogue local Top-K requires the cached union
to contain the teacher's Top-K after history masking at every prefix. The
MBHT unified-prefix exporter does so; the metadata is checked below. Scores
saved as float16 can nevertheless change ties near a Top-K boundary, so
float32 cache scores or directly stored prefix Top-K IDs are preferable for
an exact audit of membership.
"""

import torch
import torch.nn.functional as F

from mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient import (
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
)


class Mamba4RecBehaviorP3State2RCEDPEDLocalPrefixEfficient(
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient
):
    STRATEGIES = {"local_prefix", "global_union_matched", "global_union_full"}
    HASH_MODULUS = 2147483647
    HASH_SEED = 20260924

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.prefix_candidate_strategy = config["prefix_candidate_strategy"]
        if self.prefix_candidate_strategy not in self.STRATEGIES:
            raise ValueError(
                "prefix_candidate_strategy must be one of "
                f"{sorted(self.STRATEGIES)}"
            )
        if self.prefix_candidate_strategy != "global_union_full":
            construction = self.teacher_unified_prefix_store.metadata.get(
                "candidate_construction"
            )
            if construction != "union_of_history_masked_topk_from_four_prefixes":
                raise ValueError(
                    "Local-prefix reconstruction requires a union of "
                    "history-masked teacher Top-K sets; cache metadata says "
                    f"{construction!r}."
                )
        if self.prefix_candidate_strategy != "global_union_full" and (
            self.direction_magnitude_enabled
            and (
                self.direction_trajectory_weight > 0
                or self.magnitude_trajectory_weight > 0
            )
        ):
            raise ValueError(
                "Disable direction/magnitude losses for the isolated "
                "Local-prefix candidate-space comparison."
            )
        self.last_candidate_space_diagnostics = {}

    @classmethod
    def _matched_masks(
        cls,
        teacher_logits,
        candidate_items,
        available_mask,
        sample_ids,
        k,
        item_num,
    ):
        """Return local and hashed-global masks, both with exactly K items.

        Teacher scores choose the local Top-K *after* the existing history
        mask. The hash is the same fixed (sample ID, item ID) priority used
        for the matched-candidate experiment; neither ground-truth items nor
        validation/test labels influence selection.
        """
        if teacher_logits.ndim != 3 or available_mask.shape != teacher_logits.shape:
            raise ValueError("Teacher logits and availability must be [B, P, U].")
        if candidate_items.shape != (
            teacher_logits.size(0), teacher_logits.size(2)
        ):
            raise ValueError("Candidate items must have shape [B, U].")
        if k <= 0 or k > teacher_logits.size(-1):
            raise ValueError("Invalid prefix candidate budget K.")
        if torch.any(available_mask.sum(dim=-1) < k):
            raise ValueError(
                "Fewer than K available union candidates at a prefix; "
                "the two matched strategies cannot be compared as requested."
            )

        local_scores = teacher_logits.masked_fill(~available_mask, -torch.inf)
        top_scores, top_indices = local_scores.topk(k, dim=-1)
        if not torch.isfinite(top_scores).all():
            raise ValueError("Non-finite teacher scores among local Top-K items.")
        local_mask = torch.zeros_like(available_mask, dtype=torch.bool)
        local_mask.scatter_(-1, top_indices, True)

        ids = torch.as_tensor(
            sample_ids, device=candidate_items.device, dtype=torch.long
        ).reshape(-1)
        if ids.numel() != candidate_items.size(0):
            raise ValueError("One sample ID is needed for every batch row.")
        if torch.any(ids < 0) or torch.any(candidate_items < 0):
            raise ValueError("The fixed hash requires non-negative IDs.")

        priorities = torch.remainder(
            1103515245 * candidate_items.to(torch.long)
            + 12345 * ids[:, None]
            + cls.HASH_SEED,
            cls.HASH_MODULUS,
        )
        # Break the rare hash collision by item ID without using labels.
        keys = priorities * (int(item_num) + 1) + candidate_items.to(torch.long)
        keys = keys[:, None, :].expand_as(available_mask).masked_fill(
            ~available_mask, torch.iinfo(torch.long).max
        )
        selected_indices = keys.argsort(dim=-1)[..., :k]
        global_mask = torch.zeros_like(available_mask, dtype=torch.bool)
        global_mask.scatter_(-1, selected_indices, True)

        if torch.any(local_mask & ~available_mask):
            raise AssertionError("Local selection contains a masked item.")
        if torch.any(global_mask & ~available_mask):
            raise AssertionError("Global selection contains a masked item.")
        return local_mask, global_mask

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
        need_direction_or_magnitude = self.direction_magnitude_enabled and (
            self.direction_trajectory_weight > 0
            or self.magnitude_trajectory_weight > 0
        )
        if self.prefix_candidate_strategy == "global_union_full" and (
            need_direction_or_magnitude
            or not (
                self.prefix_distribution_enabled
                and self.prefix_distribution_weight > 0
            )
        ):
            self.last_candidate_space_diagnostics = {}
            return super()._trajectory_losses_from_preloaded_teacher(
                item_seq=item_seq,
                item_seq_len=item_seq_len,
                sample_ids=sample_ids,
                pos_items=pos_items,
                student_states=student_states,
                trajectory_batch=trajectory_batch,
                device=device,
            )

        need_state = self.trajectory_enabled and self.trajectory_weight > 0
        need_prefix = (
            self.prefix_distribution_enabled
            and self.prefix_distribution_weight > 0
        )
        if not need_prefix:
            raise ValueError("This comparison requires prefix-level KL to be enabled.")
        if trajectory_batch is None:
            raise ValueError("The teacher trajectory batch is missing.")
        zero = student_states.new_zeros(())
        state_prefix_lengths, state_prefix_mask, teacher_states = trajectory_batch
        (
            unified_prefix_lengths,
            unified_prefix_mask,
            transition_mask,
            candidate_items,
            candidate_mask,
            teacher_logits,
        ) = self.teacher_unified_prefix_store.get_batch(
            sample_ids=sample_ids,
            sequence_lengths=item_seq_len,
            target_items=pos_items,
            device=device,
        )
        if not torch.equal(unified_prefix_lengths, state_prefix_lengths):
            raise ValueError("The two teacher caches have different prefix lengths.")
        if not torch.equal(unified_prefix_mask, state_prefix_mask):
            raise ValueError("The two teacher caches have different prefix masks.")

        state_loss = zero
        if need_state:
            projected = self.trajectory_projector(student_states)
            teacher_point_states = teacher_states
            if self.trajectory_normalize:
                hidden_size = projected.size(-1)
                projected = F.layer_norm(projected, (hidden_size,))
                teacher_point_states = F.layer_norm(
                    teacher_point_states, (hidden_size,)
                )
            point_losses = F.mse_loss(
                projected, teacher_point_states, reduction="none"
            ).mean(dim=-1)
            valid_points = state_prefix_mask.to(dtype=point_losses.dtype)
            state_loss = (point_losses * valid_points).sum() / (
                valid_points.sum().clamp_min(1.0)
            )

        candidate_embeddings = self.item_embedding(candidate_items)
        student_logits = torch.einsum(
            "bph,buh->bpu", student_states, candidate_embeddings
        )
        available_mask = self._prefix_candidate_availability(
            item_seq=item_seq,
            prefix_lengths=unified_prefix_lengths,
            candidate_items=candidate_items,
            candidate_mask=candidate_mask,
            item_num=self.n_items,
        )
        k = int(self.prefix_distribution_topk)
        if self.prefix_candidate_strategy == "global_union_full":
            selected_mask = available_mask
        else:
            local_mask, global_mask = self._matched_masks(
                teacher_logits=teacher_logits,
                candidate_items=candidate_items,
                available_mask=available_mask,
                sample_ids=sample_ids,
                k=k,
                item_num=self.n_items,
            )
            selected_mask = (
                local_mask
                if self.prefix_candidate_strategy == "local_prefix"
                else global_mask
            )
        auxiliary_prefix_mask = unified_prefix_mask & (
            unified_prefix_lengths < item_seq_len.unsqueeze(1)
        )
        auxiliary_prefix_mask[:, -1] = False
        # The combined forward computes adjacent-prefix direction/magnitude
        # losses even when their weights are zero. Local Top-K sets need not
        # overlap, so call only the original prefix-KL subroutine here.
        self.direction_magnitude_loss_fct._validate_inputs(
            student_logits=student_logits,
            teacher_logits=teacher_logits,
            candidate_items=candidate_items,
            candidate_mask=candidate_mask,
            prefix_candidate_mask=selected_mask,
            prefix_mask=unified_prefix_mask,
            auxiliary_prefix_mask=auxiliary_prefix_mask,
            transition_mask=transition_mask,
        )
        prefix_loss, _ = self.direction_magnitude_loss_fct._prefix_distribution_loss(
            student_logits=student_logits,
            teacher_logits=teacher_logits.detach(),
            prefix_candidate_mask=selected_mask,
            auxiliary_prefix_mask=auxiliary_prefix_mask,
        )
        if self.prefix_candidate_strategy == "global_union_full":
            self.last_candidate_space_diagnostics = {}
        else:
            self.last_candidate_space_diagnostics = {
                "selected_per_prefix": float(k),
                "available_union_mean": float(
                    available_mask.sum(dim=-1).to(torch.float).mean().item()
                ),
                "local_global_overlap_mean": float(
                    (local_mask & global_mask).sum(dim=-1)
                    .to(torch.float).mean().item()
                ),
            }
        return state_loss, prefix_loss, zero, zero, None
