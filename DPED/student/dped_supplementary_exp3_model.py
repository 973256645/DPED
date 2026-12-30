"""Auxiliary prefix objectives on the same history-masked candidate union."""

import torch
import torch.nn.functional as F

from mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient import (
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
)


def masked_soft_cross_entropy(student, teacher, valid, temperature):
    student_log_prob = F.log_softmax(
        (student / temperature).masked_fill(~valid, -torch.inf), dim=-1
    ).masked_fill(~valid, 0.0)
    teacher_prob = F.softmax(
        (teacher / temperature).masked_fill(~valid, -torch.inf), dim=-1
    )
    return -(teacher_prob * student_log_prob).sum(dim=-1)


def restricted_prefix_rce(student, teacher, available, settings, generator):
    """Apply RCE-KD to slots in the shared pool for each active prefix."""
    width = student.size(1)
    counts = available.sum(dim=1)
    pool_width = min(settings.student_pool_size, width)
    top_width = min(
        settings.teacher_topk, settings.student_topk, settings.interesting_count, pool_width
    )
    pool_counts = counts.clamp_max(pool_width)
    top_counts = (pool_counts // 2).clamp_max(top_width)
    pool_valid = torch.arange(pool_width, device=student.device)[None, :] < pool_counts[:, None]
    top_valid = torch.arange(top_width, device=student.device)[None, :] < top_counts[:, None]

    # Each index is a column of this prefix's candidate pool.
    student_pool = student.detach().masked_fill(~available, -torch.inf).topk(
        pool_width, dim=1
    ).indices
    anchors = student_pool[:, :top_width]
    teacher_top = teacher.masked_fill(~available, -torch.inf).topk(
        top_width, dim=1
    ).indices
    teacher_membership = torch.zeros_like(available).scatter(1, teacher_top, top_valid)
    teacher_in_pool = teacher_membership.gather(1, student_pool) & pool_valid
    suffix_count = teacher_in_pool.flip((1,)).cumsum(dim=1).flip((1,))
    suffix_count = suffix_count.float().clamp_max(settings.max_teacher_count)
    if settings.sample_rank:
        ranks = torch.arange(1, pool_width + 1, device=student.device, dtype=torch.float32)
        sampling_logits = (-ranks / settings.sampling_temperature)[None, :].expand_as(suffix_count)
    else:
        sampling_logits = (suffix_count + 1.0) / settings.sampling_temperature

    # Gumbel Top-K draws a weighted sample without replacement and supports row-wise K.
    noise = torch.empty_like(sampling_logits).exponential_(generator=generator)
    sample_keys = sampling_logits - noise.clamp_min(torch.finfo(noise.dtype).tiny).log()
    sampled_ranks = sample_keys.masked_fill(~pool_valid, -torch.inf).topk(
        top_width, dim=1
    ).indices
    interesting = student_pool.gather(1, sampled_ranks)

    tau = settings.temperature
    anchor = masked_soft_cross_entropy(
        student.gather(1, anchors), teacher.gather(1, anchors), top_valid, tau
    )
    anchor_membership = torch.zeros_like(available).scatter(1, anchors, top_valid)
    interesting_membership = torch.zeros_like(available).scatter(1, interesting, top_valid)
    occupied = anchor_membership | interesting_membership
    remaining_teacher = top_valid & ~occupied.gather(1, teacher_top)
    repair_indices = torch.cat((interesting, teacher_top), dim=1)
    repair_valid = torch.cat((top_valid, remaining_teacher), dim=1)
    repair = masked_soft_cross_entropy(
        student.gather(1, repair_indices), teacher.gather(1, repair_indices), repair_valid, tau
    )
    teacher_in_interesting = teacher_membership.gather(1, interesting) & top_valid
    overlap = teacher_in_interesting.sum(dim=1).float() / top_counts.float()
    repair_weight = torch.exp(-settings.beta * overlap)
    loss = ((1.0 - repair_weight) * anchor + repair_weight * repair).mean()
    return loss, {
        "mean_student_pool_size": pool_counts.float().mean(),
        "mean_effective_topk": top_counts.float().mean(),
        "mean_teacher_interesting_overlap": overlap.mean(),
        "mean_repair_weight": repair_weight.mean(),
    }


class Mamba4RecDPEDSupplementaryExp3(Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient):
    """Use common final-state supervision and switch only the auxiliary ranking loss."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.method = config["exp3_method"]
        if self.method not in ("dped_prefix_only", "prefix_rce_kd"):
            raise ValueError(f"Unknown Experiment 3 method: {self.method}")
        if self.trajectory_weight != 0 or self.direction_magnitude_enabled:
            raise ValueError("Experiment 3 compares the auxiliary ranking losses without state or transition losses.")
        if not self.prefix_distribution_enabled or not self.rce_kd_enabled:
            raise ValueError("Experiment 3 requires final RCE-KD and the unified auxiliary-prefix cache.")
        if self.prefix_distribution_weight <= 0 or self.rce_kd_weight <= 0:
            raise ValueError("Experiment 3 requires positive final and auxiliary loss weights.")
        self.prefix_sampling_seed = int(config["seed"]) + 1_000_000
        self.prefix_generator = None

    def _trajectory_losses_from_preloaded_teacher(
        self, item_seq, item_seq_len, sample_ids, pos_items, student_states, trajectory_batch, device
    ):
        state_lengths, state_mask, _ = trajectory_batch
        (
            prefix_lengths,
            prefix_mask,
            _,
            candidate_items,
            candidate_mask,
            teacher_logits,
        ) = self.teacher_unified_prefix_store.get_batch(
            sample_ids=sample_ids,
            sequence_lengths=item_seq_len,
            target_items=pos_items,
            device=device,
        )
        if not torch.equal(state_lengths, prefix_lengths) or not torch.equal(state_mask, prefix_mask):
            raise ValueError("The state and unified caches disagree on the prefix endpoints or masks.")

        candidate_availability = self._prefix_candidate_availability(
            item_seq=item_seq,
            prefix_lengths=prefix_lengths,
            candidate_items=candidate_items,
            candidate_mask=candidate_mask,
            item_num=self.n_items,
        )
        auxiliary = prefix_mask & (prefix_lengths < item_seq_len[:, None])
        auxiliary[:, -1] = False
        candidate_counts = candidate_availability.sum(dim=-1)
        active = auxiliary & (candidate_counts >= 2)
        diagnostics = {
            "valid_auxiliary_prefixes": active.sum(),
            "skipped_auxiliary_prefixes_below_two_candidates": (auxiliary & ~active).sum(),
        }

        zero = student_states.new_zeros(())
        if not active.any():
            return zero, zero, zero, zero, diagnostics

        # Score each union once per history. Index the same active prefix rows for both losses.
        candidate_embeddings = self.item_embedding(candidate_items)
        student_logits = torch.einsum("bph,buh->bpu", student_states, candidate_embeddings)
        student = student_logits[active].float()
        teacher = teacher_logits[active].detach().float()
        available = candidate_availability[active]
        active_counts = candidate_counts[active]
        diagnostics.update({
            "mean_available_candidates": active_counts.float().mean(),
            "min_available_candidates": active_counts.min(),
            "max_available_candidates": active_counts.max(),
        })

        if self.method == "dped_prefix_only":
            prefix_loss, _ = self.direction_magnitude_loss_fct._prefix_distribution_loss(
                student_logits=student,
                teacher_logits=teacher,
                prefix_candidate_mask=available,
                auxiliary_prefix_mask=torch.ones_like(active_counts, dtype=torch.bool),
            )
        else:
            if self.prefix_generator is None:
                self.prefix_generator = torch.Generator(device=student.device)
                self.prefix_generator.manual_seed(self.prefix_sampling_seed)
            prefix_loss, rce_diagnostics = restricted_prefix_rce(
                student, teacher, available, self.rce_kd_loss_fct, self.prefix_generator
            )
            diagnostics.update(rce_diagnostics)

        # The parent multiplies this auxiliary term by prefix_distribution_weight.
        return zero, prefix_loss, zero, zero, diagnostics
