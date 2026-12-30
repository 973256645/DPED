"""Rejuvenated Cross-Entropy KD for sequential recommendation.

This module follows the official RCE-KD objective while adapting its user-wise
candidate construction to one sequence sample at a time. The teacher Top-K is
loaded from disk, whereas scores for the student's current candidates are
reconstructed from the stored final MBHT state and the frozen MBHT item
embedding matrix. Therefore, unknown teacher scores are never fabricated.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn


class RejuvenatedCrossEntropyKDLoss(nn.Module):
    """Official-style RCE-KD loss with per-batch dynamic student candidates."""

    def __init__(
        self,
        teacher_item_embedding: torch.Tensor,
        teacher_topk: int = 100,
        student_topk: int = 100,
        interesting_count: int = 100,
        student_pool_size: int = 200,
        temperature: float = 1.0,
        sampling_temperature: float = 10.0,
        beta: float = 5.0,
        sample_rank: bool = False,
        max_teacher_count: float = 50.0,
        exclude_history: bool = True,
        exclude_target: bool = True,
    ):
        super(RejuvenatedCrossEntropyKDLoss, self).__init__()

        if not torch.is_tensor(teacher_item_embedding):
            raise TypeError("teacher_item_embedding must be a tensor.")
        if teacher_item_embedding.dim() != 2:
            raise ValueError(
                "teacher_item_embedding must have shape [item_num, D]."
            )
        if not teacher_item_embedding.is_floating_point():
            raise TypeError("teacher_item_embedding must be floating point.")
        if not torch.isfinite(teacher_item_embedding).all():
            raise ValueError("teacher_item_embedding contains NaN or Inf.")

        self.teacher_topk = int(teacher_topk)
        self.student_topk = int(student_topk)
        self.interesting_count = int(interesting_count)
        self.student_pool_size = int(student_pool_size)
        self.temperature = float(temperature)
        self.sampling_temperature = float(sampling_temperature)
        self.beta = float(beta)
        self.sample_rank = bool(sample_rank)
        self.max_teacher_count = float(max_teacher_count)
        self.exclude_history = bool(exclude_history)
        self.exclude_target = bool(exclude_target)

        if self.teacher_topk <= 0:
            raise ValueError("teacher_topk must be positive.")
        if self.student_topk <= 0:
            raise ValueError("student_topk must be positive.")
        if self.interesting_count <= 0:
            raise ValueError("interesting_count must be positive.")
        if self.student_pool_size <= 0:
            raise ValueError("student_pool_size must be positive.")
        if self.student_topk > self.student_pool_size:
            raise ValueError("student_topk cannot exceed student_pool_size.")
        if self.interesting_count > self.student_pool_size:
            raise ValueError(
                "interesting_count cannot exceed student_pool_size."
            )
        if self.temperature <= 0:
            raise ValueError("temperature must be positive.")
        if self.sampling_temperature <= 0:
            raise ValueError("sampling_temperature must be positive.")
        if self.beta < 0:
            raise ValueError("beta cannot be negative.")
        if self.max_teacher_count <= 0:
            raise ValueError("max_teacher_count must be positive.")

        embedding = teacher_item_embedding.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        self.register_buffer("teacher_item_embedding", embedding)
        self.last_diagnostics: Dict[str, float] = {}

    @staticmethod
    def _rowwise_membership(
        items: torch.Tensor,
        candidate_set: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if candidate_set is None or candidate_set.numel() == 0:
            return torch.zeros_like(items, dtype=torch.bool)
        return (
            items.unsqueeze(-1) == candidate_set.unsqueeze(1)
        ).any(dim=-1)

    def _validate_inputs(
        self,
        student_logits: torch.Tensor,
        teacher_state: torch.Tensor,
        teacher_top_items: torch.Tensor,
        teacher_top_scores: torch.Tensor,
        history_items: Optional[torch.Tensor],
        target_items: Optional[torch.Tensor],
    ) -> None:
        if student_logits.dim() != 2:
            raise ValueError("student_logits must have shape [B, item_num].")
        if teacher_state.dim() != 2:
            raise ValueError("teacher_state must have shape [B, D_teacher].")
        if teacher_top_items.dim() != 2:
            raise ValueError("teacher_top_items must have shape [B, K].")
        if teacher_top_scores.shape != teacher_top_items.shape:
            raise ValueError(
                "teacher_top_scores and teacher_top_items must have the same "
                "shape."
            )

        batch_size, item_num = student_logits.shape
        if teacher_state.size(0) != batch_size:
            raise ValueError("teacher_state has the wrong batch size.")
        if teacher_top_items.size(0) != batch_size:
            raise ValueError("teacher Top-K has the wrong batch size.")
        if teacher_top_items.size(1) != self.teacher_topk:
            raise ValueError(
                "Expected teacher Top-{}, received Top-{}.".format(
                    self.teacher_topk,
                    teacher_top_items.size(1),
                )
            )
        if item_num != self.teacher_item_embedding.size(0):
            raise ValueError(
                "Student and teacher item-vocabulary sizes do not match."
            )
        if teacher_state.size(1) != self.teacher_item_embedding.size(1):
            raise ValueError(
                "Teacher state and teacher item-embedding dimensions differ."
            )
        if item_num <= self.student_pool_size:
            raise ValueError(
                "The item vocabulary is too small for student_pool_size."
            )
        if torch.any(teacher_top_items <= 0):
            raise ValueError("teacher_top_items contains padding or invalid IDs.")
        if torch.any(teacher_top_items >= item_num):
            raise ValueError("teacher_top_items contains out-of-range IDs.")
        if not torch.isfinite(student_logits).all():
            raise ValueError("student_logits contains NaN or Inf.")
        if not torch.isfinite(teacher_state).all():
            raise ValueError("teacher_state contains NaN or Inf.")
        if not torch.isfinite(teacher_top_scores).all():
            raise ValueError("teacher_top_scores contains NaN or Inf.")

        if history_items is not None:
            if history_items.dim() != 2 or history_items.size(0) != batch_size:
                raise ValueError("history_items must have shape [B, L].")
        if target_items is not None:
            if target_items.dim() != 1 or target_items.size(0) != batch_size:
                raise ValueError("target_items must have shape [B].")

    def _valid_teacher_mask(
        self,
        teacher_top_items: torch.Tensor,
        history_items: Optional[torch.Tensor],
        target_items: Optional[torch.Tensor],
    ) -> torch.Tensor:
        valid = teacher_top_items > 0
        if self.exclude_history and history_items is not None:
            valid &= ~self._rowwise_membership(
                teacher_top_items,
                history_items,
            )
        if self.exclude_target and target_items is not None:
            valid &= teacher_top_items != target_items.unsqueeze(1)
        return valid

    def _student_candidate_pool(
        self,
        student_logits: torch.Tensor,
        history_items: Optional[torch.Tensor],
        target_items: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return history-filtered student Top-mxK without cloning all logits."""
        item_num = student_logits.size(1)
        history_width = 0 if history_items is None else history_items.size(1)
        extra = history_width + 2
        preliminary_k = min(
            item_num,
            self.student_pool_size + extra,
        )
        preliminary_scores, preliminary_items = torch.topk(
            student_logits.detach(),
            k=preliminary_k,
            dim=-1,
            largest=True,
            sorted=True,
        )

        valid = preliminary_items != 0
        if self.exclude_history and history_items is not None:
            valid &= ~self._rowwise_membership(
                preliminary_items,
                history_items,
            )
        if self.exclude_target and target_items is not None:
            valid &= preliminary_items != target_items.unsqueeze(1)

        valid_count = valid.sum(dim=1)
        if torch.any(valid_count < self.student_pool_size):
            raise RuntimeError(
                "Could not construct enough valid student candidates."
            )
        filtered_scores = preliminary_scores.masked_fill(
            ~valid,
            -float("inf"),
        )
        pool_scores, pool_indices = torch.topk(
            filtered_scores,
            k=self.student_pool_size,
            dim=-1,
            largest=True,
            sorted=True,
        )
        if not torch.isfinite(pool_scores).all():
            raise RuntimeError("Student candidate pool contains invalid scores.")
        pool_items = preliminary_items.gather(1, pool_indices)
        return pool_items, pool_scores

    def _sample_interesting_items(
        self,
        student_pool_items: torch.Tensor,
        teacher_top_items: torch.Tensor,
        teacher_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = student_pool_items.size(0)
        device = student_pool_items.device

        if self.sample_rank:
            ranks = torch.arange(
                1,
                self.student_pool_size + 1,
                device=device,
                dtype=torch.float32,
            )
            sampling_logits = -ranks / self.sampling_temperature
            sampling_logits = sampling_logits.unsqueeze(0).expand(
                batch_size, -1
            )
            suffix_teacher_count = torch.zeros_like(sampling_logits)
        else:
            matches = (
                student_pool_items.unsqueeze(2)
                == teacher_top_items.unsqueeze(1)
            )
            matches &= teacher_valid.unsqueeze(1)
            teacher_marker = matches.any(dim=2).to(torch.float32)
            suffix_teacher_count = torch.flip(
                torch.cumsum(torch.flip(teacher_marker, dims=[1]), dim=1),
                dims=[1],
            ).clamp_max(self.max_teacher_count)
            sampling_logits = (
                suffix_teacher_count + 1.0
            ) / self.sampling_temperature

        sampling_weights = torch.softmax(sampling_logits, dim=-1)
        sampled_indices = torch.multinomial(
            sampling_weights,
            num_samples=self.interesting_count,
            replacement=False,
        )
        interesting_items = student_pool_items.gather(1, sampled_indices)
        return interesting_items, sampled_indices, suffix_teacher_count

    def _teacher_scores(
        self,
        teacher_state: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        item_embeddings = self.teacher_item_embedding[item_ids]
        return torch.einsum(
            "bd,bnd->bn",
            teacher_state.to(dtype=item_embeddings.dtype),
            item_embeddings,
        )

    @staticmethod
    def _normalized_entropy(probabilities: torch.Tensor) -> torch.Tensor:
        width = probabilities.size(1)
        if width <= 1:
            return probabilities.new_zeros(())
        entropy = -(
            probabilities.clamp_min(1e-12)
            * probabilities.clamp_min(1e-12).log()
        ).sum(dim=1)
        normalizer = probabilities.new_tensor(float(width)).log()
        return (entropy / normalizer).mean()

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_state: torch.Tensor,
        teacher_top_items: torch.Tensor,
        teacher_top_scores: torch.Tensor,
        history_items: Optional[torch.Tensor] = None,
        target_items: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_inputs(
            student_logits=student_logits,
            teacher_state=teacher_state,
            teacher_top_items=teacher_top_items,
            teacher_top_scores=teacher_top_scores,
            history_items=history_items,
            target_items=target_items,
        )

        teacher_state = teacher_state.detach().to(torch.float32)
        teacher_top_scores = teacher_top_scores.detach().to(torch.float32)
        teacher_valid = self._valid_teacher_mask(
            teacher_top_items=teacher_top_items,
            history_items=history_items,
            target_items=target_items,
        )

        student_pool_items, _ = self._student_candidate_pool(
            student_logits=student_logits,
            history_items=history_items,
            target_items=target_items,
        )
        student_anchor_items = student_pool_items[:, : self.student_topk]
        (
            interesting_items,
            sampled_indices,
            suffix_teacher_count,
        ) = self._sample_interesting_items(
            student_pool_items=student_pool_items,
            teacher_top_items=teacher_top_items,
            teacher_valid=teacher_valid,
        )

        tau = self.temperature
        student_anchor_logits = student_logits.gather(
            1, student_anchor_items
        ) / tau
        teacher_anchor_logits = self._teacher_scores(
            teacher_state, student_anchor_items
        ) / tau
        teacher_anchor_prob = torch.softmax(
            teacher_anchor_logits,
            dim=-1,
        ).detach()
        anchor_loss = -(
            teacher_anchor_prob
            * F.log_softmax(student_anchor_logits, dim=-1)
        ).sum(dim=-1)

        teacher_in_interesting = (
            teacher_top_items.unsqueeze(2)
            == interesting_items.unsqueeze(1)
        ).any(dim=2)
        teacher_in_anchor = (
            teacher_top_items.unsqueeze(2)
            == student_anchor_items.unsqueeze(1)
        ).any(dim=2)
        remaining_teacher = (
            teacher_valid
            & ~teacher_in_interesting
            & ~teacher_in_anchor
        )

        student_interesting_logits = student_logits.gather(
            1, interesting_items
        ) / tau
        student_teacher_logits = student_logits.gather(
            1, teacher_top_items
        ) / tau
        teacher_interesting_logits = self._teacher_scores(
            teacher_state, interesting_items
        ) / tau
        teacher_recomputed_top_logits = self._teacher_scores(
            teacher_state, teacher_top_items
        ) / tau

        repair_valid = torch.cat(
            [
                torch.ones_like(
                    interesting_items,
                    dtype=torch.bool,
                ),
                remaining_teacher,
            ],
            dim=1,
        )
        teacher_repair_logits = torch.cat(
            [teacher_interesting_logits, teacher_recomputed_top_logits],
            dim=1,
        ).masked_fill(~repair_valid, -float("inf"))
        student_repair_logits = torch.cat(
            [student_interesting_logits, student_teacher_logits],
            dim=1,
        ).masked_fill(~repair_valid, -float("inf"))
        teacher_repair_prob = torch.softmax(
            teacher_repair_logits,
            dim=-1,
        ).detach()
        student_repair_log_prob = F.log_softmax(
            student_repair_logits,
            dim=-1,
        )
        # Avoid 0 * (-inf) on the masked teacher slots. The official code
        # gives these slots zero probability and removes them from Z_S.
        student_repair_log_prob = torch.where(
            repair_valid,
            student_repair_log_prob,
            torch.zeros_like(student_repair_log_prob),
        )
        repair_loss = -(
            teacher_repair_prob
            * student_repair_log_prob
        ).sum(dim=-1)

        teacher_valid_count = teacher_valid.sum(dim=1).clamp_min(1)
        overlap = (
            (teacher_in_interesting & teacher_valid).sum(dim=1).float()
            / teacher_valid_count.float()
        )
        repair_weight = torch.exp(-self.beta * overlap)
        sample_loss = (
            (1.0 - repair_weight) * anchor_loss
            + repair_weight * repair_loss
        )
        loss = sample_loss.mean()

        with torch.no_grad():
            top_score_reconstruction_error = (
                teacher_recomputed_top_logits * tau - teacher_top_scores
            ).abs()
            valid_float = teacher_valid.float()
            valid_denominator = valid_float.sum().clamp_min(1.0)
            top_score_mae = (
                top_score_reconstruction_error * valid_float
            ).sum() / valid_denominator

            teacher_in_pool = (
                teacher_top_items.unsqueeze(2)
                == student_pool_items.unsqueeze(1)
            ).any(dim=2)
            teacher_in_pool_ratio = (
                (teacher_in_pool & teacher_valid).sum(dim=1).float()
                / teacher_valid_count.float()
            )
            teacher_in_anchor_ratio = (
                (teacher_in_anchor & teacher_valid).sum(dim=1).float()
                / teacher_valid_count.float()
            )
            union_size = (
                self.interesting_count + remaining_teacher.sum(dim=1)
            ).float()

            self.last_diagnostics = {
                "rce_kd_loss": float(loss.detach().item()),
                "anchor_loss": float(anchor_loss.mean().item()),
                "repair_loss": float(repair_loss.mean().item()),
                "teacher_topk": float(self.teacher_topk),
                "student_topk": float(self.student_topk),
                "student_pool_size": float(self.student_pool_size),
                "interesting_count": float(self.interesting_count),
                "effective_teacher_topk_mean": float(
                    teacher_valid_count.float().mean().item()
                ),
                "teacher_student_pool_overlap": float(
                    teacher_in_pool_ratio.mean().item()
                ),
                "teacher_student_anchor_overlap": float(
                    teacher_in_anchor_ratio.mean().item()
                ),
                "teacher_interesting_overlap": float(overlap.mean().item()),
                "repair_weight_mean": float(repair_weight.mean().item()),
                "repair_weight_min": float(repair_weight.min().item()),
                "repair_weight_max": float(repair_weight.max().item()),
                "candidate_union_size_mean": float(union_size.mean().item()),
                "sampled_student_rank_mean": float(
                    (sampled_indices.float() + 1.0).mean().item()
                ),
                "suffix_teacher_count_mean": float(
                    suffix_teacher_count.mean().item()
                ),
                "teacher_anchor_entropy": float(
                    self._normalized_entropy(teacher_anchor_prob).item()
                ),
                "teacher_repair_entropy": float(
                    self._normalized_entropy(teacher_repair_prob).item()
                ),
                "teacher_top_score_reconstruction_mae": float(
                    top_score_mae.item()
                ),
            }

        return loss
