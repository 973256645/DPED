"""Relaxed Ranking Distillation (RRD) for sequential recommendation.

The implementation follows Eq. (9)-(10) of DE-RRD (CIKM 2020). For every
training sequence, it samples teacher-ranked interesting items and uniformly
sampled uninteresting items, then maximizes the relaxed Plackett-Luce
likelihood. The ordering of uninteresting items is deliberately ignored.
"""

from typing import Dict, Optional, Tuple

import torch
from torch import nn


def relaxed_ranking_loss(
    interesting_scores: torch.Tensor,
    uninteresting_scores: torch.Tensor,
) -> torch.Tensor:
    """Return the batch-mean negative log relaxed permutation probability.

    Args:
        interesting_scores: ``[B, K]`` student scores, ordered by the
            corresponding teacher ranks (best teacher rank first).
        uninteresting_scores: ``[B, L]`` student scores. Their internal order
            has no effect on the loss.
    """
    if interesting_scores.dim() != 2 or uninteresting_scores.dim() != 2:
        raise ValueError("RRD score tensors must both have shape [B, N].")
    if interesting_scores.size(0) != uninteresting_scores.size(0):
        raise ValueError("Interesting and uninteresting batch sizes differ.")
    if interesting_scores.size(1) == 0 or uninteresting_scores.size(1) == 0:
        raise ValueError("RRD requires at least one item in each item group.")
    if not torch.isfinite(interesting_scores).all():
        raise ValueError("interesting_scores contains NaN or Inf.")
    if not torch.isfinite(uninteresting_scores).all():
        raise ValueError("uninteresting_scores contains NaN or Inf.")

    # For interesting position k, the denominator contains the interesting
    # suffix k:K and every uninteresting item. logcumsumexp keeps this stable.
    interesting_suffix_lse = torch.logcumsumexp(
        interesting_scores.flip(dims=(1,)), dim=1
    ).flip(dims=(1,))
    uninteresting_lse = torch.logsumexp(
        uninteresting_scores, dim=1, keepdim=True
    )
    denominator_lse = torch.logaddexp(
        interesting_suffix_lse, uninteresting_lse
    )

    per_sample_loss = (
        denominator_lse - interesting_scores
    ).sum(dim=1)
    return per_sample_loss.mean()


class RelaxedRankingDistillationLoss(nn.Module):
    """Sample RRD item groups and compute the relaxed listwise loss.

    Teacher Top-K items are assumed to be stored in descending teacher-score
    order. Interesting items are sampled without replacement with
    ``p(rank) proportional to exp(-rank / sampling_temperature)``. Items
    outside the entire stored teacher Top-K list are uniformly sampled as
    uninteresting items, so they are guaranteed to rank below every sampled
    interesting item in the available teacher ranking.
    """

    def __init__(
        self,
        interesting_count: int,
        uninteresting_count: int,
        sampling_temperature: float,
        exclude_target: bool = True,
        max_resample_attempts: int = 1000,
    ):
        super(RelaxedRankingDistillationLoss, self).__init__()

        self.interesting_count = int(interesting_count)
        self.uninteresting_count = int(uninteresting_count)
        self.sampling_temperature = float(sampling_temperature)
        self.exclude_target = bool(exclude_target)
        self.max_resample_attempts = int(max_resample_attempts)

        if self.interesting_count <= 0:
            raise ValueError("interesting_count must be positive.")
        if self.uninteresting_count <= 0:
            raise ValueError("uninteresting_count must be positive.")
        if self.sampling_temperature <= 0:
            raise ValueError("sampling_temperature must be positive.")
        if self.max_resample_attempts <= 0:
            raise ValueError("max_resample_attempts must be positive.")

        self.last_diagnostics: Dict[str, float] = {}

    @staticmethod
    def _validate_item_matrix(
        value: Optional[torch.Tensor],
        name: str,
        batch_size: int,
    ) -> None:
        if value is None:
            return
        if not torch.is_tensor(value) or value.dim() != 2:
            raise ValueError("{} must have shape [B, N].".format(name))
        if value.size(0) != batch_size:
            raise ValueError("{} has the wrong batch size.".format(name))

    def _validate_inputs(
        self,
        student_states: torch.Tensor,
        item_embedding_weight: torch.Tensor,
        teacher_top_items: torch.Tensor,
        excluded_items: Optional[torch.Tensor],
        target_items: Optional[torch.Tensor],
    ) -> None:
        if student_states.dim() != 2:
            raise ValueError("student_states must have shape [B, D].")
        if item_embedding_weight.dim() != 2:
            raise ValueError("item_embedding_weight must have shape [I, D].")
        if teacher_top_items.dim() != 2:
            raise ValueError("teacher_top_items must have shape [B, K_t].")
        if student_states.size(0) != teacher_top_items.size(0):
            raise ValueError("Student and teacher batch sizes differ.")
        if student_states.size(1) != item_embedding_weight.size(1):
            raise ValueError("Student and item-embedding dimensions differ.")
        if student_states.device != item_embedding_weight.device:
            raise ValueError("Student states and item embeddings use different devices.")
        if teacher_top_items.device != student_states.device:
            raise ValueError("Teacher items and student states use different devices.")
        if teacher_top_items.dtype != torch.long:
            raise TypeError("teacher_top_items must use torch.long IDs.")
        if teacher_top_items.size(1) < self.interesting_count:
            raise ValueError(
                "Stored teacher Top-K is smaller than interesting_count."
            )

        item_count = item_embedding_weight.size(0)
        if item_count <= 1:
            raise ValueError("The item vocabulary contains no non-padding item.")
        if torch.any(teacher_top_items <= 0) or torch.any(
            teacher_top_items >= item_count
        ):
            raise ValueError("teacher_top_items contains invalid item IDs.")

        batch_size = student_states.size(0)
        self._validate_item_matrix(
            excluded_items, "excluded_items", batch_size
        )
        if excluded_items is not None:
            if excluded_items.device != student_states.device:
                raise ValueError("excluded_items is on the wrong device.")
            if excluded_items.dtype != torch.long:
                raise TypeError("excluded_items must use torch.long IDs.")

        if target_items is not None:
            if not torch.is_tensor(target_items):
                raise TypeError("target_items must be a tensor.")
            if target_items.device != student_states.device:
                raise ValueError("target_items is on the wrong device.")
            if target_items.dtype != torch.long:
                raise TypeError("target_items must use torch.long IDs.")
            if target_items.reshape(-1).numel() != batch_size:
                raise ValueError("target_items must contain one ID per sample.")

    @staticmethod
    def _contains_per_row(
        item_matrix: Optional[torch.Tensor],
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        if item_matrix is None or item_matrix.size(1) == 0:
            return torch.zeros_like(candidates, dtype=torch.bool)
        return (item_matrix == candidates.unsqueeze(1)).any(dim=1)

    @torch.no_grad()
    def _sample_interesting(
        self,
        teacher_top_items: torch.Tensor,
        target_items: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, teacher_topk = teacher_top_items.shape
        device = teacher_top_items.device

        ranks = torch.arange(
            1,
            teacher_topk + 1,
            device=device,
            dtype=torch.float32,
        )
        log_weights = -ranks / self.sampling_temperature
        rank_weights = torch.exp(log_weights - log_weights.max())
        rank_weights = rank_weights.clamp_min(
            torch.finfo(rank_weights.dtype).tiny
        )
        weights = rank_weights.unsqueeze(0).expand(
            batch_size, -1
        ).clone()

        if self.exclude_target and target_items is not None:
            targets = target_items.reshape(-1, 1)
            weights.masked_fill_(teacher_top_items == targets, 0.0)

        available = (weights > 0).sum(dim=1)
        if torch.any(available < self.interesting_count):
            bad_rows = torch.nonzero(
                available < self.interesting_count, as_tuple=False
            ).reshape(-1)[:10].tolist()
            raise ValueError(
                "Not enough teacher items after target exclusion for rows: {}"
                .format(bad_rows)
            )

        sampled_rank_indices = torch.multinomial(
            weights,
            self.interesting_count,
            replacement=False,
        )
        # torch.multinomial returns draw order; RRD needs teacher rank order.
        sampled_rank_indices = sampled_rank_indices.sort(dim=1).values
        interesting_items = teacher_top_items.gather(
            1, sampled_rank_indices
        )
        return interesting_items, sampled_rank_indices + 1

    @torch.no_grad()
    def _sample_uninteresting(
        self,
        item_count: int,
        teacher_top_items: torch.Tensor,
        excluded_items: Optional[torch.Tensor],
        target_items: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Uniform rejection sampling from valid non-Top-K item IDs."""
        batch_size = teacher_top_items.size(0)
        device = teacher_top_items.device
        selected = []

        for _ in range(self.uninteresting_count):
            candidate = torch.randint(
                low=1,
                high=item_count,
                size=(batch_size,),
                device=device,
            )

            attempts = 0
            while True:
                invalid = self._contains_per_row(
                    teacher_top_items, candidate
                )
                invalid |= self._contains_per_row(
                    excluded_items, candidate
                )
                if target_items is not None:
                    invalid |= candidate == target_items.reshape(-1)
                if selected:
                    invalid |= self._contains_per_row(
                        torch.stack(selected, dim=1), candidate
                    )

                invalid_count = int(invalid.sum().item())
                if invalid_count == 0:
                    break
                attempts += 1
                if attempts > self.max_resample_attempts:
                    raise RuntimeError(
                        "Unable to sample enough valid RRD uninteresting items. "
                        "The exclusion set may cover the item vocabulary."
                    )
                candidate[invalid] = torch.randint(
                    low=1,
                    high=item_count,
                    size=(invalid_count,),
                    device=device,
                )

            selected.append(candidate)

        return torch.stack(selected, dim=1)

    def forward(
        self,
        student_states: torch.Tensor,
        item_embedding_weight: torch.Tensor,
        teacher_top_items: torch.Tensor,
        excluded_items: Optional[torch.Tensor] = None,
        target_items: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_inputs(
            student_states=student_states,
            item_embedding_weight=item_embedding_weight,
            teacher_top_items=teacher_top_items,
            excluded_items=excluded_items,
            target_items=target_items,
        )

        interesting_items, sampled_ranks = self._sample_interesting(
            teacher_top_items=teacher_top_items,
            target_items=target_items,
        )
        uninteresting_items = self._sample_uninteresting(
            item_count=item_embedding_weight.size(0),
            teacher_top_items=teacher_top_items,
            excluded_items=excluded_items,
            target_items=target_items,
        )

        interesting_embeddings = item_embedding_weight[interesting_items]
        uninteresting_embeddings = item_embedding_weight[uninteresting_items]
        interesting_scores = torch.sum(
            student_states.unsqueeze(1) * interesting_embeddings, dim=-1
        )
        uninteresting_scores = torch.sum(
            student_states.unsqueeze(1) * uninteresting_embeddings, dim=-1
        )

        loss = relaxed_ranking_loss(
            interesting_scores, uninteresting_scores
        )

        with torch.no_grad():
            if self.interesting_count > 1:
                order_accuracy = (
                    interesting_scores[:, :-1]
                    > interesting_scores[:, 1:]
                ).float().mean()
            else:
                order_accuracy = loss.new_tensor(1.0)
            above_ratio = (
                interesting_scores.unsqueeze(2)
                > uninteresting_scores.unsqueeze(1)
            ).float().mean()
            set_margin = (
                interesting_scores.min(dim=1).values
                - uninteresting_scores.max(dim=1).values
            ).mean()
            self.last_diagnostics = {
                "rrd_loss": float(loss.detach().item()),
                "sampled_teacher_rank_mean": float(
                    sampled_ranks.float().mean().item()
                ),
                "sampled_teacher_rank_min": float(
                    sampled_ranks.min().item()
                ),
                "sampled_teacher_rank_max": float(
                    sampled_ranks.max().item()
                ),
                "interesting_score_mean": float(
                    interesting_scores.mean().item()
                ),
                "uninteresting_score_mean": float(
                    uninteresting_scores.mean().item()
                ),
                "interesting_order_accuracy": float(order_accuracy.item()),
                "interesting_above_uninteresting_ratio": float(
                    above_ratio.item()
                ),
                "strict_set_margin_mean": float(set_margin.item()),
            }

        return loss
