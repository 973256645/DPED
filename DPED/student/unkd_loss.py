"""Popularity-stratified UnKD loss for sequential recommendation.

The original UnKD method ranks the full item catalogue inside popularity
groups. This implementation supports a stored teacher Top-K list without
inventing unknown teacher scores. It samples two ranked Top-K items from the
same group whenever possible. If a group contributes exactly one usable Top-K
item, that item is paired with a same-group item outside the stored Top-K,
which is guaranteed to have no higher teacher score than a Top-K item.
Groups absent from the stored list are skipped and reported in diagnostics.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn


def build_equal_mass_popularity_groups(
    item_popularity: torch.Tensor,
    num_groups: int,
) -> Tuple[torch.Tensor, List[List[int]], torch.Tensor]:
    """Partition non-padding items into contiguous equal-popularity-mass groups.

    Items are first sorted by descending training frequency. Each group receives
    approximately the same total interaction frequency while every item is
    assigned exactly once. Zero-frequency items are retained in tail groups.
    """
    if not torch.is_tensor(item_popularity) or item_popularity.dim() != 1:
        raise ValueError("item_popularity must have shape [item_num].")
    if item_popularity.numel() <= 1:
        raise ValueError("The item vocabulary contains no non-padding items.")
    if torch.any(item_popularity < 0):
        raise ValueError("item_popularity cannot contain negative values.")

    item_count = int(item_popularity.numel())
    non_padding_count = item_count - 1
    num_groups = int(num_groups)
    if num_groups <= 0 or num_groups > non_padding_count:
        raise ValueError(
            "num_groups must be in [1, number of non-padding items]."
        )

    popularity = item_popularity.detach().to(
        device="cpu", dtype=torch.float64
    )
    sorted_items = sorted(
        range(1, item_count),
        key=lambda item_id: (-float(popularity[item_id]), item_id),
    )

    groups: List[List[int]] = []
    group_masses: List[float] = []
    cursor = 0
    remaining_mass = float(popularity[1:].sum().item())

    for group_index in range(num_groups):
        remaining_groups = num_groups - group_index
        remaining_items = len(sorted_items) - cursor
        if group_index == num_groups - 1:
            selected = sorted_items[cursor:]
            mass = sum(float(popularity[item_id]) for item_id in selected)
            groups.append(selected)
            group_masses.append(mass)
            cursor = len(sorted_items)
            break

        max_take = remaining_items - (remaining_groups - 1)
        if remaining_mass > 0:
            target_mass = remaining_mass / float(remaining_groups)
            selected = []
            mass = 0.0
            while len(selected) < max_take:
                item_id = sorted_items[cursor]
                next_mass = float(popularity[item_id])
                if selected and mass >= target_mass:
                    break
                if selected and abs(mass - target_mass) <= abs(
                    mass + next_mass - target_mass
                ):
                    break
                selected.append(item_id)
                cursor += 1
                mass += next_mass
        else:
            take = max(1, int(math.ceil(remaining_items / remaining_groups)))
            take = min(take, max_take)
            selected = sorted_items[cursor : cursor + take]
            cursor += take
            mass = 0.0

        if not selected:
            item_id = sorted_items[cursor]
            selected = [item_id]
            cursor += 1
            mass = float(popularity[item_id])

        groups.append(selected)
        group_masses.append(mass)
        remaining_mass -= mass

    if cursor != len(sorted_items) or len(groups) != num_groups:
        raise RuntimeError("Popularity partition did not assign every item.")

    group_ids = torch.full((item_count,), -1, dtype=torch.long)
    for group_index, group_items in enumerate(groups):
        if not group_items:
            raise RuntimeError("Popularity partition produced an empty group.")
        group_ids[torch.tensor(group_items, dtype=torch.long)] = group_index
    if torch.any(group_ids[1:] < 0):
        raise RuntimeError("Some non-padding items have no popularity group.")

    return (
        group_ids,
        groups,
        torch.tensor(group_masses, dtype=torch.float32),
    )


class UnbiasedKnowledgeDistillationLoss(nn.Module):
    """Compute popularity-stratified, group-wise pairwise distillation."""

    def __init__(
        self,
        item_popularity: torch.Tensor,
        num_groups: int = 4,
        sample_num: int = 30,
        rank_temperature: float = 20.0,
        group_weight_power: float = 1.0,
        exclude_history: bool = True,
        exclude_target: bool = True,
        max_resample_attempts: int = 100,
    ):
        super(UnbiasedKnowledgeDistillationLoss, self).__init__()

        self.num_groups = int(num_groups)
        self.sample_num = int(sample_num)
        self.rank_temperature = float(rank_temperature)
        self.group_weight_power = float(group_weight_power)
        self.exclude_history = bool(exclude_history)
        self.exclude_target = bool(exclude_target)
        self.max_resample_attempts = int(max_resample_attempts)

        if self.sample_num <= 0:
            raise ValueError("sample_num must be positive.")
        if self.rank_temperature <= 0:
            raise ValueError("rank_temperature must be positive.")
        if self.group_weight_power < 0:
            raise ValueError("group_weight_power cannot be negative.")
        if self.max_resample_attempts <= 0:
            raise ValueError("max_resample_attempts must be positive.")

        popularity = item_popularity.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        group_ids, groups, group_masses = (
            build_equal_mass_popularity_groups(
                item_popularity=popularity,
                num_groups=self.num_groups,
            )
        )

        group_sizes = torch.tensor(
            [len(group_items) for group_items in groups],
            dtype=torch.long,
        )
        max_group_size = int(group_sizes.max().item())
        padded_group_items = torch.zeros(
            self.num_groups,
            max_group_size,
            dtype=torch.long,
        )
        group_mean_popularity = torch.zeros(
            self.num_groups,
            dtype=torch.float32,
        )
        for group_index, group_items in enumerate(groups):
            items = torch.tensor(group_items, dtype=torch.long)
            padded_group_items[group_index, : items.numel()] = items
            group_mean_popularity[group_index] = popularity[items].mean()

        # The released UnKD implementation assigns more samples to groups with
        # lower mean popularity through this inverse-popularity construction.
        max_popularity = group_mean_popularity.max()
        min_popularity = group_mean_popularity.min()
        inverse_popularity_weights = (
            max_popularity + min_popularity - group_mean_popularity
        ).clamp_min(torch.finfo(torch.float32).eps)
        base_sampling_probabilities = (
            inverse_popularity_weights / inverse_popularity_weights.sum()
        )
        # Match the released implementation: round to two decimals and give
        # every group a minimum pre-normalization mass of 0.1.
        base_sampling_probabilities = (
            torch.round(base_sampling_probabilities * 100.0) / 100.0
        ).clamp_min(0.1)
        group_sampling_weights = base_sampling_probabilities.pow(
            self.group_weight_power
        )
        group_sampling_probabilities = (
            group_sampling_weights / group_sampling_weights.sum()
        )

        raw_pair_counts = group_sampling_probabilities * self.sample_num
        group_pair_counts = torch.floor(raw_pair_counts).to(torch.long)
        remainder = self.sample_num - int(group_pair_counts.sum().item())
        if remainder > 0:
            fractional = raw_pair_counts - group_pair_counts.float()
            extra_groups = torch.topk(
                fractional,
                k=remainder,
                largest=True,
            ).indices
            group_pair_counts[extra_groups] += 1

        self.register_buffer("item_popularity", popularity)
        self.register_buffer("item_group_ids", group_ids)
        self.register_buffer("group_masses", group_masses)
        self.register_buffer("group_sizes", group_sizes)
        self.register_buffer("group_items", padded_group_items)
        self.register_buffer(
            "group_mean_popularity", group_mean_popularity
        )
        self.register_buffer(
            "group_sampling_probabilities",
            group_sampling_probabilities,
        )
        self.register_buffer("group_pair_counts", group_pair_counts)

        self.last_diagnostics: Dict[str, float] = {}

    @staticmethod
    def _validate_matrix(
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
        teacher_top_scores: torch.Tensor,
        excluded_items: Optional[torch.Tensor],
        target_items: Optional[torch.Tensor],
    ) -> None:
        if student_states.dim() != 2:
            raise ValueError("student_states must have shape [B, D].")
        if item_embedding_weight.dim() != 2:
            raise ValueError("item_embedding_weight must have shape [I, D].")
        if teacher_top_items.dim() != 2:
            raise ValueError("teacher_top_items must have shape [B, K].")
        if teacher_top_scores.shape != teacher_top_items.shape:
            raise ValueError("Teacher item and score tensors must match.")
        if student_states.size(0) != teacher_top_items.size(0):
            raise ValueError("Student and teacher batch sizes differ.")
        if student_states.size(1) != item_embedding_weight.size(1):
            raise ValueError("Student and item embedding dimensions differ.")
        if student_states.device != item_embedding_weight.device:
            raise ValueError("Student states and item embeddings differ in device.")
        if teacher_top_items.device != student_states.device:
            raise ValueError("Teacher items use the wrong device.")
        if teacher_top_scores.device != student_states.device:
            raise ValueError("Teacher scores use the wrong device.")
        if teacher_top_items.dtype != torch.long:
            raise TypeError("teacher_top_items must use torch.long IDs.")
        if not teacher_top_scores.is_floating_point():
            raise TypeError("teacher_top_scores must be floating point.")
        if not torch.isfinite(teacher_top_scores).all():
            raise ValueError("teacher_top_scores contains NaN or Inf.")

        item_count = item_embedding_weight.size(0)
        if item_count != self.item_group_ids.numel():
            raise ValueError("Popularity data and item vocabulary sizes differ.")
        if torch.any(teacher_top_items <= 0) or torch.any(
            teacher_top_items >= item_count
        ):
            raise ValueError("teacher_top_items contains invalid IDs.")
        sorted_items = teacher_top_items.sort(dim=1).values
        if torch.any(sorted_items[:, 1:] == sorted_items[:, :-1]):
            raise ValueError("teacher_top_items contains row-wise duplicates.")

        batch_size = student_states.size(0)
        self._validate_matrix(excluded_items, "excluded_items", batch_size)
        if excluded_items is not None:
            if excluded_items.device != student_states.device:
                raise ValueError("excluded_items uses the wrong device.")
            if excluded_items.dtype != torch.long:
                raise TypeError("excluded_items must use torch.long IDs.")
        if target_items is not None:
            if not torch.is_tensor(target_items):
                raise TypeError("target_items must be a tensor.")
            if target_items.device != student_states.device:
                raise ValueError("target_items uses the wrong device.")
            if target_items.dtype != torch.long:
                raise TypeError("target_items must use torch.long IDs.")
            if target_items.reshape(-1).numel() != batch_size:
                raise ValueError("target_items must contain one ID per row.")

    @staticmethod
    def _contains_per_row(
        item_matrix: Optional[torch.Tensor],
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        if item_matrix is None or item_matrix.size(1) == 0:
            return torch.zeros_like(candidates, dtype=torch.bool)
        return (
            candidates.unsqueeze(-1) == item_matrix.unsqueeze(1)
        ).any(dim=-1)

    @torch.no_grad()
    def _usable_teacher_mask(
        self,
        teacher_top_items: torch.Tensor,
        excluded_items: Optional[torch.Tensor],
        target_items: Optional[torch.Tensor],
    ) -> torch.Tensor:
        usable = torch.ones_like(teacher_top_items, dtype=torch.bool)
        if self.exclude_history and excluded_items is not None:
            usable &= ~self._contains_per_row(
                excluded_items,
                teacher_top_items,
            )
        if self.exclude_target and target_items is not None:
            usable &= teacher_top_items != target_items.reshape(-1, 1)
        return usable

    @torch.no_grad()
    def _sample_outside_topk(
        self,
        group_index: int,
        row_indices: torch.Tensor,
        pair_count: int,
        teacher_top_items: torch.Tensor,
        excluded_items: Optional[torch.Tensor],
        target_items: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        group_size = int(self.group_sizes[group_index].item())
        members = self.group_items[group_index, :group_size]
        row_count = int(row_indices.numel())
        shape = (row_count, pair_count)
        member_indices = torch.randint(
            low=0,
            high=group_size,
            size=shape,
            device=teacher_top_items.device,
        )
        candidates = members[member_indices]

        selected_teacher = teacher_top_items[row_indices]
        selected_history = (
            excluded_items[row_indices]
            if excluded_items is not None
            else None
        )
        selected_targets = (
            target_items.reshape(-1)[row_indices]
            if target_items is not None
            else None
        )

        invalid = torch.ones_like(candidates, dtype=torch.bool)
        for _ in range(self.max_resample_attempts):
            invalid = self._contains_per_row(
                selected_teacher,
                candidates,
            )
            if self.exclude_history and selected_history is not None:
                invalid |= self._contains_per_row(
                    selected_history,
                    candidates,
                )
            if self.exclude_target and selected_targets is not None:
                invalid |= candidates == selected_targets.unsqueeze(1)
            if not torch.any(invalid):
                break
            replacement_count = int(invalid.sum().item())
            replacements = members[
                torch.randint(
                    low=0,
                    high=group_size,
                    size=(replacement_count,),
                    device=teacher_top_items.device,
                )
            ]
            candidates[invalid] = replacements

        invalid = self._contains_per_row(
            selected_teacher,
            candidates,
        )
        if self.exclude_history and selected_history is not None:
            invalid |= self._contains_per_row(
                selected_history,
                candidates,
            )
        if self.exclude_target and selected_targets is not None:
            invalid |= candidates == selected_targets.unsqueeze(1)
        return candidates, ~invalid

    @torch.no_grad()
    def _sample_pairs(
        self,
        teacher_top_items: torch.Tensor,
        excluded_items: Optional[torch.Tensor],
        target_items: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        batch_size, teacher_topk = teacher_top_items.shape
        device = teacher_top_items.device
        usable = self._usable_teacher_mask(
            teacher_top_items=teacher_top_items,
            excluded_items=excluded_items,
            target_items=target_items,
        )
        top_group_ids = self.item_group_ids[teacher_top_items]

        positive_parts = []
        negative_parts = []
        valid_parts = []
        group_parts = []
        positive_rank_parts = []
        fallback_parts = []

        for group_index in range(self.num_groups):
            pair_count = int(self.group_pair_counts[group_index].item())
            if pair_count == 0:
                continue

            group_mask = usable & (top_group_ids == group_index)
            available_count = group_mask.sum(dim=1)
            local_ranks = group_mask.long().cumsum(dim=1)

            positive_items = torch.zeros(
                batch_size, pair_count, dtype=torch.long, device=device
            )
            negative_items = torch.zeros_like(positive_items)
            positive_ranks = torch.zeros_like(positive_items)
            valid_pairs = torch.zeros_like(positive_items, dtype=torch.bool)
            fallback_pairs = torch.zeros_like(positive_items, dtype=torch.bool)

            within_rows = torch.nonzero(
                available_count >= 2,
                as_tuple=False,
            ).reshape(-1)
            if within_rows.numel() > 0:
                weights = torch.exp(
                    -local_ranks[within_rows].float()
                    / self.rank_temperature
                )
                weights *= group_mask[within_rows].float()
                sampled_pairs = []
                for _ in range(pair_count):
                    sampled_pairs.append(
                        torch.multinomial(
                            weights,
                            num_samples=2,
                            replacement=False,
                        )
                    )
                sampled = torch.stack(sampled_pairs, dim=1)
                first_indices = sampled[:, :, 0]
                second_indices = sampled[:, :, 1]
                positive_indices = torch.minimum(
                    first_indices, second_indices
                )
                negative_indices = torch.maximum(
                    first_indices, second_indices
                )
                row_items = teacher_top_items[within_rows]
                positive_items[within_rows] = row_items.gather(
                    1, positive_indices
                )
                negative_items[within_rows] = row_items.gather(
                    1, negative_indices
                )
                positive_ranks[within_rows] = positive_indices + 1
                valid_pairs[within_rows] = True

            single_rows = torch.nonzero(
                available_count == 1,
                as_tuple=False,
            ).reshape(-1)
            if single_rows.numel() > 0:
                only_indices = group_mask[single_rows].float().argmax(dim=1)
                only_items = teacher_top_items[single_rows].gather(
                    1, only_indices.unsqueeze(1)
                )
                outside_items, outside_valid = self._sample_outside_topk(
                    group_index=group_index,
                    row_indices=single_rows,
                    pair_count=pair_count,
                    teacher_top_items=teacher_top_items,
                    excluded_items=excluded_items,
                    target_items=target_items,
                )
                positive_items[single_rows] = only_items.expand(
                    -1, pair_count
                )
                negative_items[single_rows] = outside_items
                positive_ranks[single_rows] = only_indices.unsqueeze(1) + 1
                valid_pairs[single_rows] = outside_valid
                fallback_pairs[single_rows] = outside_valid

            positive_parts.append(positive_items)
            negative_parts.append(negative_items)
            valid_parts.append(valid_pairs)
            group_parts.append(
                torch.full_like(positive_items, group_index)
            )
            positive_rank_parts.append(positive_ranks)
            fallback_parts.append(fallback_pairs)

        if not positive_parts:
            raise RuntimeError("UnKD did not allocate any item pairs.")

        group_presence = torch.stack(
            [
                (usable & (top_group_ids == group_index)).any(dim=1)
                for group_index in range(self.num_groups)
            ],
            dim=1,
        )
        return (
            torch.cat(positive_parts, dim=1),
            torch.cat(negative_parts, dim=1),
            torch.cat(valid_parts, dim=1),
            torch.cat(group_parts, dim=1),
            torch.cat(positive_rank_parts, dim=1),
            torch.cat(fallback_parts, dim=1),
            group_presence,
        )

    def forward(
        self,
        student_states: torch.Tensor,
        item_embedding_weight: torch.Tensor,
        teacher_top_items: torch.Tensor,
        teacher_top_scores: torch.Tensor,
        excluded_items: Optional[torch.Tensor] = None,
        target_items: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate_inputs(
            student_states=student_states,
            item_embedding_weight=item_embedding_weight,
            teacher_top_items=teacher_top_items,
            teacher_top_scores=teacher_top_scores,
            excluded_items=excluded_items,
            target_items=target_items,
        )

        # Do not rely on exporter ordering: explicitly recover descending scores.
        sorted_scores, sort_indices = teacher_top_scores.sort(
            dim=1, descending=True
        )
        del sorted_scores
        ranked_teacher_items = teacher_top_items.gather(1, sort_indices)

        (
            positive_items,
            negative_items,
            valid_pairs,
            pair_groups,
            positive_ranks,
            fallback_pairs,
            group_presence,
        ) = self._sample_pairs(
            teacher_top_items=ranked_teacher_items,
            excluded_items=excluded_items,
            target_items=target_items,
        )

        positive_embeddings = item_embedding_weight[positive_items]
        negative_embeddings = item_embedding_weight[negative_items]
        positive_scores = torch.sum(
            student_states.unsqueeze(1) * positive_embeddings,
            dim=-1,
        )
        negative_scores = torch.sum(
            student_states.unsqueeze(1) * negative_embeddings,
            dim=-1,
        )
        pair_losses = F.softplus(-(positive_scores - negative_scores))
        valid_float = valid_pairs.to(dtype=pair_losses.dtype)
        valid_per_sample = valid_float.sum(dim=1)
        valid_samples = valid_per_sample > 0
        if not torch.any(valid_samples):
            loss = student_states.sum() * 0.0
        else:
            per_sample_loss = (
                (pair_losses * valid_float).sum(dim=1)
                / valid_per_sample.clamp_min(1.0)
            )
            loss = per_sample_loss[valid_samples].mean()

        with torch.no_grad():
            valid_count = valid_float.sum()
            safe_count = valid_count.clamp_min(1.0)
            margins = positive_scores - negative_scores
            accuracy = (
                ((margins > 0).float() * valid_float).sum() / safe_count
            )
            margin_mean = (margins * valid_float).sum() / safe_count
            rank_mean = (
                positive_ranks.float() * valid_float
            ).sum() / safe_count
            fallback_ratio = (
                fallback_pairs.float() * valid_float
            ).sum() / safe_count
            positive_popularity = self.item_popularity[positive_items]
            negative_popularity = self.item_popularity[negative_items]

            diagnostics = {
                "unkd_loss": float(loss.detach().item()),
                "requested_pairs_per_sample": float(self.sample_num),
                "mean_valid_pairs_per_sample": float(
                    valid_per_sample.mean().item()
                ),
                "valid_pair_ratio": float(
                    (valid_count / valid_float.numel()).item()
                ),
                "valid_sample_ratio": float(
                    valid_samples.float().mean().item()
                ),
                "mean_topk_group_coverage": float(
                    group_presence.float().sum(dim=1).mean().item()
                ),
                "all_group_coverage_ratio": float(
                    group_presence.all(dim=1).float().mean().item()
                ),
                "outside_topk_fallback_ratio": float(
                    fallback_ratio.item()
                ),
                "student_pair_accuracy": float(accuracy.item()),
                "student_pair_margin_mean": float(margin_mean.item()),
                "sampled_positive_teacher_rank_mean": float(
                    rank_mean.item()
                ),
                "positive_item_popularity_mean": float(
                    (positive_popularity * valid_float).sum().item()
                    / float(safe_count.item())
                ),
                "negative_item_popularity_mean": float(
                    (negative_popularity * valid_float).sum().item()
                    / float(safe_count.item())
                ),
            }

            for group_index in range(self.num_groups):
                group_valid = valid_pairs & (pair_groups == group_index)
                group_count = group_valid.float().sum()
                group_safe_count = group_count.clamp_min(1.0)
                group_loss = (
                    pair_losses * group_valid.float()
                ).sum() / group_safe_count
                diagnostics[
                    "group_{}_item_count".format(group_index + 1)
                ] = float(self.group_sizes[group_index].item())
                diagnostics[
                    "group_{}_popularity_mass".format(group_index + 1)
                ] = float(self.group_masses[group_index].item())
                diagnostics[
                    "group_{}_sampling_probability".format(group_index + 1)
                ] = float(
                    self.group_sampling_probabilities[group_index].item()
                )
                diagnostics[
                    "group_{}_requested_pairs".format(group_index + 1)
                ] = float(self.group_pair_counts[group_index].item())
                diagnostics[
                    "group_{}_valid_pair_ratio".format(group_index + 1)
                ] = float(
                    (group_count / valid_pairs.size(0)).item()
                    / max(1.0, float(self.group_pair_counts[group_index].item()))
                )
                diagnostics[
                    "group_{}_loss".format(group_index + 1)
                ] = float(group_loss.item()) if group_count.item() > 0 else 0.0

            self.last_diagnostics = diagnostics

        return loss
