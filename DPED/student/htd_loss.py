"""Hierarchical Topology Distillation for sequential recommendation.

Each training sequence is treated as one contextual entity. The module adapts
HTD to transfer the topology of MBHT full-sequence states to P3-State2 states:
adaptive preference-group assignment, group-level topology, within-group
entity topology, and group-specific representation reconstruction.
"""

import math
from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn


class HTDExpert(nn.Module):
    """Two-layer student-to-teacher reconstruction expert."""

    def __init__(self, student_dim, hidden_dim, teacher_dim):
        super(HTDExpert, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(student_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, teacher_dim),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.network:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, student_state):
        return self.network(student_state)


class HierarchicalTopologyDistillationLoss(nn.Module):
    """Compute the complete HTD objective on a batch of sequence states.

    ``group_topology='prototype_entity'`` implements Group(P,e), the primary
    HTD variant. ``prototype_prototype`` is retained for the official Group(P,P)
    ablation. Loss sums are divided by batch size because the RecBole CE base
    loss is batch-mean rather than the batch-sum used in the original code.
    """

    VALID_GROUP_TOPOLOGIES = {
        "prototype_entity",
        "prototype_prototype",
    }

    def __init__(
        self,
        student_dim,
        teacher_dim,
        num_groups,
        gamma,
        group_topology,
        initial_temperature,
        final_temperature,
        anneal_steps,
        positive_entity_only=True,
        cross_group_only=False,
        eps=1e-8,
    ):
        super(HierarchicalTopologyDistillationLoss, self).__init__()

        self.student_dim = int(student_dim)
        self.teacher_dim = int(teacher_dim)
        self.num_groups = int(num_groups)
        self.gamma = float(gamma)
        self.group_topology = str(group_topology)
        self.initial_temperature = float(initial_temperature)
        self.final_temperature = float(final_temperature)
        self.anneal_steps = int(anneal_steps)
        self.positive_entity_only = bool(positive_entity_only)
        self.cross_group_only = bool(cross_group_only)
        self.eps = float(eps)

        if self.student_dim <= 0 or self.teacher_dim <= 0:
            raise ValueError("Student and teacher dimensions must be positive.")
        if self.num_groups <= 0:
            raise ValueError("num_groups must be positive.")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1].")
        if self.group_topology not in self.VALID_GROUP_TOPOLOGIES:
            raise ValueError(
                "group_topology must be one of: {}".format(
                    sorted(self.VALID_GROUP_TOPOLOGIES)
                )
            )
        if self.initial_temperature <= 0 or self.final_temperature <= 0:
            raise ValueError("HTD temperatures must be positive.")
        if self.final_temperature > self.initial_temperature:
            raise ValueError(
                "final_temperature cannot exceed initial_temperature."
            )
        if self.anneal_steps <= 0:
            raise ValueError("anneal_steps must be positive.")
        if self.eps <= 0:
            raise ValueError("eps must be positive.")

        if self.student_dim == self.teacher_dim:
            hidden_dim = max(1, self.student_dim // 2)
        else:
            hidden_dim = max(
                1,
                (self.student_dim + self.teacher_dim) // 2,
            )
        self.expert_hidden_dim = hidden_dim

        self.experts = nn.ModuleList(
            [
                HTDExpert(
                    student_dim=self.student_dim,
                    hidden_dim=self.expert_hidden_dim,
                    teacher_dim=self.teacher_dim,
                )
                for _ in range(self.num_groups)
            ]
        )
        self.group_selector = nn.Linear(
            self.teacher_dim,
            self.num_groups,
        )
        nn.init.xavier_uniform_(self.group_selector.weight)
        nn.init.zeros_(self.group_selector.bias)

        self.register_buffer(
            "training_step",
            torch.zeros((), dtype=torch.long),
        )
        self.last_diagnostics: Dict[str, float] = {}

    def current_temperature(self):
        step = min(int(self.training_step.item()), self.anneal_steps)
        progress = float(step) / float(self.anneal_steps)
        ratio = self.final_temperature / self.initial_temperature
        return self.initial_temperature * (ratio ** progress)

    def _validate_inputs(self, student_states, teacher_states):
        if student_states.dim() != 2 or teacher_states.dim() != 2:
            raise ValueError("HTD states must have shape [B, D].")
        if student_states.size(0) == 0:
            raise ValueError("HTD requires a non-empty batch.")
        if student_states.size(0) != teacher_states.size(0):
            raise ValueError("Student and teacher HTD batch sizes differ.")
        if student_states.size(1) != self.student_dim:
            raise ValueError("Unexpected student representation dimension.")
        if teacher_states.size(1) != self.teacher_dim:
            raise ValueError("Unexpected teacher representation dimension.")
        if student_states.device != teacher_states.device:
            raise ValueError("Student and teacher HTD states use different devices.")
        if not student_states.is_floating_point():
            raise TypeError("student_states must be floating point.")
        if not teacher_states.is_floating_point():
            raise TypeError("teacher_states must be floating point.")
        if not torch.isfinite(student_states).all():
            raise ValueError("student_states contains NaN or Inf.")
        if not torch.isfinite(teacher_states).all():
            raise ValueError("teacher_states contains NaN or Inf.")

    def _cosine_matrix(self, left, right):
        left = F.normalize(left, p=2, dim=1, eps=self.eps)
        right = F.normalize(right, p=2, dim=1, eps=self.eps)
        return torch.matmul(left, right.transpose(0, 1))

    @staticmethod
    def _normalized_entropy(probabilities):
        category_count = probabilities.size(1)
        if category_count == 1:
            return probabilities.new_zeros(())
        entropy = -(
            probabilities.clamp_min(1e-12)
            * probabilities.clamp_min(1e-12).log()
        ).sum(dim=1)
        return entropy.mean() / math.log(category_count)

    @staticmethod
    def _safe_mean(values):
        """Return zero for an intentionally empty masked relation set."""
        if values.numel() == 0:
            return values.new_zeros(())
        return values.mean()

    def _group_assignments(self, teacher_states):
        selector_logits = self.group_selector(teacher_states)
        selector_probabilities = F.softmax(selector_logits, dim=1)
        hard_groups = selector_probabilities.argmax(dim=1).detach()
        temperature = self.current_temperature()

        if self.num_groups == 1:
            routing_weights = torch.ones_like(selector_probabilities)
        elif self.training:
            routing_weights = F.gumbel_softmax(
                selector_logits,
                tau=temperature,
                hard=False,
                dim=1,
            )
        else:
            routing_weights = selector_probabilities

        return (
            selector_probabilities,
            hard_groups,
            routing_weights,
            temperature,
        )

    def _reconstruction_loss(
        self,
        student_states,
        teacher_states,
        routing_weights,
    ):
        expert_outputs = torch.stack(
            [expert(student_states) for expert in self.experts],
            dim=1,
        )
        reconstructed = (
            expert_outputs * routing_weights.unsqueeze(-1)
        ).sum(dim=1)
        squared_error = (teacher_states - reconstructed).pow(2)
        loss = squared_error.sum(dim=1).mean()
        return loss, reconstructed, squared_error

    def _active_prototypes(
        self,
        student_states,
        teacher_states,
        hard_groups,
    ):
        assignments = F.one_hot(
            hard_groups,
            num_classes=self.num_groups,
        ).to(dtype=student_states.dtype)
        group_counts = assignments.sum(dim=0)
        active_mask = group_counts > 0
        active_group_ids = torch.nonzero(
            active_mask,
            as_tuple=False,
        ).reshape(-1)
        normalized_assignments = assignments[:, active_mask]
        normalized_assignments = normalized_assignments / group_counts[
            active_mask
        ].unsqueeze(0).clamp_min(1.0)

        student_prototypes = torch.matmul(
            normalized_assignments.transpose(0, 1),
            student_states,
        )
        teacher_prototypes = torch.matmul(
            normalized_assignments.transpose(0, 1),
            teacher_states,
        )
        return (
            assignments,
            group_counts,
            active_group_ids,
            student_prototypes,
            teacher_prototypes,
        )

    def _group_topology_loss(
        self,
        student_states,
        teacher_states,
        hard_groups,
        active_group_ids,
        student_prototypes,
        teacher_prototypes,
    ):
        if self.group_topology == "prototype_prototype":
            teacher_topology = self._cosine_matrix(
                teacher_prototypes,
                teacher_prototypes,
            )
            student_topology = self._cosine_matrix(
                student_prototypes,
                student_prototypes,
            )
            valid_mask = torch.ones_like(
                teacher_topology,
                dtype=torch.bool,
            )
        else:
            teacher_topology = self._cosine_matrix(
                teacher_prototypes,
                teacher_states,
            )
            student_topology = self._cosine_matrix(
                student_prototypes,
                student_states,
            )
            if self.cross_group_only:
                valid_mask = active_group_ids.unsqueeze(1) != (
                    hard_groups.unsqueeze(0)
                )
            else:
                # This is the behavior of the released HTD implementation.
                valid_mask = torch.ones_like(
                    teacher_topology,
                    dtype=torch.bool,
                )

        squared_error = (teacher_topology - student_topology).pow(2)
        selected_error = squared_error.masked_select(valid_mask)
        loss = selected_error.sum() / float(student_states.size(0))
        return (
            loss,
            teacher_topology,
            student_topology,
            valid_mask,
        )

    def _entity_topology_loss(
        self,
        student_states,
        teacher_states,
        hard_groups,
    ):
        teacher_topology = self._cosine_matrix(
            teacher_states,
            teacher_states,
        )
        student_topology = self._cosine_matrix(
            student_states,
            student_states,
        )
        valid_mask = hard_groups.unsqueeze(1) == hard_groups.unsqueeze(0)
        if self.positive_entity_only:
            # Matches the positive-similarity filtering in the released code.
            valid_mask = valid_mask & (teacher_topology > 0)

        squared_error = (teacher_topology - student_topology).pow(2)
        selected_error = squared_error.masked_select(valid_mask)
        loss = selected_error.sum() / float(student_states.size(0))
        return (
            loss,
            teacher_topology,
            student_topology,
            valid_mask,
        )

    def forward(self, student_states, teacher_states):
        self._validate_inputs(student_states, teacher_states)
        teacher_states = teacher_states.detach().to(
            dtype=student_states.dtype
        )
        batch_size = student_states.size(0)

        (
            selector_probabilities,
            hard_groups,
            routing_weights,
            temperature,
        ) = self._group_assignments(teacher_states)

        reconstruction_loss, reconstructed, squared_error = (
            self._reconstruction_loss(
                student_states=student_states,
                teacher_states=teacher_states,
                routing_weights=routing_weights,
            )
        )
        (
            _assignments,
            group_counts,
            active_group_ids,
            student_prototypes,
            teacher_prototypes,
        ) = self._active_prototypes(
            student_states=student_states,
            teacher_states=teacher_states,
            hard_groups=hard_groups,
        )

        (
            group_loss,
            teacher_group_topology,
            student_group_topology,
            group_valid_mask,
        ) = self._group_topology_loss(
            student_states=student_states,
            teacher_states=teacher_states,
            hard_groups=hard_groups,
            active_group_ids=active_group_ids,
            student_prototypes=student_prototypes,
            teacher_prototypes=teacher_prototypes,
        )
        (
            entity_loss,
            teacher_entity_topology,
            student_entity_topology,
            entity_valid_mask,
        ) = self._entity_topology_loss(
            student_states=student_states,
            teacher_states=teacher_states,
            hard_groups=hard_groups,
        )

        topology_loss = group_loss + entity_loss
        htd_loss = (
            self.gamma * topology_loss
            + (1.0 - self.gamma) * reconstruction_loss
        )

        with torch.no_grad():
            active_counts = group_counts[group_counts > 0]
            occupancy = group_counts / float(batch_size)
            if self.num_groups == 1:
                occupancy_entropy = htd_loss.new_zeros(())
            else:
                occupancy_entropy = -(
                    occupancy.clamp_min(1e-12)
                    * occupancy.clamp_min(1e-12).log()
                ).sum() / math.log(self.num_groups)

            group_teacher_values = teacher_group_topology.masked_select(
                group_valid_mask
            )
            group_student_values = student_group_topology.masked_select(
                group_valid_mask
            )
            entity_teacher_values = teacher_entity_topology.masked_select(
                entity_valid_mask
            )
            entity_student_values = student_entity_topology.masked_select(
                entity_valid_mask
            )

            group_teacher_mean = self._safe_mean(group_teacher_values)
            group_student_mean = self._safe_mean(group_student_values)
            group_mae = self._safe_mean(
                (group_teacher_values - group_student_values).abs()
            )
            entity_teacher_mean = self._safe_mean(entity_teacher_values)
            entity_student_mean = self._safe_mean(entity_student_values)
            entity_mae = self._safe_mean(
                (entity_teacher_values - entity_student_values).abs()
            )

            self.last_diagnostics = {
                "htd_loss": float(htd_loss.detach().item()),
                "topology_loss": float(topology_loss.detach().item()),
                "group_topology_loss": float(group_loss.detach().item()),
                "entity_topology_loss": float(entity_loss.detach().item()),
                "reconstruction_loss": float(
                    reconstruction_loss.detach().item()
                ),
                "reconstruction_mse": float(squared_error.mean().item()),
                "htd_gamma": float(self.gamma),
                "htd_temperature": float(temperature),
                "htd_training_step": float(self.training_step.item()),
                "num_groups": float(self.num_groups),
                "active_group_count": float(active_group_ids.numel()),
                "group_occupancy_entropy": float(occupancy_entropy.item()),
                "active_group_size_mean": float(active_counts.mean().item()),
                "active_group_size_min": float(active_counts.min().item()),
                "active_group_size_max": float(active_counts.max().item()),
                "selector_entropy": float(
                    self._normalized_entropy(
                        selector_probabilities
                    ).item()
                ),
                "selector_max_probability": float(
                    selector_probabilities.max(dim=1).values.mean().item()
                ),
                "routing_max_weight": float(
                    routing_weights.max(dim=1).values.mean().item()
                ),
                "group_relation_count": float(group_valid_mask.sum().item()),
                "entity_relation_count": float(
                    entity_valid_mask.sum().item()
                ),
                "entity_relation_ratio": float(
                    entity_valid_mask.float().mean().item()
                ),
                "group_teacher_similarity_mean": float(
                    group_teacher_mean.item()
                ),
                "group_student_similarity_mean": float(
                    group_student_mean.item()
                ),
                "group_similarity_mae": float(group_mae.item()),
                "entity_teacher_similarity_mean": float(
                    entity_teacher_mean.item()
                ),
                "entity_student_similarity_mean": float(
                    entity_student_mean.item()
                ),
                "entity_similarity_mae": float(entity_mae.item()),
                "teacher_norm_mean": float(
                    teacher_states.norm(dim=1).mean().item()
                ),
                "student_norm_mean": float(
                    student_states.norm(dim=1).mean().item()
                ),
                "reconstruction_norm_mean": float(
                    reconstructed.norm(dim=1).mean().item()
                ),
            }

        if self.training:
            self.training_step.add_(1)
        return htd_loss
