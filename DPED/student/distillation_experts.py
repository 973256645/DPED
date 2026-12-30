"""Distillation Experts (DE) for sequential recommendation.

This module adapts the DE component of DE-RRD to a sequential student.  A
teacher-conditioned selector routes each full-sequence representation to one
of several student-to-teacher reconstruction experts through a differentiable
Gumbel-Softmax sample.
"""

import math
from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn


class DistillationExpert(nn.Module):
    """Two-layer student-to-teacher representation decoder."""

    def __init__(self, student_dim, hidden_dim, teacher_dim):
        super(DistillationExpert, self).__init__()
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


class DistillationExperts(nn.Module):
    """Reconstruct frozen teacher states with specialized experts.

    The selector receives the teacher state, as in DE-RRD, and produces a
    distribution over experts. During training, a soft Gumbel-Softmax sample
    provides differentiable near-discrete routing. The temperature follows a
    geometric schedule from ``initial_temperature`` to ``final_temperature``.
    """

    def __init__(
        self,
        student_dim,
        teacher_dim,
        num_experts,
        initial_temperature,
        final_temperature,
        anneal_steps,
        normalize=False,
    ):
        super(DistillationExperts, self).__init__()

        self.student_dim = int(student_dim)
        self.teacher_dim = int(teacher_dim)
        self.num_experts = int(num_experts)
        self.initial_temperature = float(initial_temperature)
        self.final_temperature = float(final_temperature)
        self.anneal_steps = int(anneal_steps)
        self.normalize = bool(normalize)

        if self.student_dim <= 0 or self.teacher_dim <= 0:
            raise ValueError("Student and teacher dimensions must be positive.")
        if self.num_experts <= 0:
            raise ValueError("num_experts must be positive.")
        if self.initial_temperature <= 0 or self.final_temperature <= 0:
            raise ValueError("DE temperatures must be positive.")
        if self.final_temperature > self.initial_temperature:
            raise ValueError(
                "final_temperature cannot exceed initial_temperature."
            )
        if self.anneal_steps <= 0:
            raise ValueError("anneal_steps must be positive.")

        if self.student_dim == self.teacher_dim:
            hidden_dim = max(1, self.student_dim // 2)
        else:
            hidden_dim = max(1, (self.student_dim + self.teacher_dim) // 2)
        self.expert_hidden_dim = hidden_dim

        self.experts = nn.ModuleList(
            [
                DistillationExpert(
                    student_dim=self.student_dim,
                    hidden_dim=self.expert_hidden_dim,
                    teacher_dim=self.teacher_dim,
                )
                for _ in range(self.num_experts)
            ]
        )
        self.selection_network = nn.Linear(
            self.teacher_dim,
            self.num_experts,
        )
        nn.init.xavier_uniform_(self.selection_network.weight)
        nn.init.zeros_(self.selection_network.bias)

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

    def _validate_inputs(self, student_state, teacher_state):
        if student_state.dim() != 2 or teacher_state.dim() != 2:
            raise ValueError("DE states must have shape [B, D].")
        if student_state.size(0) != teacher_state.size(0):
            raise ValueError("Student and teacher DE batch sizes differ.")
        if student_state.size(1) != self.student_dim:
            raise ValueError("Unexpected student representation dimension.")
        if teacher_state.size(1) != self.teacher_dim:
            raise ValueError("Unexpected teacher representation dimension.")
        if student_state.device != teacher_state.device:
            raise ValueError("Student and teacher DE states use different devices.")
        if not student_state.is_floating_point():
            raise TypeError("student_state must be floating point.")
        if not teacher_state.is_floating_point():
            raise TypeError("teacher_state must be floating point.")
        if not torch.isfinite(student_state).all():
            raise ValueError("student_state contains NaN or Inf.")
        if not torch.isfinite(teacher_state).all():
            raise ValueError("teacher_state contains NaN or Inf.")

    @staticmethod
    def _normalized_entropy(probabilities):
        expert_count = probabilities.size(1)
        if expert_count == 1:
            return probabilities.new_zeros(())
        entropy = -(
            probabilities.clamp_min(1e-12)
            * probabilities.clamp_min(1e-12).log()
        ).sum(dim=1)
        return entropy.mean() / math.log(expert_count)

    def forward(self, student_state, teacher_state):
        self._validate_inputs(student_state, teacher_state)

        # Stored teacher representations are fixed supervision targets.
        teacher_state = teacher_state.detach().to(
            dtype=student_state.dtype
        )
        if self.normalize:
            student_input = F.layer_norm(
                student_state,
                (self.student_dim,),
            )
            teacher_target = F.layer_norm(
                teacher_state,
                (self.teacher_dim,),
            )
        else:
            student_input = student_state
            teacher_target = teacher_state

        selection_logits = self.selection_network(teacher_target)
        selection_probabilities = F.softmax(selection_logits, dim=1)
        temperature = self.current_temperature()

        if self.num_experts == 1:
            routing_weights = torch.ones_like(selection_probabilities)
        elif self.training:
            # DE-RRD uses the continuous, rather than straight-through hard,
            # Gumbel-Softmax relaxation so every path remains differentiable.
            routing_weights = F.gumbel_softmax(
                selection_logits,
                tau=temperature,
                hard=False,
                dim=1,
            )
        else:
            routing_weights = selection_probabilities

        expert_outputs = torch.stack(
            [expert(student_input) for expert in self.experts],
            dim=1,
        )
        reconstructed_teacher = (
            expert_outputs * routing_weights.unsqueeze(-1)
        ).sum(dim=1)

        squared_errors = (
            teacher_target - reconstructed_teacher
        ).pow(2)
        per_sample_squared_l2 = squared_errors.sum(dim=1)
        de_loss = per_sample_squared_l2.mean()

        with torch.no_grad():
            hard_assignment = routing_weights.argmax(dim=1)
            expert_usage = torch.bincount(
                hard_assignment,
                minlength=self.num_experts,
            ).to(dtype=student_state.dtype)
            expert_usage = expert_usage / expert_usage.sum().clamp_min(1.0)
            active_experts = (expert_usage > 0).sum()
            if self.num_experts == 1:
                usage_entropy = de_loss.new_zeros(())
            else:
                usage_entropy = -(
                    expert_usage.clamp_min(1e-12)
                    * expert_usage.clamp_min(1e-12).log()
                ).sum() / math.log(self.num_experts)

            self.last_diagnostics = {
                "de_loss": float(de_loss.detach().item()),
                "de_reconstruction_mse": float(
                    squared_errors.mean().item()
                ),
                "de_reconstruction_l2_mean": float(
                    per_sample_squared_l2.sqrt().mean().item()
                ),
                "de_temperature": float(temperature),
                "de_training_step": float(self.training_step.item()),
                "de_num_experts": float(self.num_experts),
                "de_active_experts": float(active_experts.item()),
                "de_selector_entropy": float(
                    self._normalized_entropy(
                        selection_probabilities
                    ).item()
                ),
                "de_usage_entropy": float(usage_entropy.item()),
                "de_selector_max_probability": float(
                    selection_probabilities.max(dim=1).values.mean().item()
                ),
                "de_routing_max_weight": float(
                    routing_weights.max(dim=1).values.mean().item()
                ),
                "de_teacher_norm_mean": float(
                    teacher_target.norm(dim=1).mean().item()
                ),
                "de_student_norm_mean": float(
                    student_input.norm(dim=1).mean().item()
                ),
                "de_reconstruction_norm_mean": float(
                    reconstructed_teacher.norm(dim=1).mean().item()
                ),
            }

        if self.training:
            self.training_step.add_(1)
        return de_loss
