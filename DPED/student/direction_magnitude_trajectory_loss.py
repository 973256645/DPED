"""Release adapter for DPED's active prefix KL loss.

This is a new compatibility implementation. The original exploratory
transition-loss module was unavailable. The objective follows the retained
SASRec fast path, including the tau**2 multiplier and mean over auxiliary
pairs. The calling models reject nonzero transition weights.
"""
import torch
from torch import nn
from torch.nn import functional as F


class DirectionMagnitudeTrajectoryLoss(nn.Module):
    def __init__(self, prefix_temperature=1.0, evolution_temperature=1.0,
                 magnitude_smooth_l1_beta=1.0):
        super().__init__()
        if prefix_temperature <= 0:
            raise ValueError("Expected positive prefix temperature.")
        self.prefix_temperature = float(prefix_temperature)

    @staticmethod
    def _masked_mean(values, mask):
        weights = mask.to(dtype=torch.float32)
        return (values.float() * weights).sum() / weights.sum().clamp_min(1.0)

    @staticmethod
    def _validate_inputs(student_logits, teacher_logits, candidate_items,
                         candidate_mask, prefix_candidate_mask, prefix_mask,
                         auxiliary_prefix_mask, transition_mask):
        shape = student_logits.shape
        if len(shape) != 3 or shape != teacher_logits.shape or shape != prefix_candidate_mask.shape:
            raise ValueError("Expected equal [batch, prefixes, candidates] tensors.")
        if shape[:2] != prefix_mask.shape or shape[:2] != auxiliary_prefix_mask.shape:
            raise ValueError("Inconsistent prefix masks.")
        if candidate_items.shape != candidate_mask.shape or candidate_mask.shape != (shape[0], shape[2]):
            raise ValueError("Invalid candidate union shape.")
        if torch.any(auxiliary_prefix_mask & ~prefix_mask):
            raise ValueError("An auxiliary prefix is invalid.")
        if torch.any(prefix_candidate_mask & ~candidate_mask.unsqueeze(1)):
            raise ValueError("Candidate selection includes padding.")

    def _prefix_distribution_loss(self, student_logits, teacher_logits,
                                  prefix_candidate_mask, auxiliary_prefix_mask):
        if (teacher_logits.shape != student_logits.shape or
                prefix_candidate_mask.shape != student_logits.shape or
                auxiliary_prefix_mask.shape != student_logits.shape[:-1]):
            raise ValueError("Logit and mask dimensions differ.")
        valid = prefix_candidate_mask.bool()
        active = auxiliary_prefix_mask.bool()
        if torch.any(active & ~valid.any(dim=-1)):
            raise ValueError("Empty active candidate set. Check the teacher cache and split.")
        tau = self.prefix_temperature
        def log_probs(scores):
            return F.log_softmax((scores.float() / tau).masked_fill(~valid, -1e9), dim=-1)
        lt = log_probs(teacher_logits.detach())
        ls = log_probs(student_logits)
        terms = (lt.exp() * (lt - ls)).masked_fill(~valid, 0)
        loss = self._masked_mean(terms.sum(-1) * tau ** 2, active)
        return loss, {"auxiliary_prefix_kl": loss.detach()}

    def forward(self, student_logits, teacher_logits, candidate_items,
                candidate_mask, prefix_candidate_mask, prefix_mask,
                auxiliary_prefix_mask, transition_mask):
        self._validate_inputs(student_logits, teacher_logits, candidate_items,
                              candidate_mask, prefix_candidate_mask, prefix_mask,
                              auxiliary_prefix_mask, transition_mask)
        kl, stats = self._prefix_distribution_loss(student_logits, teacher_logits,
                                                    prefix_candidate_mask, auxiliary_prefix_mask)
        zero = kl.new_zeros(())
        return kl, zero, zero, stats
