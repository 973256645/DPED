"""P3-State2 student with the complete DE-RRD objective."""

import math

import torch

from distillation_experts import DistillationExperts
from mamba4rec_behavior_p3_state2_rrd import (
    Mamba4RecBehaviorP3State2RRD,
)
from teacher_trajectory_loader import TeacherTrajectoryStore


class Mamba4RecBehaviorP3State2DERRD(
    Mamba4RecBehaviorP3State2RRD
):
    """Sequential adaptation of Distillation Experts plus RRD.

    The objective is strictly ``CE + lambda_RRD * RRD + lambda_DE * DE``.
    DE reconstructs only the frozen MBHT full-sequence state stored at the
    fourth trajectory position. It does not apply four-prefix trajectory KD,
    ordinary Top-K KL, or any DPED evolution objective.
    """

    def __init__(self, config, dataset):
        super(Mamba4RecBehaviorP3State2DERRD, self).__init__(
            config,
            dataset,
        )

        self.de_enabled = bool(config["de_enabled"])
        self.de_weight = float(config["de_weight"])
        self.de_num_experts = int(config["de_num_experts"])
        self.de_initial_temperature = float(
            config["de_initial_temperature"]
        )
        self.de_final_temperature = float(
            config["de_final_temperature"]
        )
        self.de_normalize = bool(config["de_normalize"])

        if self.de_weight < 0:
            raise ValueError("de_weight cannot be negative.")
        if self.de_num_experts <= 0:
            raise ValueError("de_num_experts must be positive.")

        requested_anneal_steps = int(config["de_anneal_steps"])
        self.de_anneal_steps = self._resolve_anneal_steps(
            requested_steps=requested_anneal_steps,
            config=config,
            dataset=dataset,
        )

        self.teacher_trajectory_store = None
        self.distillation_experts = None
        if self.de_enabled:
            self.teacher_trajectory_store = TeacherTrajectoryStore(
                file_path=config["teacher_trajectory_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
            )
            self.distillation_experts = DistillationExperts(
                student_dim=self.hidden_size,
                teacher_dim=self.teacher_trajectory_store.hidden_size,
                num_experts=self.de_num_experts,
                initial_temperature=self.de_initial_temperature,
                final_temperature=self.de_final_temperature,
                anneal_steps=self.de_anneal_steps,
                normalize=self.de_normalize,
            )

        self.last_de_loss = None
        self.last_de_diagnostics = {}

    @staticmethod
    def _resolve_anneal_steps(requested_steps, config, dataset):
        if requested_steps > 0:
            return requested_steps
        if requested_steps < 0:
            raise ValueError("de_anneal_steps cannot be negative.")

        try:
            sample_count = int(len(dataset))
        except (TypeError, AttributeError):
            sample_count = int(dataset.inter_num)
        batch_size = int(config["train_batch_size"])
        epochs = int(config["epochs"])
        if sample_count <= 0 or batch_size <= 0 or epochs <= 0:
            raise ValueError(
                "Cannot infer a positive DE temperature schedule."
            )
        steps_per_epoch = int(math.ceil(sample_count / float(batch_size)))
        return max(1, steps_per_epoch * epochs)

    def _de_loss(
        self,
        student_state,
        sample_ids,
        sequence_lengths,
        target_items,
        device,
    ):
        if not self.de_enabled or self.de_weight == 0:
            self.last_de_diagnostics = {}
            return student_state.new_zeros(())

        prefix_lengths, _prefix_mask, teacher_states = (
            self.teacher_trajectory_store.get_batch(
                sample_ids=sample_ids,
                sequence_lengths=sequence_lengths,
                target_items=target_items,
                device=device,
            )
        )
        if not torch.equal(prefix_lengths[:, -1], sequence_lengths):
            raise ValueError(
                "DE teacher final states do not match full sequence lengths."
            )

        teacher_final_state = teacher_states[:, -1, :]
        de_loss = self.distillation_experts(
            student_state=student_state,
            teacher_state=teacher_final_state,
        )
        self.last_de_diagnostics = dict(
            self.distillation_experts.last_diagnostics
        )
        return de_loss

    def calculate_loss(self, interaction):
        item_seq, item_seq_len, behavior_seq = self._get_sequence_inputs(
            interaction
        )
        device = self.item_embedding.weight.device
        item_seq = item_seq.to(device)
        item_seq_len = item_seq_len.to(device)
        behavior_seq = behavior_seq.to(device)
        pos_items = interaction[self.POS_ITEM_ID].to(device)
        sample_ids = interaction[self.rrd_sample_id_field]

        seq_output = self.forward(item_seq, item_seq_len, behavior_seq)
        all_item_logits = torch.matmul(
            seq_output,
            self.item_embedding.weight.transpose(0, 1),
        )
        rec_loss = self.loss_fct(all_item_logits, pos_items)

        rrd_loss = seq_output.new_zeros(())
        if self.rrd_enabled and self.rrd_weight > 0:
            teacher_top_items, _teacher_top_scores = (
                self.teacher_topk_store.get_batch(
                    sample_ids=sample_ids,
                    sequence_lengths=item_seq_len,
                    target_items=pos_items,
                    device=device,
                    validate_targets=self.rrd_validate_targets,
                )
            )
            rrd_loss = self.rrd_loss_fct(
                student_states=seq_output,
                item_embedding_weight=self.item_embedding.weight,
                teacher_top_items=teacher_top_items,
                excluded_items=item_seq,
                target_items=pos_items,
            )
            self.last_rrd_diagnostics = dict(
                self.rrd_loss_fct.last_diagnostics
            )
        else:
            self.last_rrd_diagnostics = {}

        de_loss = self._de_loss(
            student_state=seq_output,
            sample_ids=sample_ids,
            sequence_lengths=item_seq_len,
            target_items=pos_items,
            device=device,
        )

        self.last_rec_loss = rec_loss.detach()
        self.last_rrd_loss = rrd_loss.detach()
        self.last_de_loss = de_loss.detach()

        losses = [rec_loss]
        if self.rrd_enabled and self.rrd_weight > 0:
            losses.append(self.rrd_weight * rrd_loss)
        if self.de_enabled and self.de_weight > 0:
            losses.append(self.de_weight * de_loss)
        return tuple(losses) if len(losses) > 1 else losses[0]
