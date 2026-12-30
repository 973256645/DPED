"""P3-State2 student with Hierarchical Topology Distillation (HTD)."""

import math

import torch

from htd_loss import HierarchicalTopologyDistillationLoss
from mamba4rec_behavior_p3_state2 import Mamba4RecBehaviorP3State2
from teacher_trajectory_loader import TeacherTrajectoryStore


class Mamba4RecBehaviorP3State2HTD(Mamba4RecBehaviorP3State2):
    """Sequential adaptation of the complete HTD objective.

    A contextual entity is one training sequence. HTD operates on student and
    frozen MBHT full-sequence states in the same batch. The objective is
    strictly ``CE + lambda_HTD * HTD`` and does not include RRD, Top-K KL,
    four-prefix point matching, or DPED losses.
    """

    def __init__(self, config, dataset):
        super(Mamba4RecBehaviorP3State2HTD, self).__init__(config, dataset)

        if self.loss_type != "CE":
            raise ValueError("HTD currently requires loss_type='CE'.")

        self.htd_enabled = bool(config["htd_enabled"])
        self.htd_weight = float(config["htd_weight"])
        self.htd_num_groups = int(config["htd_num_groups"])
        self.htd_gamma = float(config["htd_gamma"])
        self.htd_group_topology = str(config["htd_group_topology"])
        self.htd_initial_temperature = float(
            config["htd_initial_temperature"]
        )
        self.htd_final_temperature = float(
            config["htd_final_temperature"]
        )
        self.htd_positive_entity_only = bool(
            config["htd_positive_entity_only"]
        )
        self.htd_cross_group_only = bool(
            config["htd_cross_group_only"]
        )
        self.htd_sample_id_field = config["USER_ID_FIELD"]

        if self.htd_weight < 0:
            raise ValueError("htd_weight cannot be negative.")
        if self.htd_num_groups <= 0:
            raise ValueError("htd_num_groups must be positive.")

        requested_anneal_steps = int(config["htd_anneal_steps"])
        self.htd_anneal_steps = self._resolve_anneal_steps(
            requested_steps=requested_anneal_steps,
            config=config,
            dataset=dataset,
        )

        self.teacher_trajectory_store = None
        self.htd_loss_fct = None
        if self.htd_enabled:
            self.teacher_trajectory_store = TeacherTrajectoryStore(
                file_path=config["teacher_trajectory_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
            )
            self.htd_loss_fct = HierarchicalTopologyDistillationLoss(
                student_dim=self.hidden_size,
                teacher_dim=self.teacher_trajectory_store.hidden_size,
                num_groups=self.htd_num_groups,
                gamma=self.htd_gamma,
                group_topology=self.htd_group_topology,
                initial_temperature=self.htd_initial_temperature,
                final_temperature=self.htd_final_temperature,
                anneal_steps=self.htd_anneal_steps,
                positive_entity_only=self.htd_positive_entity_only,
                cross_group_only=self.htd_cross_group_only,
            )

        self.last_rec_loss = None
        self.last_htd_loss = None
        self.last_htd_diagnostics = {}

    @staticmethod
    def _resolve_anneal_steps(requested_steps, config, dataset):
        if requested_steps > 0:
            return requested_steps
        if requested_steps < 0:
            raise ValueError("htd_anneal_steps cannot be negative.")

        try:
            sample_count = int(len(dataset))
        except (TypeError, AttributeError):
            sample_count = int(dataset.inter_num)
        batch_size = int(config["train_batch_size"])
        epochs = int(config["epochs"])
        if sample_count <= 0 or batch_size <= 0 or epochs <= 0:
            raise ValueError(
                "Cannot infer a positive HTD temperature schedule."
            )
        steps_per_epoch = int(math.ceil(sample_count / float(batch_size)))
        return max(1, steps_per_epoch * epochs)

    def _get_teacher_final_states(
        self,
        sample_ids,
        sequence_lengths,
        target_items,
        device,
    ):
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
                "HTD teacher final states do not match full sequence lengths."
            )
        return teacher_states[:, -1, :]

    def calculate_loss(self, interaction):
        item_seq, item_seq_len, behavior_seq = self._get_sequence_inputs(
            interaction
        )
        device = self.item_embedding.weight.device
        item_seq = item_seq.to(device)
        item_seq_len = item_seq_len.to(device)
        behavior_seq = behavior_seq.to(device)
        pos_items = interaction[self.POS_ITEM_ID].to(device)

        seq_output = self.forward(item_seq, item_seq_len, behavior_seq)
        all_item_logits = torch.matmul(
            seq_output,
            self.item_embedding.weight.transpose(0, 1),
        )
        rec_loss = self.loss_fct(all_item_logits, pos_items)

        htd_loss = seq_output.new_zeros(())
        if self.htd_enabled and self.htd_weight > 0:
            sample_ids = interaction[self.htd_sample_id_field]
            teacher_final_states = self._get_teacher_final_states(
                sample_ids=sample_ids,
                sequence_lengths=item_seq_len,
                target_items=pos_items,
                device=device,
            )
            htd_loss = self.htd_loss_fct(
                student_states=seq_output,
                teacher_states=teacher_final_states,
            )
            self.last_htd_diagnostics = dict(
                self.htd_loss_fct.last_diagnostics
            )
        else:
            self.last_htd_diagnostics = {}

        self.last_rec_loss = rec_loss.detach()
        self.last_htd_loss = htd_loss.detach()

        if self.htd_enabled and self.htd_weight > 0:
            return rec_loss, self.htd_weight * htd_loss
        return rec_loss
