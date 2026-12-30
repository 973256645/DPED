"""P3-State2 student with Relaxed Ranking Distillation (RRD)."""

import torch

from mamba4rec_behavior_p3_state2 import Mamba4RecBehaviorP3State2
from rrd_loss import RelaxedRankingDistillationLoss
from teacher_topk_loader import TeacherTopKStore


class Mamba4RecBehaviorP3State2RRD(Mamba4RecBehaviorP3State2):
    """Train P3-State2 with CE plus the ranking-only RRD objective.

    This baseline intentionally does not add the ordinary Top-K KL loss. The
    stored teacher scores are loaded only because they share the validated
    ``TeacherTopKStore`` payload with the ordered teacher item IDs.
    """

    def __init__(self, config, dataset):
        super(Mamba4RecBehaviorP3State2RRD, self).__init__(config, dataset)

        if self.loss_type != "CE":
            raise ValueError("RRD currently requires loss_type='CE'.")

        self.rrd_enabled = bool(config["rrd_enabled"])
        self.rrd_weight = float(config["rrd_weight"])
        self.rrd_teacher_topk = int(config["rrd_teacher_topk"])
        self.rrd_interesting_count = int(
            config["rrd_interesting_count"]
        )
        self.rrd_uninteresting_count = int(
            config["rrd_uninteresting_count"]
        )
        self.rrd_sampling_temperature = float(
            config["rrd_sampling_temperature"]
        )
        self.rrd_exclude_target = bool(config["rrd_exclude_target"])
        self.rrd_validate_targets = bool(config["rrd_validate_targets"])
        self.rrd_sample_id_field = config["USER_ID_FIELD"]

        if self.rrd_weight < 0:
            raise ValueError("rrd_weight cannot be negative.")
        if self.rrd_teacher_topk <= 0:
            raise ValueError("rrd_teacher_topk must be positive.")
        if self.rrd_interesting_count > self.rrd_teacher_topk:
            raise ValueError(
                "rrd_interesting_count cannot exceed rrd_teacher_topk."
            )

        self.teacher_topk_store = None
        self.rrd_loss_fct = None
        if self.rrd_enabled:
            self.teacher_topk_store = TeacherTopKStore(
                file_path=config["teacher_topk_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
                expected_topk=self.rrd_teacher_topk,
            )
            self.rrd_loss_fct = RelaxedRankingDistillationLoss(
                interesting_count=self.rrd_interesting_count,
                uninteresting_count=self.rrd_uninteresting_count,
                sampling_temperature=self.rrd_sampling_temperature,
                exclude_target=self.rrd_exclude_target,
            )

        self.last_rec_loss = None
        self.last_rrd_loss = None
        self.last_rrd_diagnostics = {}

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

        if not self.rrd_enabled or self.rrd_weight == 0:
            self.last_rec_loss = rec_loss.detach()
            self.last_rrd_loss = rec_loss.detach().new_zeros(())
            self.last_rrd_diagnostics = {}
            return rec_loss

        sample_ids = interaction[self.rrd_sample_id_field]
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

        self.last_rec_loss = rec_loss.detach()
        self.last_rrd_loss = rrd_loss.detach()
        self.last_rrd_diagnostics = dict(
            self.rrd_loss_fct.last_diagnostics
        )

        # RecBole Trainer sums tuple elements and logs them separately.
        return rec_loss, self.rrd_weight * rrd_loss
