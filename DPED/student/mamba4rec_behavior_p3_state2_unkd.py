"""P3-State2 student with Unbiased Knowledge Distillation (UnKD)."""

import torch

from mamba4rec_behavior_p3_state2 import Mamba4RecBehaviorP3State2
from teacher_topk_loader import TeacherTopKStore
from unkd_loss import UnbiasedKnowledgeDistillationLoss


class Mamba4RecBehaviorP3State2UnKD(Mamba4RecBehaviorP3State2):
    """Train P3-State2 with CE plus popularity-stratified UnKD.

    The teacher provides per-sequence Top-K rankings. Training item frequency
    defines equal-mass popularity groups. This baseline intentionally excludes
    ordinary Top-K KL, RRD, HTD, trajectory KD, and DPED objectives.
    """

    def __init__(self, config, dataset):
        super(Mamba4RecBehaviorP3State2UnKD, self).__init__(config, dataset)

        if self.loss_type != "CE":
            raise ValueError("UnKD currently requires loss_type='CE'.")

        self.unkd_enabled = bool(config["unkd_enabled"])
        self.unkd_weight = float(config["unkd_weight"])
        self.unkd_teacher_topk = int(config["unkd_teacher_topk"])
        self.unkd_num_groups = int(config["unkd_num_groups"])
        self.unkd_sample_num = int(config["unkd_sample_num"])
        self.unkd_rank_temperature = float(
            config["unkd_rank_temperature"]
        )
        self.unkd_group_weight_power = float(
            config["unkd_group_weight_power"]
        )
        self.unkd_exclude_history = bool(
            config["unkd_exclude_history"]
        )
        self.unkd_exclude_target = bool(config["unkd_exclude_target"])
        self.unkd_validate_targets = bool(
            config["unkd_validate_targets"]
        )
        self.unkd_max_resample_attempts = int(
            config["unkd_max_resample_attempts"]
        )
        self.unkd_sample_id_field = config["USER_ID_FIELD"]

        if self.unkd_weight < 0:
            raise ValueError("unkd_weight cannot be negative.")
        if self.unkd_teacher_topk <= 0:
            raise ValueError("unkd_teacher_topk must be positive.")

        self.teacher_topk_store = None
        self.unkd_loss_fct = None
        if self.unkd_enabled:
            self.teacher_topk_store = TeacherTopKStore(
                file_path=config["teacher_topk_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
                expected_topk=self.unkd_teacher_topk,
            )
            item_popularity = self._training_item_popularity(
                dataset=dataset,
                item_field=config["ITEM_ID_FIELD"],
            )
            self.unkd_loss_fct = UnbiasedKnowledgeDistillationLoss(
                item_popularity=item_popularity,
                num_groups=self.unkd_num_groups,
                sample_num=self.unkd_sample_num,
                rank_temperature=self.unkd_rank_temperature,
                group_weight_power=self.unkd_group_weight_power,
                exclude_history=self.unkd_exclude_history,
                exclude_target=self.unkd_exclude_target,
                max_resample_attempts=self.unkd_max_resample_attempts,
            )

        self.last_rec_loss = None
        self.last_unkd_loss = None
        self.last_unkd_diagnostics = {}

    @staticmethod
    def _training_item_popularity(dataset, item_field):
        try:
            target_items = dataset.inter_feat[item_field]
        except (AttributeError, KeyError) as error:
            raise ValueError(
                "Cannot read training targets for UnKD popularity groups."
            ) from error
        if not torch.is_tensor(target_items):
            raise TypeError("Training target item field must be a tensor.")

        target_items = target_items.detach().to(
            device="cpu", dtype=torch.long
        ).reshape(-1)
        valid = (target_items > 0) & (target_items < int(dataset.item_num))
        if not torch.any(valid):
            raise ValueError("Training data contains no valid target items.")
        popularity = torch.bincount(
            target_items[valid],
            minlength=int(dataset.item_num),
        ).to(torch.float32)
        popularity[0] = 0.0
        return popularity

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

        if not self.unkd_enabled or self.unkd_weight == 0:
            self.last_rec_loss = rec_loss.detach()
            self.last_unkd_loss = rec_loss.detach().new_zeros(())
            self.last_unkd_diagnostics = {}
            return rec_loss

        sample_ids = interaction[self.unkd_sample_id_field]
        teacher_top_items, teacher_top_scores = (
            self.teacher_topk_store.get_batch(
                sample_ids=sample_ids,
                sequence_lengths=item_seq_len,
                target_items=pos_items,
                device=device,
                validate_targets=self.unkd_validate_targets,
            )
        )
        unkd_loss = self.unkd_loss_fct(
            student_states=seq_output,
            item_embedding_weight=self.item_embedding.weight,
            teacher_top_items=teacher_top_items,
            teacher_top_scores=teacher_top_scores,
            excluded_items=(item_seq if self.unkd_exclude_history else None),
            target_items=(pos_items if self.unkd_exclude_target else None),
        )

        self.last_rec_loss = rec_loss.detach()
        self.last_unkd_loss = unkd_loss.detach()
        self.last_unkd_diagnostics = dict(
            self.unkd_loss_fct.last_diagnostics
        )

        # RecBole Trainer sums tuple elements and logs them separately.
        return rec_loss, self.unkd_weight * unkd_loss
