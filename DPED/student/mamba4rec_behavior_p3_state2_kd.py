import torch
import torch.nn.functional as F

from mamba4rec_behavior_p3_state2 import Mamba4RecBehaviorP3State2
from teacher_topk_loader import TeacherTopKStore


class Mamba4RecBehaviorP3State2KD(Mamba4RecBehaviorP3State2):
    """P3-State2 student trained with MBHT Top-K logit distillation."""

    def __init__(self, config, dataset):
        super(Mamba4RecBehaviorP3State2KD, self).__init__(config, dataset)

        if self.loss_type != "CE":
            raise ValueError("Top-K distillation currently requires loss_type='CE'.")

        self.kd_enabled = bool(config["kd_enabled"])
        self.kd_topk = int(config["kd_topk"])
        self.kd_temperature = float(config["kd_temperature"])
        self.kd_weight = float(config["kd_weight"])
        self.kd_validate_targets = bool(config["kd_validate_targets"])
        self.kd_sample_id_field = config["USER_ID_FIELD"]

        if self.kd_topk <= 0:
            raise ValueError("kd_topk must be positive.")
        if self.kd_temperature <= 0:
            raise ValueError("kd_temperature must be positive.")
        if self.kd_weight < 0:
            raise ValueError("kd_weight cannot be negative.")

        self.teacher_topk_store = None
        if self.kd_enabled:
            self.teacher_topk_store = TeacherTopKStore(
                file_path=config["teacher_topk_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
                expected_topk=self.kd_topk,
            )

        self.last_rec_loss = None
        self.last_kd_loss = None

    def calculate_loss(self, interaction):
        item_seq, item_seq_len, behavior_seq = self._get_sequence_inputs(
            interaction
        )
        seq_output = self.forward(
            item_seq,
            item_seq_len,
            behavior_seq,
        )

        device = self.item_embedding.weight.device
        pos_items = interaction[self.POS_ITEM_ID].to(device)

        all_item_logits = torch.matmul(
            seq_output,
            self.item_embedding.weight.transpose(0, 1),
        )
        rec_loss = self.loss_fct(all_item_logits, pos_items)

        if not self.kd_enabled or self.kd_weight == 0:
            self.last_rec_loss = rec_loss.detach()
            self.last_kd_loss = rec_loss.detach().new_zeros(())
            return rec_loss

        sample_ids = interaction[self.kd_sample_id_field]
        teacher_items, teacher_logits = self.teacher_topk_store.get_batch(
            sample_ids=sample_ids,
            sequence_lengths=item_seq_len,
            target_items=pos_items,
            device=device,
            validate_targets=self.kd_validate_targets,
        )

        teacher_item_embeddings = self.item_embedding(teacher_items)
        student_topk_logits = torch.sum(
            seq_output.unsqueeze(1) * teacher_item_embeddings,
            dim=-1,
        )

        temperature = self.kd_temperature
        teacher_probabilities = F.softmax(
            teacher_logits / temperature,
            dim=-1,
        )
        student_log_probabilities = F.log_softmax(
            student_topk_logits / temperature,
            dim=-1,
        )

        kd_loss = F.kl_div(
            student_log_probabilities,
            teacher_probabilities,
            reduction="batchmean",
        ) * (temperature ** 2)
        weighted_kd_loss = self.kd_weight * kd_loss

        self.last_rec_loss = rec_loss.detach()
        self.last_kd_loss = kd_loss.detach()

        # RecBole Trainer sums tuple elements and logs them separately.
        return rec_loss, weighted_kd_loss
