import torch
from torch import nn
import torch.nn.functional as F

from mamba4rec_behavior_p3_state2 import Mamba4RecBehaviorP3State2
from teacher_topk_loader import TeacherTopKStore
from teacher_trajectory_loader import TeacherTrajectoryStore


class Mamba4RecBehaviorP3State2KDTrajectory(
    Mamba4RecBehaviorP3State2
):
    """P3-State2 with MBHT Top-K logit KD and four-prefix point KD."""

    def __init__(self, config, dataset):
        super(Mamba4RecBehaviorP3State2KDTrajectory, self).__init__(
            config, dataset
        )
        if self.loss_type != "CE":
            raise ValueError("Distillation requires loss_type='CE'.")

        self.kd_enabled = bool(config["kd_enabled"])
        self.kd_topk = int(config["kd_topk"])
        self.kd_temperature = float(config["kd_temperature"])
        self.kd_weight = float(config["kd_weight"])
        self.kd_validate_targets = bool(config["kd_validate_targets"])
        self.sample_id_field = config["USER_ID_FIELD"]

        self.trajectory_enabled = bool(config["trajectory_enabled"])
        self.trajectory_weight = float(config["trajectory_weight"])
        self.trajectory_normalize = bool(config["trajectory_normalize"])

        if self.kd_temperature <= 0:
            raise ValueError("kd_temperature must be positive.")
        if self.kd_weight < 0 or self.trajectory_weight < 0:
            raise ValueError("Distillation weights cannot be negative.")

        self.teacher_topk_store = None
        if self.kd_enabled:
            self.teacher_topk_store = TeacherTopKStore(
                file_path=config["teacher_topk_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
                expected_topk=self.kd_topk,
            )

        self.teacher_trajectory_store = None
        self.trajectory_projector = None
        if self.trajectory_enabled:
            self.teacher_trajectory_store = TeacherTrajectoryStore(
                file_path=config["teacher_trajectory_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
            )
            self.trajectory_projector = nn.Linear(
                self.hidden_size,
                self.teacher_trajectory_store.hidden_size,
                bias=False,
            )
            nn.init.xavier_uniform_(self.trajectory_projector.weight)

        self.last_rec_loss = None
        self.last_kd_loss = None
        self.last_trajectory_loss = None

    @staticmethod
    def _truncate_sequence(item_seq, behavior_seq, prefix_lengths):
        positions = torch.arange(
            item_seq.size(1), device=item_seq.device
        ).unsqueeze(0)
        keep = positions < prefix_lengths.unsqueeze(1)
        return (
            item_seq.masked_fill(~keep, 0),
            behavior_seq.masked_fill(~keep, 0),
        )

    def _student_prefix_states(
        self,
        item_seq,
        item_seq_len,
        behavior_seq,
        prefix_lengths,
        full_sequence_state,
    ):
        states = []
        for prefix_index in range(prefix_lengths.size(1)):
            if prefix_index == prefix_lengths.size(1) - 1:
                if not torch.equal(
                    prefix_lengths[:, prefix_index], item_seq_len
                ):
                    raise ValueError(
                        "The fourth teacher prefix is not the full sequence."
                    )
                states.append(full_sequence_state)
                continue

            lengths = prefix_lengths[:, prefix_index]
            prefix_items, prefix_behaviors = self._truncate_sequence(
                item_seq, behavior_seq, lengths
            )
            states.append(self.forward(prefix_items, lengths, prefix_behaviors))
        return torch.stack(states, dim=1)

    def _logit_kd_loss(
        self,
        seq_output,
        sample_ids,
        item_seq_len,
        pos_items,
        device,
    ):
        if not self.kd_enabled or self.kd_weight == 0:
            return seq_output.new_zeros(())

        teacher_items, teacher_logits = self.teacher_topk_store.get_batch(
            sample_ids=sample_ids,
            sequence_lengths=item_seq_len,
            target_items=pos_items,
            device=device,
            validate_targets=self.kd_validate_targets,
        )
        teacher_item_embeddings = self.item_embedding(teacher_items)
        student_logits = torch.sum(
            seq_output.unsqueeze(1) * teacher_item_embeddings, dim=-1
        )
        temperature = self.kd_temperature
        teacher_probabilities = F.softmax(
            teacher_logits / temperature, dim=-1
        )
        student_log_probabilities = F.log_softmax(
            student_logits / temperature, dim=-1
        )
        return F.kl_div(
            student_log_probabilities,
            teacher_probabilities,
            reduction="batchmean",
        ) * (temperature ** 2)

    def _trajectory_loss(
        self,
        item_seq,
        item_seq_len,
        behavior_seq,
        full_sequence_state,
        sample_ids,
        pos_items,
        device,
    ):
        if not self.trajectory_enabled or self.trajectory_weight == 0:
            return full_sequence_state.new_zeros(())

        prefix_lengths, prefix_mask, teacher_states = (
            self.teacher_trajectory_store.get_batch(
                sample_ids=sample_ids,
                sequence_lengths=item_seq_len,
                target_items=pos_items,
                device=device,
            )
        )
        student_states = self._student_prefix_states(
            item_seq=item_seq,
            item_seq_len=item_seq_len,
            behavior_seq=behavior_seq,
            prefix_lengths=prefix_lengths,
            full_sequence_state=full_sequence_state,
        )
        student_states = self.trajectory_projector(student_states)

        if self.trajectory_normalize:
            hidden_size = student_states.size(-1)
            student_states = F.layer_norm(student_states, (hidden_size,))
            teacher_states = F.layer_norm(teacher_states, (hidden_size,))

        point_losses = F.mse_loss(
            student_states,
            teacher_states,
            reduction="none",
        ).mean(dim=-1)
        valid = prefix_mask.to(dtype=point_losses.dtype)
        return (point_losses * valid).sum() / valid.sum().clamp_min(1.0)

    def calculate_loss(self, interaction):
        item_seq, item_seq_len, behavior_seq = self._get_sequence_inputs(
            interaction
        )
        device = self.item_embedding.weight.device
        item_seq = item_seq.to(device)
        item_seq_len = item_seq_len.to(device)
        behavior_seq = behavior_seq.to(device)
        pos_items = interaction[self.POS_ITEM_ID].to(device)
        sample_ids = interaction[self.sample_id_field]

        seq_output = self.forward(item_seq, item_seq_len, behavior_seq)
        logits = torch.matmul(
            seq_output, self.item_embedding.weight.transpose(0, 1)
        )
        rec_loss = self.loss_fct(logits, pos_items)
        kd_loss = self._logit_kd_loss(
            seq_output,
            sample_ids,
            item_seq_len,
            pos_items,
            device,
        )
        trajectory_loss = self._trajectory_loss(
            item_seq,
            item_seq_len,
            behavior_seq,
            seq_output,
            sample_ids,
            pos_items,
            device,
        )

        self.last_rec_loss = rec_loss.detach()
        self.last_kd_loss = kd_loss.detach()
        self.last_trajectory_loss = trajectory_loss.detach()

        losses = [rec_loss]
        if self.kd_enabled and self.kd_weight > 0:
            losses.append(self.kd_weight * kd_loss)
        if self.trajectory_enabled and self.trajectory_weight > 0:
            losses.append(self.trajectory_weight * trajectory_loss)
        return tuple(losses) if len(losses) > 1 else losses[0]
