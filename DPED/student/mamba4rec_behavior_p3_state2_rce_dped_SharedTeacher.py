"""RCE-DPED with an independently selected teacher seed."""

import torch

from mamba4rec_behavior_p3_state2_kd_direction_magnitude_trajectory_SharedTeacher import (
    Mamba4RecBehaviorP3State2KDDirectionMagnitudeTrajectorySharedTeacher,
)
from mamba4rec_behavior_p3_state2_rce_kd_SharedTeacher import (
    Mamba4RecBehaviorP3State2RCEKDSharedTeacher,
)
from rce_kd_loss import RejuvenatedCrossEntropyKDLoss


class Mamba4RecBehaviorP3State2RCEDPEDSharedTeacher(
    Mamba4RecBehaviorP3State2KDDirectionMagnitudeTrajectorySharedTeacher
):
    """Replace DPED's final Top-K KL loss with RCE-KD.

    The four-prefix state, unified-prefix distribution, direction-evolution,
    and optional magnitude losses are inherited unchanged from DPED. The
    ordinary final Top-K KL term is deliberately not evaluated or returned.
    """

    def __init__(self, config, dataset):
        super(Mamba4RecBehaviorP3State2RCEDPEDSharedTeacher, self).__init__(
            config,
            dataset,
        )

        if not self.kd_enabled or self.teacher_topk_store is None:
            raise ValueError(
                "RCE-DPED requires kd_enabled=True so the teacher Top-K "
                "store is available. The ordinary kd_weight is not used."
            )
        if self.teacher_trajectory_store is None:
            raise ValueError(
                "RCE-DPED requires trajectory_enabled=True and a teacher "
                "trajectory store."
            )

        self.rce_kd_enabled = bool(config["rce_kd_enabled"])
        self.rce_kd_weight = float(config["rce_kd_weight"])
        self.rce_kd_validate_targets = bool(
            config["rce_kd_validate_targets"]
        )
        if self.rce_kd_weight < 0:
            raise ValueError("rce_kd_weight cannot be negative.")

        rce_teacher_topk = int(config["rce_kd_teacher_topk"])
        if rce_teacher_topk != self.teacher_topk_store.topk:
            raise ValueError(
                "RCE-KD and DPED must use the same teacher Top-K width."
            )

        self.rce_kd_loss_fct = None
        if self.rce_kd_enabled:
            teacher_item_embedding = (
                Mamba4RecBehaviorP3State2RCEKDSharedTeacher.
                _load_teacher_item_embedding(
                    file_path=config["teacher_item_embedding_path"],
                    item_num=int(dataset.item_num),
                    hidden_size=(
                        self.teacher_trajectory_store.hidden_size
                    ),
                    expected_seed=int(config["teacher_seed"]),
                    expected_item_mapping_sha256=(
                        self.teacher_topk_store.metadata[
                            "item_mapping_sha256"
                        ]
                    ),
                )
            )
            self.rce_kd_loss_fct = RejuvenatedCrossEntropyKDLoss(
                teacher_item_embedding=teacher_item_embedding,
                teacher_topk=rce_teacher_topk,
                student_topk=int(config["rce_kd_student_topk"]),
                interesting_count=int(
                    config["rce_kd_interesting_count"]
                ),
                student_pool_size=int(
                    config["rce_kd_student_pool_size"]
                ),
                temperature=float(config["rce_kd_temperature"]),
                sampling_temperature=float(
                    config["rce_kd_sampling_temperature"]
                ),
                beta=float(config["rce_kd_beta"]),
                sample_rank=bool(config["rce_kd_sample_rank"]),
                max_teacher_count=float(
                    config["rce_kd_max_teacher_count"]
                ),
                exclude_history=bool(
                    config["rce_kd_exclude_history"]
                ),
                exclude_target=bool(config["rce_kd_exclude_target"]),
            )

        self.last_rce_kd_loss = None
        self.last_rce_kd_diagnostics = {}

    def _rce_final_loss(
        self,
        student_logits,
        sample_ids,
        item_seq,
        item_seq_len,
        pos_items,
        device,
    ):
        if not self.rce_kd_enabled or self.rce_kd_weight == 0:
            self.last_rce_kd_diagnostics = {}
            return student_logits.new_zeros(())

        teacher_top_items, teacher_top_scores = (
            self.teacher_topk_store.get_batch(
                sample_ids=sample_ids,
                sequence_lengths=item_seq_len,
                target_items=pos_items,
                device=device,
                validate_targets=self.rce_kd_validate_targets,
            )
        )
        _, _, teacher_states = self.teacher_trajectory_store.get_batch(
            sample_ids=sample_ids,
            sequence_lengths=item_seq_len,
            target_items=pos_items,
            device=device,
        )
        teacher_final_state = teacher_states[:, -1, :]

        rce_kd_loss = self.rce_kd_loss_fct(
            student_logits=student_logits,
            teacher_state=teacher_final_state,
            teacher_top_items=teacher_top_items,
            teacher_top_scores=teacher_top_scores,
            history_items=item_seq,
            target_items=pos_items,
        )
        self.last_rce_kd_diagnostics = dict(
            self.rce_kd_loss_fct.last_diagnostics
        )
        return rce_kd_loss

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

        full_sequence_state = self.forward(
            item_seq,
            item_seq_len,
            behavior_seq,
        )
        student_logits = torch.matmul(
            full_sequence_state,
            self.item_embedding.weight.transpose(0, 1),
        )
        rec_loss = self.loss_fct(student_logits, pos_items)
        rce_kd_loss = self._rce_final_loss(
            student_logits=student_logits,
            sample_ids=sample_ids,
            item_seq=item_seq,
            item_seq_len=item_seq_len,
            pos_items=pos_items,
            device=device,
        )
        (
            state_trajectory_loss,
            prefix_distribution_loss,
            direction_trajectory_loss,
            magnitude_trajectory_loss,
            diagnostics,
        ) = self._combined_trajectory_losses(
            item_seq=item_seq,
            item_seq_len=item_seq_len,
            behavior_seq=behavior_seq,
            full_sequence_state=full_sequence_state,
            sample_ids=sample_ids,
            pos_items=pos_items,
            device=device,
        )

        self.last_rec_loss = rec_loss.detach()
        self.last_rce_kd_loss = rce_kd_loss.detach()
        # Preserve the inherited field for generic DPED logging only.
        self.last_kd_loss = self.last_rce_kd_loss
        self.last_trajectory_loss = state_trajectory_loss.detach()
        self.last_prefix_distribution_loss = (
            prefix_distribution_loss.detach()
        )
        self.last_direction_trajectory_loss = (
            direction_trajectory_loss.detach()
        )
        self.last_magnitude_trajectory_loss = (
            magnitude_trajectory_loss.detach()
        )
        self.last_direction_magnitude_diagnostics = diagnostics

        losses = [rec_loss]
        if self.rce_kd_enabled and self.rce_kd_weight > 0:
            losses.append(self.rce_kd_weight * rce_kd_loss)
        if self.trajectory_enabled and self.trajectory_weight > 0:
            losses.append(self.trajectory_weight * state_trajectory_loss)
        if (
            self.prefix_distribution_enabled
            and self.prefix_distribution_weight > 0
        ):
            losses.append(
                self.prefix_distribution_weight * prefix_distribution_loss
            )
        if (
            self.direction_magnitude_enabled
            and self.direction_trajectory_weight > 0
        ):
            losses.append(
                self.direction_trajectory_weight * direction_trajectory_loss
            )
        if (
            self.direction_magnitude_enabled
            and self.magnitude_trajectory_weight > 0
        ):
            losses.append(
                self.magnitude_trajectory_weight * magnitude_trajectory_loss
            )
        return tuple(losses) if len(losses) > 1 else losses[0]
