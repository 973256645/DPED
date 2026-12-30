"""P3-State2 RCE-KD with an independently selected teacher seed."""

from pathlib import Path

import torch

from mamba4rec_behavior_p3_state2 import Mamba4RecBehaviorP3State2
from rce_kd_loss import RejuvenatedCrossEntropyKDLoss
from teacher_topk_loader import TeacherTopKStore
from teacher_trajectory_loader import TeacherTrajectoryStore


class Mamba4RecBehaviorP3State2RCEKDSharedTeacher(Mamba4RecBehaviorP3State2):
    """Train P3-State2 with CE plus the official-style RCE-KD objective.

    RCE-KD needs teacher scores on the student's changing candidates. Those
    scores are reconstructed exactly as state-dot-item logits from the stored
    final MBHT state and the separately exported MBHT item embeddings.
    """

    def __init__(self, config, dataset):
        super(Mamba4RecBehaviorP3State2RCEKDSharedTeacher, self).__init__(config, dataset)

        if self.loss_type != "CE":
            raise ValueError("RCE-KD currently requires loss_type='CE'.")

        self.rce_kd_enabled = bool(config["rce_kd_enabled"])
        self.rce_kd_weight = float(config["rce_kd_weight"])
        self.rce_kd_validate_targets = bool(
            config["rce_kd_validate_targets"]
        )
        self.rce_kd_sample_id_field = config["USER_ID_FIELD"]

        if self.rce_kd_weight < 0:
            raise ValueError("rce_kd_weight cannot be negative.")

        self.teacher_topk_store = None
        self.teacher_trajectory_store = None
        self.rce_kd_loss_fct = None
        if self.rce_kd_enabled:
            self.teacher_topk_store = TeacherTopKStore(
                file_path=config["teacher_topk_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
                expected_topk=int(config["rce_kd_teacher_topk"]),
            )
            self.teacher_trajectory_store = TeacherTrajectoryStore(
                file_path=config["teacher_trajectory_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
            )
            self._validate_teacher_sources(config)

            teacher_item_embedding = self._load_teacher_item_embedding(
                file_path=config["teacher_item_embedding_path"],
                item_num=int(dataset.item_num),
                hidden_size=self.teacher_trajectory_store.hidden_size,
                expected_seed=int(config["teacher_seed"]),
                expected_item_mapping_sha256=(
                    self.teacher_topk_store.metadata[
                        "item_mapping_sha256"
                    ]
                ),
            )
            self.rce_kd_loss_fct = RejuvenatedCrossEntropyKDLoss(
                teacher_item_embedding=teacher_item_embedding,
                teacher_topk=int(config["rce_kd_teacher_topk"]),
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

        self.last_rec_loss = None
        self.last_rce_kd_loss = None
        self.last_rce_kd_diagnostics = {}

    def _validate_teacher_sources(self, config):
        topk_metadata = self.teacher_topk_store.metadata
        trajectory_metadata = self.teacher_trajectory_store.metadata
        expected_seed = int(config["teacher_seed"])

        topk_seed = int(topk_metadata.get("seed", -1))
        trajectory_seed = int(trajectory_metadata.get("seed", -1))
        if topk_seed != expected_seed or trajectory_seed != expected_seed:
            raise ValueError(
                "Shared-teacher protocol violated: teacher Top-K and "
                "teacher trajectory must match teacher_seed={} (student "
                "seed={}).".format(expected_seed, config["seed"])
            )
        if len(self.teacher_topk_store) != len(
            self.teacher_trajectory_store
        ):
            raise ValueError(
                "Teacher Top-K and trajectory files contain different sample "
                "counts."
            )

    @staticmethod
    def _load_teacher_item_embedding(
        file_path,
        item_num,
        hidden_size,
        expected_seed,
        expected_item_mapping_sha256,
    ):
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(
                "Teacher item-embedding file does not exist: {}".format(
                    file_path
                )
            )

        payload = torch.load(str(file_path), map_location="cpu")
        if not isinstance(payload, dict):
            raise TypeError(
                "Teacher item-embedding file must contain a dictionary."
            )
        if "item_embedding" not in payload or "metadata" not in payload:
            raise KeyError(
                "Teacher item-embedding file requires item_embedding and "
                "metadata."
            )

        embedding = payload["item_embedding"]
        metadata = payload["metadata"]
        if not torch.is_tensor(embedding) or embedding.dim() != 2:
            raise ValueError(
                "item_embedding must be a tensor with shape [item_num, D]."
            )
        if not isinstance(metadata, dict):
            raise TypeError("Teacher item-embedding metadata is invalid.")
        if tuple(embedding.shape) != (item_num, hidden_size):
            raise ValueError(
                "Teacher item-embedding shape {} does not match expected {}."
                .format(tuple(embedding.shape), (item_num, hidden_size))
            )
        if int(metadata.get("seed", -1)) != expected_seed:
            raise ValueError(
                "Teacher item embedding does not match the configured teacher_seed."
            )
        if int(metadata.get("item_num", -1)) != item_num:
            raise ValueError("Teacher item_num metadata is inconsistent.")
        if int(metadata.get("hidden_size", -1)) != hidden_size:
            raise ValueError("Teacher hidden_size metadata is inconsistent.")
        if (
            metadata.get("item_mapping_sha256")
            != expected_item_mapping_sha256
        ):
            raise ValueError(
                "Teacher item embedding uses a different item-ID mapping."
            )
        if metadata.get("teacher_score_rule") != (
            "state_dot_item_embedding"
        ):
            raise ValueError("Unexpected teacher score reconstruction rule.")

        embedding = embedding.detach().to(
            device="cpu", dtype=torch.float32
        ).contiguous()
        if not torch.isfinite(embedding).all():
            raise ValueError("Teacher item embedding contains NaN or Inf.")
        return embedding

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

        if not self.rce_kd_enabled or self.rce_kd_weight == 0:
            self.last_rec_loss = rec_loss.detach()
            self.last_rce_kd_loss = rec_loss.detach().new_zeros(())
            self.last_rce_kd_diagnostics = {}
            return rec_loss

        sample_ids = interaction[self.rce_kd_sample_id_field]
        teacher_top_items, teacher_top_scores = (
            self.teacher_topk_store.get_batch(
                sample_ids=sample_ids,
                sequence_lengths=item_seq_len,
                target_items=pos_items,
                device=device,
                validate_targets=self.rce_kd_validate_targets,
            )
        )
        _, _, teacher_trajectory = self.teacher_trajectory_store.get_batch(
            sample_ids=sample_ids,
            sequence_lengths=item_seq_len,
            target_items=pos_items,
            device=device,
        )
        teacher_final_state = teacher_trajectory[:, -1, :]

        rce_kd_loss = self.rce_kd_loss_fct(
            student_logits=all_item_logits,
            teacher_state=teacher_final_state,
            teacher_top_items=teacher_top_items,
            teacher_top_scores=teacher_top_scores,
            history_items=item_seq,
            target_items=pos_items,
        )

        self.last_rec_loss = rec_loss.detach()
        self.last_rce_kd_loss = rce_kd_loss.detach()
        self.last_rce_kd_diagnostics = dict(
            self.rce_kd_loss_fct.last_diagnostics
        )

        # RecBole Trainer sums tuple elements and logs them separately.
        return rec_loss, self.rce_kd_weight * rce_kd_loss
