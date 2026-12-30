# -*- coding: utf-8 -*-
"""SASRec trained with Rejuvenated Cross-Entropy Knowledge Distillation.

This module keeps the original RecBole SASRec architecture and evaluation
methods unchanged.  Only the training objective is extended with RCE-KD.

The implementation intentionally reuses the same teacher stores and RCE loss
as the P3-State2 experiments.  Put these existing files either in the RecBole
project root or in ``recbole/model/sequential_recommender``:

* rce_kd_loss.py
* teacher_topk_loader.py
* teacher_trajectory_loader.py
"""

from pathlib import Path

import torch

from recbole.model.sequential_recommender.sasrec import SASRec

from rce_kd_loss import RejuvenatedCrossEntropyKDLoss
from teacher_topk_loader import TeacherTopKStore
from teacher_trajectory_loader import TeacherTrajectoryStore


def _load_torch_payload(path):
    """Load a trusted local teacher artifact across PyTorch versions."""
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


class _RCEKDStudentMixin:
    """Shared RCE-KD training logic for dot-product sequential students."""

    def _init_rce_kd(self, config, dataset):
        if self.loss_type != "CE":
            raise ValueError("RCE-KD requires loss_type='CE'.")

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
            teacher_topk = int(config["rce_kd_teacher_topk"])
            self.teacher_topk_store = TeacherTopKStore(
                file_path=config["teacher_topk_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
                expected_topk=teacher_topk,
            )
            self.teacher_trajectory_store = TeacherTrajectoryStore(
                file_path=config["teacher_trajectory_path"],
                dataset=dataset,
                config=config,
                expected_phase="train",
            )

            teacher_item_embedding, embedding_metadata = (
                self._load_teacher_item_embedding(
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
            )
            self._validate_teacher_sources(
                config=config,
                embedding_metadata=embedding_metadata,
            )

            self.rce_kd_loss_fct = RejuvenatedCrossEntropyKDLoss(
                teacher_item_embedding=teacher_item_embedding,
                teacher_topk=teacher_topk,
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

            # The frozen teacher table must follow model.to(device), but it
            # should not be duplicated inside every RecBole checkpoint.
            self.rce_kd_loss_fct._non_persistent_buffers_set.add(
                "teacher_item_embedding"
            )

        self.last_rec_loss = None
        self.last_rce_kd_loss = None
        self.last_rce_kd_diagnostics = {}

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

        payload = _load_torch_payload(file_path)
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
                "item_embedding must have shape [item_num, hidden_size]."
            )
        if not embedding.is_floating_point():
            raise TypeError("Teacher item_embedding must be floating point.")
        if not isinstance(metadata, dict):
            raise TypeError("Teacher item-embedding metadata is invalid.")
        if tuple(embedding.shape) != (item_num, hidden_size):
            raise ValueError(
                "Teacher item-embedding shape {} does not match {}.".format(
                    tuple(embedding.shape), (item_num, hidden_size)
                )
            )
        if int(metadata.get("seed", -1)) != expected_seed:
            raise ValueError(
                "Teacher item embedding does not match teacher_seed."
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
        return embedding, metadata

    def _validate_teacher_sources(self, config, embedding_metadata):
        topk_metadata = self.teacher_topk_store.metadata
        trajectory_metadata = self.teacher_trajectory_store.metadata
        expected_seed = int(config["teacher_seed"])
        expected_dataset = str(config["dataset"])

        metadata_by_source = {
            "Top-K": topk_metadata,
            "trajectory": trajectory_metadata,
            "item embedding": embedding_metadata,
        }
        checkpoints = {}
        for source_name, metadata in metadata_by_source.items():
            if int(metadata.get("seed", -1)) != expected_seed:
                raise ValueError(
                    "{} seed does not match teacher_seed={}.".format(
                        source_name, expected_seed
                    )
                )
            if str(metadata.get("dataset", "")) != expected_dataset:
                raise ValueError(
                    "{} dataset does not match dataset='{}'.".format(
                        source_name, expected_dataset
                    )
                )
            checkpoint = str(metadata.get("checkpoint", ""))
            if not checkpoint:
                raise ValueError(
                    "{} metadata is missing checkpoint.".format(source_name)
                )
            checkpoints[source_name] = Path(checkpoint).name

        if len(set(checkpoints.values())) != 1:
            raise ValueError(
                "Teacher artifacts come from different checkpoints: {}".format(
                    checkpoints
                )
            )

        topk_store = self.teacher_topk_store
        trajectory_store = self.teacher_trajectory_store
        if len(topk_store) != len(trajectory_store):
            raise ValueError(
                "Teacher Top-K and trajectory sample counts differ."
            )
        aligned_fields = (
            ("sample_ids", topk_store.sample_ids, trajectory_store.sample_ids),
            (
                "sequence_lengths",
                topk_store.sequence_lengths,
                trajectory_store.sequence_lengths,
            ),
            (
                "target_items",
                topk_store.target_items,
                trajectory_store.target_items,
            ),
        )
        for field_name, topk_value, trajectory_value in aligned_fields:
            if not torch.equal(topk_value, trajectory_value):
                raise ValueError(
                    "Teacher Top-K and trajectory {} are not aligned.".format(
                        field_name
                    )
                )

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]

        seq_output = self.forward(item_seq, item_seq_len)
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

        device = all_item_logits.device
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


class SASRecRCEKD(_RCEKDStudentMixin, SASRec):
    """The original RecBole SASRec optimized with CE plus RCE-KD."""

    def __init__(self, config, dataset):
        SASRec.__init__(self, config, dataset)
        self._init_rce_kd(config, dataset)
