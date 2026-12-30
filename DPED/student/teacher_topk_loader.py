import hashlib
from pathlib import Path

import torch


def _item_mapping_sha256(dataset, item_field):
    """Compute the same item-token mapping hash used by the MBHT exporter."""
    try:
        tokens = dataset.field2id_token[item_field]
    except (AttributeError, KeyError) as error:
        raise ValueError(
            f"Cannot read item mapping for field '{item_field}' from dataset."
        ) from error

    serialized = "\n".join(map(str, tokens)).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


class TeacherTopKStore:
    """CPU-side store for matching each student sample to MBHT Top-K logits."""

    REQUIRED_KEYS = {
        "sample_ids",
        "target_items",
        "sequence_lengths",
        "top_items",
        "top_scores",
        "metadata",
    }

    def __init__(
        self,
        file_path,
        dataset,
        config,
        expected_phase="train",
        expected_topk=100,
    ):
        self.file_path = Path(file_path)
        if not self.file_path.is_file():
            raise FileNotFoundError(
                f"Teacher Top-K file does not exist: {self.file_path}"
            )

        payload = torch.load(str(self.file_path), map_location="cpu")
        if not isinstance(payload, dict):
            raise TypeError("Teacher Top-K file must contain a dictionary.")

        missing_keys = self.REQUIRED_KEYS.difference(payload.keys())
        if missing_keys:
            raise KeyError(
                f"Teacher Top-K file is missing keys: {sorted(missing_keys)}"
            )

        self.sample_ids = self._as_vector(
            payload["sample_ids"], "sample_ids", torch.long
        )
        self.target_items = self._as_vector(
            payload["target_items"], "target_items", torch.long
        )
        self.sequence_lengths = self._as_vector(
            payload["sequence_lengths"], "sequence_lengths", torch.long
        )
        self.top_items = self._as_matrix(
            payload["top_items"], "top_items", torch.long
        )
        self.top_scores = self._as_matrix(
            payload["top_scores"], "top_scores", torch.float32
        )
        self.metadata = payload["metadata"]

        self._validate_shapes()
        self._validate_values()
        self._validate_metadata(
            dataset=dataset,
            config=config,
            expected_phase=expected_phase,
            expected_topk=expected_topk,
        )
        self._build_sample_lookup()

    @staticmethod
    def _as_vector(value, name, dtype):
        if not torch.is_tensor(value):
            raise TypeError(f"'{name}' must be a tensor.")
        if value.dim() != 1:
            raise ValueError(f"'{name}' must have shape [N], got {tuple(value.shape)}")
        return value.detach().to(device="cpu", dtype=dtype).contiguous()

    @staticmethod
    def _as_matrix(value, name, dtype):
        if not torch.is_tensor(value):
            raise TypeError(f"'{name}' must be a tensor.")
        if value.dim() != 2:
            raise ValueError(
                f"'{name}' must have shape [N, K], got {tuple(value.shape)}"
            )
        return value.detach().to(device="cpu", dtype=dtype).contiguous()

    def _validate_shapes(self):
        sample_count = self.sample_ids.numel()
        named_tensors = {
            "target_items": self.target_items,
            "sequence_lengths": self.sequence_lengths,
            "top_items": self.top_items,
            "top_scores": self.top_scores,
        }
        for name, tensor in named_tensors.items():
            if tensor.size(0) != sample_count:
                raise ValueError(
                    f"'{name}' contains {tensor.size(0)} samples, "
                    f"but sample_ids contains {sample_count}."
                )

        if self.top_items.shape != self.top_scores.shape:
            raise ValueError(
                "top_items and top_scores must have identical [N, K] shapes."
            )
        if sample_count == 0 or self.top_items.size(1) == 0:
            raise ValueError("Teacher Top-K file cannot be empty.")

    def _validate_values(self):
        if torch.any(self.sample_ids < 0):
            raise ValueError("sample_ids contains negative IDs.")
        if torch.any(self.target_items <= 0):
            raise ValueError("target_items contains padding or invalid item IDs.")
        if torch.any(self.top_items <= 0):
            raise ValueError("top_items contains padding or invalid item IDs.")
        if not torch.isfinite(self.top_scores).all():
            raise ValueError("top_scores contains NaN or Inf values.")

    def _validate_metadata(
        self,
        dataset,
        config,
        expected_phase,
        expected_topk,
    ):
        if not isinstance(self.metadata, dict):
            raise TypeError("'metadata' must be a dictionary.")

        phase = self.metadata.get("phase")
        if phase != expected_phase:
            raise ValueError(
                f"Expected teacher phase '{expected_phase}', got '{phase}'."
            )

        file_topk = int(self.metadata.get("topk", self.top_items.size(1)))
        if file_topk != self.top_items.size(1):
            raise ValueError("metadata.topk does not match the stored tensor shape.")
        if expected_topk is not None and file_topk != int(expected_topk):
            raise ValueError(
                f"Expected Top-{expected_topk}, but file contains Top-{file_topk}."
            )

        item_num = int(self.metadata.get("item_num", -1))
        if item_num != int(dataset.item_num):
            raise ValueError(
                f"Teacher item_num={item_num}, student item_num={dataset.item_num}."
            )
        if torch.any(self.target_items >= item_num):
            raise ValueError("target_items contains IDs outside the item vocabulary.")
        if torch.any(self.top_items >= item_num):
            raise ValueError("top_items contains IDs outside the item vocabulary.")

        item_field = config["ITEM_ID_FIELD"]
        expected_hash = self.metadata.get("item_mapping_sha256")
        if not expected_hash:
            raise ValueError("Teacher metadata is missing item_mapping_sha256.")
        actual_hash = _item_mapping_sha256(dataset, item_field)
        if actual_hash != expected_hash:
            raise ValueError(
                "Teacher and student use different internal item-ID mappings."
            )

    def _build_sample_lookup(self):
        self._dict_lookup = {}
        duplicate_keys = []

        for row, key in enumerate(
            zip(
                self.sample_ids.tolist(),
                self.sequence_lengths.tolist(),
                self.target_items.tolist(),
            )
        ):
            if key in self._dict_lookup:
                duplicate_keys.append(key)
                if len(duplicate_keys) >= 10:
                    break
            else:
                self._dict_lookup[key] = row

        if duplicate_keys:
            raise ValueError(
                "The composite key (session_id, sequence_length, target_item) "
                f"is still duplicated: {duplicate_keys}. A unique row ID is required."
            )

    def _find_rows(self, sample_ids, sequence_lengths, target_items):
        query_keys = list(
            zip(
                sample_ids.tolist(),
                sequence_lengths.tolist(),
                target_items.tolist(),
            )
        )
        rows = torch.tensor(
            [self._dict_lookup.get(key, -1) for key in query_keys],
            dtype=torch.long,
        )

        missing = rows < 0
        if torch.any(missing):
            missing_indices = torch.nonzero(
                missing, as_tuple=False
            ).reshape(-1)[:10].tolist()
            missing_keys = [query_keys[index] for index in missing_indices]
            raise KeyError(
                "Teacher Top-K data is missing composite keys "
                "(session_id, sequence_length, target_item): "
                f"{missing_keys}"
            )
        return rows

    def get_batch(
        self,
        sample_ids,
        sequence_lengths,
        target_items=None,
        device=None,
        validate_targets=True,
    ):
        """Return teacher Top-K item IDs and raw logits for one student batch."""
        if not torch.is_tensor(sample_ids):
            raise TypeError("sample_ids must be a tensor.")
        if not torch.is_tensor(sequence_lengths):
            raise TypeError("sequence_lengths must be a tensor.")
        if target_items is None or not torch.is_tensor(target_items):
            raise TypeError("target_items must be a tensor.")

        query_sample_ids = sample_ids.detach().to(
            device="cpu", dtype=torch.long
        ).reshape(-1)
        query_sequence_lengths = sequence_lengths.detach().to(
            device="cpu", dtype=torch.long
        ).reshape(-1)
        query_targets = target_items.detach().to(
            device="cpu", dtype=torch.long
        ).reshape(-1)

        if not (
            query_sample_ids.numel()
            == query_sequence_lengths.numel()
            == query_targets.numel()
        ):
            raise ValueError(
                "sample_ids, sequence_lengths and target_items have different sizes."
            )

        rows = self._find_rows(
            query_sample_ids,
            query_sequence_lengths,
            query_targets,
        )

        if validate_targets:
            expected_targets = self.target_items[rows]
            mismatch = query_targets != expected_targets
            if torch.any(mismatch):
                first = torch.nonzero(mismatch, as_tuple=False).reshape(-1)[:10]
                details = [
                    (
                        int(query_sample_ids[index].item()),
                        int(query_targets[index].item()),
                        int(expected_targets[index].item()),
                    )
                    for index in first
                ]
                raise ValueError(
                    "Teacher/student target mismatch "
                    "(sample_id, student_target, teacher_target): "
                    f"{details}"
                )

        top_items = self.top_items[rows]
        top_scores = self.top_scores[rows]

        if device is not None:
            top_items = top_items.to(device)
            top_scores = top_scores.to(device)

        return top_items, top_scores

    @property
    def topk(self):
        return self.top_items.size(1)

    def __len__(self):
        return self.sample_ids.numel()
