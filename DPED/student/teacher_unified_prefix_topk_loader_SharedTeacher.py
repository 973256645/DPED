import hashlib
from pathlib import Path

import torch


EXPECTED_PREFIX_RATIOS = (0.25, 0.50, 0.75, 1.00)


def _item_mapping_sha256(dataset, item_field):
    try:
        tokens = dataset.field2id_token[item_field]
    except (AttributeError, KeyError) as error:
        raise ValueError(
            f"Cannot read item mapping for field '{item_field}' from dataset."
        ) from error
    serialized = "\n".join(map(str, tokens)).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _expected_prefix_structure(sequence_lengths):
    lengths = sequence_lengths.to(dtype=torch.long)
    prefix_lengths = torch.stack(
        (
            (lengths + 3) // 4,
            (lengths + 1) // 2,
            (3 * lengths + 3) // 4,
            lengths,
        ),
        dim=1,
    )
    prefix_mask = torch.ones_like(prefix_lengths, dtype=torch.bool)
    prefix_mask[:, 1:] = (
        prefix_lengths[:, 1:] != prefix_lengths[:, :-1]
    )
    transition_mask = prefix_lengths[:, 1:] > prefix_lengths[:, :-1]
    return prefix_lengths, prefix_mask, transition_mask


class TeacherUnifiedPrefixTopKStoreSharedTeacher:
    """CPU store for four-prefix MBHT logits on one per-sample item union."""

    REQUIRED_KEYS = {
        "sample_ids",
        "target_items",
        "sequence_lengths",
        "prefix_lengths",
        "prefix_mask",
        "transition_mask",
        "candidate_items",
        "teacher_logits",
        "metadata",
    }

    def __init__(
        self,
        file_path,
        dataset,
        config,
        expected_phase="train",
        expected_topk=100,
        validation_chunk_size=4096,
    ):
        self.file_path = Path(file_path)
        if not self.file_path.is_file():
            raise FileNotFoundError(
                "Unified teacher prefix file does not exist: "
                f"{self.file_path}"
            )
        self.validation_chunk_size = int(validation_chunk_size)
        if self.validation_chunk_size <= 0:
            raise ValueError("validation_chunk_size must be positive.")

        payload = torch.load(str(self.file_path), map_location="cpu")
        if not isinstance(payload, dict):
            raise TypeError("Unified teacher file must contain a dictionary.")
        missing = self.REQUIRED_KEYS.difference(payload.keys())
        if missing:
            raise KeyError(
                f"Unified teacher file is missing keys: {sorted(missing)}"
            )

        self.sample_ids = self._vector(payload["sample_ids"], "sample_ids")
        self.target_items = self._vector(
            payload["target_items"], "target_items"
        )
        self.sequence_lengths = self._vector(
            payload["sequence_lengths"], "sequence_lengths"
        )
        self.prefix_lengths = self._matrix(
            payload["prefix_lengths"], "prefix_lengths", torch.long
        )
        self.prefix_mask = self._matrix(
            payload["prefix_mask"], "prefix_mask", torch.bool
        )
        self.transition_mask = self._matrix(
            payload["transition_mask"], "transition_mask", torch.bool
        )
        self.candidate_items = self._matrix(
            payload["candidate_items"], "candidate_items", torch.int32
        )
        self.teacher_logits = self._float_tensor3(
            payload["teacher_logits"], "teacher_logits"
        )
        self.metadata = payload["metadata"]

        self._validate_shapes()
        self._validate_prefix_values()
        self._validate_metadata(
            dataset=dataset,
            config=config,
            expected_phase=expected_phase,
            expected_topk=expected_topk,
        )
        self._validate_candidates_and_logits(int(dataset.item_num))
        self._build_lookup()

    @staticmethod
    def _vector(value, name):
        if not torch.is_tensor(value) or value.dim() != 1:
            raise ValueError(f"'{name}' must be a tensor with shape [N].")
        return value.detach().to(device="cpu", dtype=torch.long).contiguous()

    @staticmethod
    def _matrix(value, name, dtype):
        if not torch.is_tensor(value) or value.dim() != 2:
            raise ValueError(f"'{name}' must be a tensor with shape [N, D].")
        return value.detach().to(device="cpu", dtype=dtype).contiguous()

    @staticmethod
    def _float_tensor3(value, name):
        if not torch.is_tensor(value) or value.dim() != 3:
            raise ValueError(f"'{name}' must have shape [N, P, U].")
        if not value.is_floating_point():
            raise TypeError(f"'{name}' must be floating point.")
        # Keep float16 storage on CPU; only the requested batch becomes float32.
        return value.detach().to(device="cpu").contiguous()

    def _validate_shapes(self):
        sample_count = self.sample_ids.numel()
        if sample_count == 0:
            raise ValueError("Unified teacher file cannot be empty.")
        for name, tensor in (
            ("target_items", self.target_items),
            ("sequence_lengths", self.sequence_lengths),
            ("prefix_lengths", self.prefix_lengths),
            ("prefix_mask", self.prefix_mask),
            ("transition_mask", self.transition_mask),
            ("candidate_items", self.candidate_items),
            ("teacher_logits", self.teacher_logits),
        ):
            if tensor.size(0) != sample_count:
                raise ValueError(
                    f"'{name}' has {tensor.size(0)} rows; expected {sample_count}."
                )
        if self.prefix_lengths.shape != self.prefix_mask.shape:
            raise ValueError("prefix_lengths and prefix_mask shapes differ.")
        if self.prefix_lengths.size(1) != 4:
            raise ValueError("Exactly four prefix positions are required.")
        if self.transition_mask.shape != (sample_count, 3):
            raise ValueError("transition_mask must have shape [N, 3].")
        if self.teacher_logits.shape[:2] != (sample_count, 4):
            raise ValueError("teacher_logits must have four prefix rows.")
        if self.teacher_logits.size(2) != self.candidate_items.size(1):
            raise ValueError(
                "teacher_logits and candidate_items union dimensions differ."
            )
        if self.candidate_items.size(1) <= 0:
            raise ValueError("Unified candidate width must be positive.")

    def _validate_prefix_values(self):
        if torch.any(self.sample_ids < 0):
            raise ValueError("sample_ids contains negative IDs.")
        if torch.any(self.target_items <= 0):
            raise ValueError("target_items contains padding or invalid IDs.")
        if torch.any(self.sequence_lengths <= 0):
            raise ValueError("sequence_lengths contains non-positive values.")
        expected_lengths, expected_prefix_mask, expected_transition_mask = (
            _expected_prefix_structure(self.sequence_lengths)
        )
        if not torch.equal(self.prefix_lengths, expected_lengths):
            raise ValueError("Stored four-prefix lengths are incorrect.")
        if not torch.equal(self.prefix_mask, expected_prefix_mask):
            raise ValueError("Stored prefix de-duplication mask is incorrect.")
        if not torch.equal(self.transition_mask, expected_transition_mask):
            raise ValueError("Stored adjacent-transition mask is incorrect.")

    def _validate_metadata(
        self,
        dataset,
        config,
        expected_phase,
        expected_topk,
    ):
        if not isinstance(self.metadata, dict):
            raise TypeError("'metadata' must be a dictionary.")
        if self.metadata.get("phase") != expected_phase:
            raise ValueError(
                f"Expected phase '{expected_phase}', got "
                f"'{self.metadata.get('phase')}'."
            )
        ratios = tuple(
            float(value) for value in self.metadata.get("prefix_ratios", [])
        )
        if ratios != EXPECTED_PREFIX_RATIOS:
            raise ValueError(f"Unexpected prefix ratios: {ratios}")
        if not self.metadata.get("causal_prefix_export", False):
            raise ValueError("Teacher file is not a causal-prefix export.")
        if not self.metadata.get("unified_candidate_space", False):
            raise ValueError("Teacher file does not use a unified candidate space.")
        if not self.metadata.get("teacher_logits_are_raw", False):
            raise ValueError("Stored teacher logits must be raw logits.")
        if not self.metadata.get("native_readout_verified", False):
            raise ValueError("Teacher native readout was not verified at export.")

        file_topk = int(self.metadata.get("topk_per_prefix", -1))
        if file_topk <= 0:
            raise ValueError("metadata.topk_per_prefix must be positive.")
        if expected_topk is not None and file_topk != int(expected_topk):
            raise ValueError(
                f"Expected Top-{expected_topk}, file uses Top-{file_topk}."
            )
        expected_union_width = 4 * file_topk
        if int(self.metadata.get("max_union_size", -1)) != expected_union_width:
            raise ValueError("metadata.max_union_size is incorrect.")
        if self.candidate_items.size(1) != expected_union_width:
            raise ValueError("Stored unified candidate width is incorrect.")

        item_num = int(self.metadata.get("item_num", -1))
        if item_num != int(dataset.item_num):
            raise ValueError("Teacher and student item vocabulary sizes differ.")
        if torch.any(self.target_items >= item_num):
            raise ValueError("target_items exceeds the item vocabulary.")
        expected_hash = self.metadata.get("item_mapping_sha256")
        actual_hash = _item_mapping_sha256(dataset, config["ITEM_ID_FIELD"])
        if not expected_hash or expected_hash != actual_hash:
            raise ValueError(
                "Teacher and student use different internal item-ID mappings."
            )
        file_seed = int(self.metadata.get("seed", -1))
        if file_seed != int(config["teacher_seed"]):
            raise ValueError(
                f"Teacher seed={file_seed}, expected teacher seed="
                f"{config['teacher_seed']}, student seed="
                f"{config['seed']}."
            )
        score_dtype = self.metadata.get("score_dtype")
        expected_dtype = {
            "float16": torch.float16,
            "float32": torch.float32,
        }.get(score_dtype)
        if expected_dtype is None or self.teacher_logits.dtype != expected_dtype:
            raise ValueError("teacher_logits dtype disagrees with metadata.")

    def _validate_candidates_and_logits(self, item_num):
        chunk_size = self.validation_chunk_size
        observed_min = self.candidate_items.size(1)
        observed_max = 0
        observed_sum = 0
        for start in range(0, len(self), chunk_size):
            end = min(start + chunk_size, len(self))
            items = self.candidate_items[start:end]
            logits = self.teacher_logits[start:end]
            candidate_mask = items != 0
            counts = candidate_mask.sum(dim=1)

            if torch.any(items < 0) or torch.any(items >= item_num):
                raise ValueError("candidate_items contains invalid item IDs.")
            if torch.any(counts < self.topk):
                raise ValueError("A candidate union contains fewer than Top-K items.")
            if torch.any(
                candidate_mask[:, 1:] & ~candidate_mask[:, :-1]
            ):
                raise ValueError("Candidate padding must be a contiguous suffix.")

            adjacent_active = candidate_mask[:, 1:] & candidate_mask[:, :-1]
            non_increasing = items[:, 1:] <= items[:, :-1]
            if torch.any(adjacent_active & non_increasing):
                raise ValueError(
                    "Active candidate IDs must be strictly increasing and unique."
                )
            expanded_mask = candidate_mask.unsqueeze(1).expand_as(logits)
            if not torch.isfinite(logits[expanded_mask]).all():
                raise ValueError("Active teacher logits contain NaN or Inf.")
            if torch.any(logits[~expanded_mask] != 0):
                raise ValueError("Padded teacher logits must equal zero.")

            observed_min = min(observed_min, int(counts.min().item()))
            observed_max = max(observed_max, int(counts.max().item()))
            observed_sum += int(counts.sum().item())

        metadata_min = int(self.metadata.get("min_union_size", -1))
        metadata_max = int(self.metadata.get("max_observed_union_size", -1))
        metadata_mean = float(self.metadata.get("mean_union_size", -1.0))
        observed_mean = observed_sum / float(len(self))
        if metadata_min != observed_min or metadata_max != observed_max:
            raise ValueError("Stored union-size range disagrees with metadata.")
        if abs(metadata_mean - observed_mean) > 1e-5:
            raise ValueError("Stored mean union size disagrees with metadata.")

    def _build_lookup(self):
        self._lookup = {}
        duplicate_keys = []
        keys = zip(
            self.sample_ids.tolist(),
            self.sequence_lengths.tolist(),
            self.target_items.tolist(),
        )
        for row, key in enumerate(keys):
            if key in self._lookup:
                duplicate_keys.append(key)
                if len(duplicate_keys) >= 10:
                    break
            else:
                self._lookup[key] = row
        if duplicate_keys:
            raise ValueError(
                "Composite key (session_id, sequence_length, target_item) is "
                f"duplicated: {duplicate_keys}"
            )

    def _find_rows(self, sample_ids, sequence_lengths, target_items):
        keys = list(
            zip(
                sample_ids.tolist(),
                sequence_lengths.tolist(),
                target_items.tolist(),
            )
        )
        rows = torch.tensor(
            [self._lookup.get(key, -1) for key in keys], dtype=torch.long
        )
        missing = rows < 0
        if torch.any(missing):
            indices = torch.nonzero(missing, as_tuple=False).reshape(-1)[:10]
            missing_keys = [keys[int(index)] for index in indices]
            raise KeyError(
                f"Unified teacher rows are missing: {missing_keys}"
            )
        return rows

    def get_batch(
        self,
        sample_ids,
        sequence_lengths,
        target_items,
        device,
    ):
        query_ids = sample_ids.detach().to("cpu", torch.long).reshape(-1)
        query_lengths = sequence_lengths.detach().to(
            "cpu", torch.long
        ).reshape(-1)
        query_targets = target_items.detach().to(
            "cpu", torch.long
        ).reshape(-1)
        if not (
            query_ids.numel()
            == query_lengths.numel()
            == query_targets.numel()
        ):
            raise ValueError("Unified teacher lookup inputs have different sizes.")

        rows = self._find_rows(query_ids, query_lengths, query_targets)
        candidate_items = self.candidate_items[rows]
        candidate_mask = candidate_items != 0
        return (
            self.prefix_lengths[rows].to(device=device, non_blocking=True),
            self.prefix_mask[rows].to(device=device, non_blocking=True),
            self.transition_mask[rows].to(device=device, non_blocking=True),
            candidate_items.to(
                device=device, dtype=torch.long, non_blocking=True
            ),
            candidate_mask.to(device=device, non_blocking=True),
            self.teacher_logits[rows].to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
        )

    @property
    def num_prefixes(self):
        return int(self.prefix_lengths.size(1))

    @property
    def topk(self):
        return int(self.metadata["topk_per_prefix"])

    @property
    def max_union_size(self):
        return int(self.candidate_items.size(1))

    def __len__(self):
        return int(self.sample_ids.numel())
