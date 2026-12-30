import hashlib
from pathlib import Path

import torch


EXPECTED_AUXILIARY_PREFIX_RATIOS = (0.25, 0.50, 0.75)


def _item_mapping_sha256(dataset, item_field):
    try:
        tokens = dataset.field2id_token[item_field]
    except (AttributeError, KeyError) as error:
        raise ValueError(
            f"Cannot read item mapping for field '{item_field}' from dataset."
        ) from error
    serialized = "\n".join(map(str, tokens)).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _expected_auxiliary_prefixes(sequence_lengths):
    lengths = sequence_lengths.to(dtype=torch.long)
    prefix_lengths = torch.stack(
        (
            (lengths + 3) // 4,
            (lengths + 1) // 2,
            (3 * lengths + 3) // 4,
        ),
        dim=1,
    )
    prefix_mask = torch.ones_like(prefix_lengths, dtype=torch.bool)
    prefix_mask[:, 1:] = (
        prefix_lengths[:, 1:] != prefix_lengths[:, :-1]
    )
    prefix_mask &= prefix_lengths < lengths.unsqueeze(1)
    return prefix_lengths, prefix_mask


class TeacherPrefixTopKStore:
    """CPU store for MBHT Top-K predictions at 25/50/75% prefixes."""

    REQUIRED_KEYS = {
        "sample_ids",
        "target_items",
        "sequence_lengths",
        "prefix_lengths",
        "prefix_mask",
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
                f"Teacher prefix Top-K file does not exist: {self.file_path}"
            )

        payload = torch.load(str(self.file_path), map_location="cpu")
        if not isinstance(payload, dict):
            raise TypeError("Teacher prefix Top-K file must contain a dictionary.")
        missing = self.REQUIRED_KEYS.difference(payload.keys())
        if missing:
            raise KeyError(
                f"Teacher prefix Top-K file is missing keys: {sorted(missing)}"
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
        self.top_items = self._tensor3(
            payload["top_items"], "top_items", torch.int32
        )
        self.top_scores = self._float_tensor3(
            payload["top_scores"], "top_scores"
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
        self._build_lookup()

    @staticmethod
    def _vector(value, name):
        if not torch.is_tensor(value) or value.dim() != 1:
            raise ValueError(f"'{name}' must be a tensor with shape [N].")
        return value.detach().to(device="cpu", dtype=torch.long).contiguous()

    @staticmethod
    def _matrix(value, name, dtype):
        if not torch.is_tensor(value) or value.dim() != 2:
            raise ValueError(f"'{name}' must be a tensor with shape [N, P].")
        return value.detach().to(device="cpu", dtype=dtype).contiguous()

    @staticmethod
    def _tensor3(value, name, dtype):
        if not torch.is_tensor(value) or value.dim() != 3:
            raise ValueError(f"'{name}' must be a tensor with shape [N, P, K].")
        return value.detach().to(device="cpu", dtype=dtype).contiguous()

    @staticmethod
    def _float_tensor3(value, name):
        if not torch.is_tensor(value) or value.dim() != 3:
            raise ValueError(f"'{name}' must be a tensor with shape [N, P, K].")
        if not value.is_floating_point():
            raise TypeError(f"'{name}' must be floating point.")
        # Preserve float16 on CPU to avoid doubling the resident teacher store.
        # Individual batches are converted to float32 in get_batch().
        return value.detach().to(device="cpu").contiguous()

    def _validate_shapes(self):
        sample_count = self.sample_ids.numel()
        if sample_count == 0:
            raise ValueError("Teacher prefix Top-K file cannot be empty.")
        for name, tensor in (
            ("target_items", self.target_items),
            ("sequence_lengths", self.sequence_lengths),
            ("prefix_lengths", self.prefix_lengths),
            ("prefix_mask", self.prefix_mask),
            ("top_items", self.top_items),
            ("top_scores", self.top_scores),
        ):
            if tensor.size(0) != sample_count:
                raise ValueError(
                    f"'{name}' has {tensor.size(0)} rows; expected {sample_count}."
                )
        if self.prefix_lengths.shape != self.prefix_mask.shape:
            raise ValueError("prefix_lengths and prefix_mask shapes differ.")
        if self.prefix_lengths.size(1) != 3:
            raise ValueError("Exactly three auxiliary prefixes are required.")
        if self.top_items.shape != self.top_scores.shape:
            raise ValueError("top_items and top_scores shapes differ.")
        if self.top_items.shape[:2] != self.prefix_lengths.shape:
            raise ValueError("Top-K [N, P] axes do not match prefix_lengths.")
        if self.top_items.size(2) <= 0:
            raise ValueError("Top-K candidate count must be positive.")

    def _validate_values(self):
        if torch.any(self.sample_ids < 0):
            raise ValueError("sample_ids contains negative IDs.")
        if torch.any(self.target_items <= 0):
            raise ValueError("target_items contains padding or invalid IDs.")
        if torch.any(self.sequence_lengths <= 0):
            raise ValueError("sequence_lengths contains non-positive values.")
        expected_lengths, expected_mask = _expected_auxiliary_prefixes(
            self.sequence_lengths
        )
        if not torch.equal(self.prefix_lengths, expected_lengths):
            raise ValueError("Stored auxiliary prefix lengths are incorrect.")
        if not torch.equal(self.prefix_mask, expected_mask):
            raise ValueError(
                "prefix_mask does not de-duplicate or exclude full prefixes."
            )
        if torch.any(self.top_items <= 0):
            raise ValueError("top_items contains padding or invalid item IDs.")
        if not torch.isfinite(self.top_scores).all():
            raise ValueError("top_scores contains NaN or Inf.")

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
        if ratios != EXPECTED_AUXILIARY_PREFIX_RATIOS:
            raise ValueError(f"Unexpected auxiliary prefix ratios: {ratios}")
        if self.metadata.get("final_prefix_source") != (
            "existing_final_topk_store"
        ):
            raise ValueError("The 100% prefix is not marked as externally supplied.")
        if not self.metadata.get("full_sequence_auxiliary_prefix_masked", False):
            raise ValueError("Full-sequence auxiliary prefixes were not masked.")
        if not self.metadata.get("causal_prefix_export", False):
            raise ValueError("Teacher file is not a causal prefix export.")

        file_topk = int(self.metadata.get("topk", -1))
        if file_topk != self.topk:
            raise ValueError("metadata.topk does not match stored tensors.")
        if expected_topk is not None and file_topk != int(expected_topk):
            raise ValueError(
                f"Expected Top-{expected_topk}, file contains Top-{file_topk}."
            )
        item_num = int(self.metadata.get("item_num", -1))
        if item_num != int(dataset.item_num):
            raise ValueError("Teacher and student item vocabulary sizes differ.")
        if torch.any(self.target_items >= item_num):
            raise ValueError("target_items exceeds the item vocabulary.")
        if torch.any(self.top_items.to(torch.long) >= item_num):
            raise ValueError("top_items exceeds the item vocabulary.")

        expected_hash = self.metadata.get("item_mapping_sha256")
        actual_hash = _item_mapping_sha256(dataset, config["ITEM_ID_FIELD"])
        if not expected_hash or expected_hash != actual_hash:
            raise ValueError(
                "Teacher and student use different internal item-ID mappings."
            )
        file_seed = int(self.metadata.get("seed", -1))
        if file_seed != int(config["seed"]):
            raise ValueError(
                f"Teacher prefix seed={file_seed}, student seed={config['seed']}."
            )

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
                f"Teacher prefix Top-K rows are missing: {missing_keys}"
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
            raise ValueError("Prefix Top-K lookup inputs have different sizes.")

        rows = self._find_rows(query_ids, query_lengths, query_targets)
        return (
            self.prefix_lengths[rows].to(device=device, non_blocking=True),
            self.prefix_mask[rows].to(device=device, non_blocking=True),
            self.top_items[rows].to(
                device=device, dtype=torch.long, non_blocking=True
            ),
            self.top_scores[rows].to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
        )

    @property
    def num_prefixes(self):
        return int(self.prefix_lengths.size(1))

    @property
    def topk(self):
        return int(self.top_items.size(2))

    def __len__(self):
        return int(self.sample_ids.numel())
