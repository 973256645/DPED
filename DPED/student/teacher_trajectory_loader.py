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


class TeacherTrajectoryStore:
    """CPU-side store for four causal MBHT prefix states per sample."""

    REQUIRED_KEYS = {
        "sample_ids",
        "target_items",
        "sequence_lengths",
        "prefix_lengths",
        "prefix_mask",
        "trajectory_states",
        "metadata",
    }

    def __init__(self, file_path, dataset, config, expected_phase="train"):
        self.file_path = Path(file_path)
        if not self.file_path.is_file():
            raise FileNotFoundError(
                f"Teacher trajectory file does not exist: {self.file_path}"
            )

        payload = torch.load(str(self.file_path), map_location="cpu")
        if not isinstance(payload, dict):
            raise TypeError("Teacher trajectory file must contain a dictionary.")
        missing = self.REQUIRED_KEYS.difference(payload.keys())
        if missing:
            raise KeyError(
                f"Teacher trajectory file is missing keys: {sorted(missing)}"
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
        self.trajectory_states = self._states(payload["trajectory_states"])
        self.metadata = payload["metadata"]

        self._validate_shapes()
        self._validate_values()
        self._validate_metadata(dataset, config, expected_phase)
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
    def _states(value):
        if not torch.is_tensor(value) or value.dim() != 3:
            raise ValueError(
                "'trajectory_states' must be a tensor with shape [N, P, H]."
            )
        if not value.is_floating_point():
            raise TypeError("'trajectory_states' must be floating point.")
        return value.detach().to(device="cpu").contiguous()

    def _validate_shapes(self):
        sample_count = self.sample_ids.numel()
        for name, tensor in (
            ("target_items", self.target_items),
            ("sequence_lengths", self.sequence_lengths),
            ("prefix_lengths", self.prefix_lengths),
            ("prefix_mask", self.prefix_mask),
            ("trajectory_states", self.trajectory_states),
        ):
            if tensor.size(0) != sample_count:
                raise ValueError(
                    f"'{name}' has {tensor.size(0)} samples, expected {sample_count}."
                )

        if sample_count == 0:
            raise ValueError("Teacher trajectory file cannot be empty.")
        if self.prefix_lengths.shape != self.prefix_mask.shape:
            raise ValueError("prefix_lengths and prefix_mask shapes differ.")
        if self.trajectory_states.shape[:2] != self.prefix_lengths.shape:
            raise ValueError(
                "trajectory_states [N, P] axes do not match prefix_lengths."
            )
        if self.prefix_lengths.size(1) != 4:
            raise ValueError("Exactly four prefix positions are required.")
        if self.trajectory_states.size(2) <= 0:
            raise ValueError("Teacher hidden size must be positive.")

    def _validate_values(self):
        if torch.any(self.sample_ids < 0):
            raise ValueError("sample_ids contains negative IDs.")
        if torch.any(self.target_items <= 0):
            raise ValueError("target_items contains padding or invalid IDs.")
        if torch.any(self.sequence_lengths <= 0):
            raise ValueError("sequence_lengths contains non-positive values.")
        if torch.any(self.prefix_lengths <= 0):
            raise ValueError("prefix_lengths contains non-positive values.")
        if torch.any(self.prefix_lengths[:, 1:] < self.prefix_lengths[:, :-1]):
            raise ValueError("prefix_lengths must be non-decreasing.")
        if not torch.equal(
            self.prefix_lengths[:, -1], self.sequence_lengths
        ):
            raise ValueError("The fourth prefix must equal the full sequence length.")
        if torch.any(self.prefix_lengths > self.sequence_lengths.unsqueeze(1)):
            raise ValueError("A prefix exceeds its full sequence length.")
        expected_mask = torch.ones_like(self.prefix_mask)
        expected_mask[:, 1:] = (
            self.prefix_lengths[:, 1:] != self.prefix_lengths[:, :-1]
        )
        if not torch.equal(self.prefix_mask, expected_mask):
            raise ValueError("prefix_mask does not de-duplicate short prefixes.")
        if not torch.isfinite(self.trajectory_states).all():
            raise ValueError("trajectory_states contains NaN or Inf.")

    def _validate_metadata(self, dataset, config, expected_phase):
        if not isinstance(self.metadata, dict):
            raise TypeError("'metadata' must be a dictionary.")
        if self.metadata.get("phase") != expected_phase:
            raise ValueError(
                f"Expected phase '{expected_phase}', got "
                f"'{self.metadata.get('phase')}'."
            )
        ratios = tuple(float(x) for x in self.metadata.get("prefix_ratios", []))
        if ratios != EXPECTED_PREFIX_RATIOS:
            raise ValueError(f"Unexpected prefix ratios: {ratios}")
        if not self.metadata.get("causal_prefix_export", False):
            raise ValueError("Teacher file is not marked as causal prefix export.")
        if int(self.metadata.get("hidden_size", -1)) != self.hidden_size:
            raise ValueError("metadata.hidden_size does not match stored states.")
        if int(self.metadata.get("item_num", -1)) != int(dataset.item_num):
            raise ValueError("Teacher and student item vocabulary sizes differ.")
        expected_hash = self.metadata.get("item_mapping_sha256")
        actual_hash = _item_mapping_sha256(dataset, config["ITEM_ID_FIELD"])
        if not expected_hash or expected_hash != actual_hash:
            raise ValueError(
                "Teacher and student use different internal item-ID mappings."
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

    @property
    def hidden_size(self):
        return int(self.trajectory_states.size(2))

    @property
    def num_prefixes(self):
        return int(self.prefix_lengths.size(1))

    def __len__(self):
        return int(self.sample_ids.numel())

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
            raise KeyError(f"Teacher trajectory rows are missing: {missing_keys}")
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
        query_targets = target_items.detach().to("cpu", torch.long).reshape(-1)
        if not (
            query_ids.numel()
            == query_lengths.numel()
            == query_targets.numel()
        ):
            raise ValueError("Trajectory lookup inputs have different sizes.")

        rows = self._find_rows(query_ids, query_lengths, query_targets)
        return (
            self.prefix_lengths[rows].to(device=device, non_blocking=True),
            self.prefix_mask[rows].to(device=device, non_blocking=True),
            self.trajectory_states[rows].to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
        )
