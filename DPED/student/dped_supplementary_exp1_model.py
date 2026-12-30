"""Matched historical and global candidate pools for the Tmall DPED study."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient import (
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
)
from teacher_prefix_topk_loader import TeacherPrefixTopKStore


TEACHER_TOPK = 100
HISTORY_LIMIT = 199
METHODS = ("global_union", "past_only")
CACHE_CHUNK_SIZE = 2048


def matched_candidate_slots(
    union_items,
    prefix_top_items,
    histories,
    prefix_lengths,
    sample_ids,
    item_num,
    target_count,
    hash_seed,
    mode,
):
    """Return the hashed candidate positions on the existing teacher-logit axis.

    The global pool is the union of the four exact Top-K lists. The historical
    pool uses the same lists up to and including the current prefix. All slots
    index the same cached score row, and -1 marks positions outside the budget.
    """
    batch_size, width = union_items.shape
    if mode not in METHODS or not 0 < target_count <= width:
        raise ValueError("Invalid candidate mode or target count.")
    if np.any(np.diff(np.sort(prefix_top_items, axis=-1), axis=-1) == 0):
        raise ValueError("An original teacher Top-K list contains duplicate items.")

    # The unified cache puts sorted, unique positive IDs before zero padding.
    # Add row offsets so a single searchsorted can look up each row separately.
    base = np.arange(batch_size, dtype=np.int64) * (item_num + 1)
    searchable = base[:, None] + np.where(union_items > 0, union_items, item_num)
    keys = searchable.reshape(-1)
    topk_queries = base[:, None, None] + prefix_top_items
    topk_offsets = np.searchsorted(keys, topk_queries).clip(0, keys.size - 1)
    missing = keys[topk_offsets] != topk_queries
    if np.any(missing):
        row, prefix, slot = np.argwhere(missing)[0]
        raise ValueError(
            "The unified cache is missing an original teacher candidate. "
            f"Sample {sample_ids[row]}, prefix {prefix + 1}, "
            f"item {prefix_top_items[row, prefix, slot]}. "
            "Use prefix and unified caches exported from the same MBHT checkpoint."
        )

    # Capture provenance using original IDs, before any fp16 score ties.
    first_prefix = np.full((batch_size, width), 4, dtype=np.int8)
    row_indices = np.arange(batch_size)[:, None, None]
    source_prefixes = np.arange(4, dtype=np.int8)[None, :, None]
    np.minimum.at(
        first_prefix, (row_indices, topk_offsets % width), source_prefixes
    )

    history_queries = base[:, None] + histories
    history_offsets = np.searchsorted(keys, history_queries).clip(0, keys.size - 1)
    history_matches = (histories != 0) & (keys[history_offsets] == history_queries)
    history_rows, history_positions = np.nonzero(history_matches)
    first_seen = np.full((batch_size, width), histories.shape[1], dtype=np.int32)
    np.minimum.at(
        first_seen,
        (history_rows, history_offsets[history_rows, history_positions] % width),
        history_positions,
    )

    eligible = first_seen[:, None, :] >= prefix_lengths[:, :, None]
    global_pool = eligible & (first_prefix[:, None, :] < 4)
    current_prefix = np.arange(prefix_lengths.shape[1])[None, :, None]
    historical_pool = eligible & (first_prefix[:, None, :] <= current_prefix)
    global_counts = global_pool.sum(axis=-1)
    historical_counts = historical_pool.sum(axis=-1)
    budget = np.minimum(target_count, np.minimum(global_counts, historical_counts))

    modulus = 2147483647
    priority = (
        1103515245 * union_items.astype(np.int64)
        + 12345 * sample_ids.astype(np.int64)[:, None]
        + hash_seed
    ) % modulus
    source = historical_pool if mode == "past_only" else global_pool
    ranks = np.argsort(
        np.where(source, priority[:, None, :], modulus), axis=-1, kind="stable"
    )[..., :target_count]
    keep = np.arange(target_count)[None, None, :] < budget[:, :, None]
    slots = np.where(keep, ranks, -1).astype(np.int16)
    if not np.array_equal((slots >= 0).sum(axis=-1), budget):
        raise RuntimeError("The selected candidates do not match the common budget.")

    # Extra cache entries can arise from Top-K ties across separate exports.
    # Only candidates with recorded provenance enter either experimental pool.
    extras = int(np.count_nonzero((union_items != 0) & (first_prefix == 4)))
    return slots, budget, historical_counts, global_counts, extras


def describe_counts(histogram):
    observations = int(histogram.sum())
    observed_counts = np.flatnonzero(histogram)
    return {
        "observations": observations,
        "mean": float(np.arange(histogram.size) @ histogram / observations),
        "min": int(observed_counts[0]),
        "max": int(observed_counts[-1]),
        "histogram": {str(int(count)): int(histogram[count]) for count in observed_counts},
    }


class Mamba4RecDPEDSupplementaryExp1(
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient
):
    """DPED with one of the two matched-budget auxiliary ranking objectives."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.candidate_space_mode = config["candidate_space_mode"]
        self.hash_seed = int(config["equal_candidate_hash_seed"])
        self.matched_slots, self.candidate_statistics = self._prepare_slots(config, dataset)

    def _prepare_slots(self, config, dataset):
        unified = self.teacher_unified_prefix_store
        final = self.teacher_topk_store
        trajectory = self.teacher_trajectory_store
        # The old prefix loader calls its seed field "seed". Give it the
        # configured teacher seed without altering the student's RNG config.
        prefix = TeacherPrefixTopKStore(
            config["teacher_prefix_topk_path"],
            dataset,
            {"seed": int(config["teacher_seed"]), "ITEM_ID_FIELD": config["ITEM_ID_FIELD"]},
            expected_phase="train",
            expected_topk=TEACHER_TOPK,
        )
        self._check_teacher_checkpoint(config, prefix)

        features = dataset.inter_feat
        lengths = features[config["ITEM_LIST_LENGTH_FIELD"]].detach().cpu().long()
        sample_ids = features[config["USER_ID_FIELD"]].detach().cpu().long()
        targets = features[config["ITEM_ID_FIELD"]].detach().cpu().long()
        histories = features[config["ITEM_ID_FIELD"] + config["LIST_SUFFIX"]]
        behaviors = features[config["BEHAVIOR_SEQ_FIELD"]]
        if len({len(lengths), len(unified), len(final), len(trajectory), len(prefix)}) != 1:
            raise ValueError("Teacher caches and the Tmall training split have different row counts.")
        if histories.shape != behaviors.shape:
            raise ValueError("Tmall item histories and behavior histories have different shapes.")
        if torch.any((lengths <= 0) | (lengths > HISTORY_LIMIT)):
            raise ValueError("The loaded Tmall training histories fall outside the paper's length limit.")

        slots = torch.empty((len(unified), 3, TEACHER_TOPK), dtype=torch.int16)
        visited = torch.zeros(len(unified), dtype=torch.bool)
        histogram_names = ("selected", "history_available", "global_available")
        histograms = {
            name: np.zeros(unified.max_union_size + 1, dtype=np.int64)
            for name in histogram_names
        }
        extra_items = 0
        for start in range(0, len(lengths), CACHE_CHUNK_SIZE):
            chunk = slice(start, start + CACHE_CHUNK_SIZE)
            keys = sample_ids[chunk], lengths[chunk], targets[chunk]
            union_rows = unified._find_rows(*keys)
            local_rows = prefix._find_rows(*keys)
            final_rows = final._find_rows(*keys)
            state_rows = trajectory._find_rows(*keys)
            if torch.any(visited[union_rows]) or union_rows.unique().numel() != union_rows.numel():
                raise ValueError("The Tmall split repeats a teacher-cache sample key.")
            visited[union_rows] = True

            endpoints = unified.prefix_lengths[union_rows]
            current_lengths = endpoints[:, :-1]
            prefix_validity = unified.prefix_mask[union_rows, :-1] & (
                current_lengths < lengths[chunk, None]
            )
            if (
                not torch.equal(endpoints, trajectory.prefix_lengths[state_rows])
                or not torch.equal(current_lengths, prefix.prefix_lengths[local_rows])
                or not torch.equal(prefix_validity, prefix.prefix_mask[local_rows])
            ):
                raise ValueError("Teacher caches disagree about the Tmall auxiliary prefixes.")

            all_top_items = torch.cat(
                (prefix.top_items[local_rows], final.top_items[final_rows].unsqueeze(1)),
                dim=1,
            )
            history = histories[chunk].detach().cpu()
            positions = torch.arange(history.size(1)).unsqueeze(0)
            if not torch.equal(history != 0, positions < lengths[chunk, None]):
                raise ValueError("Tmall history padding disagrees with the recorded sequence lengths.")
            batch_slots, budget, historical, global_count, extras = matched_candidate_slots(
                union_items=unified.candidate_items[union_rows].numpy(),
                prefix_top_items=all_top_items.numpy(),
                histories=history.numpy(),
                prefix_lengths=current_lengths.numpy(),
                sample_ids=keys[0].numpy(),
                item_num=int(dataset.item_num),
                target_count=TEACHER_TOPK,
                hash_seed=self.hash_seed,
                mode=self.candidate_space_mode,
            )
            valid = prefix_validity.numpy()
            batch_slots[~valid] = -1
            slots[union_rows] = torch.from_numpy(batch_slots)
            for name, values in zip(histogram_names, (budget, historical, global_count)):
                histograms[name] += np.bincount(values[valid], minlength=unified.max_union_size + 1)
            extra_items += extras

        selected = histograms["selected"]
        if not bool(visited.all()) or not selected[1:].any():
            raise ValueError("No complete, usable auxiliary training split was found in the caches.")
        statistics = {name: describe_counts(values) for name, values in histograms.items()}
        statistics["no_candidate_prefixes"] = int(selected[0])
        statistics["below_target_prefixes"] = int(selected[:TEACHER_TOPK].sum())
        statistics["cache_only_candidates_excluded"] = extra_items
        return slots, statistics

    def _check_teacher_checkpoint(self, config, prefix):
        reference = self.teacher_unified_prefix_store.metadata
        checkpoint = Path(str(reference["checkpoint"])).name
        if Path(str(prefix.metadata.get("checkpoint", ""))).name != checkpoint:
            raise ValueError("The separate Top-K cache and the unified cache use different MBHT checkpoints.")

        # The parent checks the embedding shape, teacher seed and item mapping.
        # Verify checkpoint identity too when the embedding exporter recorded it.
        embedding = torch.load(str(config["teacher_item_embedding_path"]), map_location="cpu")
        metadata = [
            reference,
            self.teacher_topk_store.metadata,
            self.teacher_trajectory_store.metadata,
            prefix.metadata,
            embedding["metadata"],
        ]
        for source in metadata:
            if source.get("checkpoint") and Path(str(source["checkpoint"])).name != checkpoint:
                raise ValueError("The teacher artifacts identify different MBHT checkpoints.")
        hashes = {source["checkpoint_sha256"] for source in metadata if source.get("checkpoint_sha256")}
        if len(hashes) > 1:
            raise ValueError("The teacher artifacts report different MBHT checkpoint hashes.")
        self.teacher_identity = {
            "seed": int(config["teacher_seed"]),
            "checkpoint": checkpoint,
            "checkpoint_sha256": next(iter(hashes), None),
            "item_mapping_sha256": reference["item_mapping_sha256"],
            "embedding_checkpoint_recorded": bool(embedding["metadata"].get("checkpoint")),
        }

    def _trajectory_losses_from_preloaded_teacher(
        self, item_seq, item_seq_len, sample_ids, pos_items, student_states, trajectory_batch, device
    ):
        prefix_lengths, prefix_mask, teacher_states = trajectory_batch
        projected = self.trajectory_projector(student_states)
        hidden_size = projected.size(-1)
        point_errors = F.mse_loss(
            F.layer_norm(projected, (hidden_size,)),
            F.layer_norm(teacher_states, (hidden_size,)),
            reduction="none",
        ).mean(dim=-1)
        state_mask = prefix_mask & (prefix_lengths < item_seq_len.unsqueeze(1))
        state_mask[:, -1] = True
        state_loss = (point_errors * state_mask).sum() / state_mask.sum().clamp_min(1)

        store = self.teacher_unified_prefix_store
        rows = store._find_rows(sample_ids.cpu().long(), item_seq_len.cpu().long(), pos_items.cpu().long())
        slots = self.matched_slots[rows].long()
        selected = slots >= 0
        safe_slots = slots.clamp_min(0)
        items = store.candidate_items[rows].gather(1, safe_slots.flatten(1)).reshape_as(slots)
        teacher_scores = store.teacher_logits[rows, :-1].gather(2, safe_slots)
        selected = selected.to(device)
        items = items.to(device=device, dtype=torch.long).masked_fill(~selected, 0)
        teacher_scores = teacher_scores.to(device=device, dtype=torch.float32)
        student_scores = torch.einsum("bph,bpkh->bpk", student_states[:, :-1], self.item_embedding(items))

        temperature = self.prefix_distribution_temperature
        # A finite fill keeps empty rows finite. They are excluded by valid_prefix.
        log_teacher = F.log_softmax((teacher_scores / temperature).masked_fill(~selected, -1e9), dim=-1)
        log_student = F.log_softmax((student_scores.float() / temperature).masked_fill(~selected, -1e9), dim=-1)
        per_item_kl = log_teacher.exp() * (log_teacher - log_student)
        valid_prefix = selected.any(dim=-1)
        prefix_loss = per_item_kl.masked_fill(~selected, 0).sum() * temperature**2
        prefix_loss = prefix_loss / valid_prefix.sum().clamp_min(1)
        zero = student_states.new_zeros(())
        return state_loss, prefix_loss, zero, zero, None
