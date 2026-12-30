"""Export MBHT four-prefix unified Top-K logits for the fixed test split.

This is the test-split counterpart of the training-cache exporter.  It loads
an existing MBHT checkpoint and never trains.  The output is compatible with
``TeacherUnifiedPrefixTopKStoreSharedTeacher(expected_phase="test")`` and the
adjacent-prefix ranking-change consistency evaluator.
"""

import argparse
from filecmp import cmp as files_equal
import hashlib
from logging import getLogger
from pathlib import Path
from shutil import copyfile

import torch

from recbole.config import Config
from recbole.data import create_dataset
from recbole.data.utils import get_dataloader
from recbole.utils import get_model, init_logger, init_seed


TAOBAO_DATASET = "tmall_beh"
PHASE = "test"
PREFIX_RATIOS = (0.25, 0.50, 0.75, 1.00)
EXPECTED_HEADER = (
    "session_id:token\titem_id_list:token_seq\t"
    "item_type_list:token_seq\titem_id:token"
)


def get_args():
    parser = argparse.ArgumentParser(
        description=(
            "Export MBHT unified four-prefix Top-K logits for the fixed "
            "Tmall test split without training."
        )
    )
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Default: teacher_unified_prefix_logits/"
            "MBHT_unified_prefix_top100_trajectory_"
            "tmall_beh_test_seedSEED.pt"
        ),
    )
    parser.add_argument(
        "--score_dtype",
        choices=("float16", "float32"),
        default="float16",
    )
    return parser.parse_args()


def ensure_taobao_benchmark_files(logger):
    data_dir = Path("dataset") / TAOBAO_DATASET
    missing_files = []
    for phase in ("train", "valid", "test"):
        target = data_dir / f"{TAOBAO_DATASET}.{phase}.inter"
        source = data_dir / f"mbht_taobao.{phase}.inter"
        if not target.exists() and source.exists():
            copyfile(source, target)
            logger.info(f"Copied {source} to {target}")
        elif (
            target.exists()
            and source.exists()
            and not files_equal(target, source, shallow=False)
        ):
            raise ValueError(
                f"{target} differs from {source}; use the fixed P3/P8 split."
            )
        if not target.exists():
            missing_files.append(str(target))

    if missing_files:
        raise FileNotFoundError(
            "Missing Taobao benchmark files: " + ", ".join(missing_files)
        )

    for phase in ("train", "valid", "test"):
        filename = data_dir / f"{TAOBAO_DATASET}.{phase}.inter"
        with filename.open("r", encoding="utf-8") as file:
            header = file.readline().rstrip("\r\n")
        if header != EXPECTED_HEADER:
            raise ValueError(f"Unexpected header in {filename}: {header!r}")


def get_item_mapping_sha256(dataset, item_field):
    tokens = dataset.field2id_token[item_field]
    serialized = "\n".join(map(str, tokens)).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def verify_split_mappings(train_dataset, test_dataset, item_field):
    if int(train_dataset.item_num) != int(test_dataset.item_num):
        raise ValueError("Train and test item-vocabulary sizes differ.")
    train_hash = get_item_mapping_sha256(train_dataset, item_field)
    test_hash = get_item_mapping_sha256(test_dataset, item_field)
    if train_hash != test_hash:
        raise ValueError("Train and test internal item-ID mappings differ.")


def four_prefix_lengths(sequence_lengths):
    """Return 25/50/75/100% causal positions and de-duplication masks."""
    if sequence_lengths.dim() != 1:
        raise ValueError("sequence_lengths must have shape [B].")
    if torch.any(sequence_lengths <= 0):
        raise ValueError("Every sequence must contain at least one item.")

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
    prefix_mask[:, 1:] = prefix_lengths[:, 1:] != prefix_lengths[:, :-1]
    transition_mask = prefix_lengths[:, 1:] > prefix_lengths[:, :-1]
    return prefix_lengths, prefix_mask, transition_mask


def truncate_batch(item_seq, behavior_seq, prefix_lengths):
    positions = torch.arange(
        item_seq.size(1), device=item_seq.device
    ).unsqueeze(0)
    keep = positions < prefix_lengths.unsqueeze(1)
    return (
        item_seq.masked_fill(~keep, 0),
        behavior_seq.masked_fill(~keep, 0),
    )


def checkpoint_config_value(checkpoint, name):
    checkpoint_config = checkpoint.get("config")
    if checkpoint_config is None:
        return None
    try:
        return checkpoint_config[name]
    except (KeyError, TypeError):
        return None


def load_checkpoint(model, checkpoint_path, expected_seed):
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError("The checkpoint must contain a dictionary.")
    stored_seed = checkpoint_config_value(checkpoint, "seed")
    if stored_seed is not None and int(stored_seed) != int(expected_seed):
        raise ValueError(
            f"Teacher checkpoint seed={stored_seed}, requested seed="
            f"{expected_seed}."
        )
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=True)


def extract_prefix_state(
    model,
    prefix_items,
    prefix_behaviors,
    prefix_lengths,
):
    reconstructed_items, reconstructed_behaviors = model.reconstruct_test_data(
        prefix_items,
        prefix_lengths,
        prefix_behaviors,
    )
    sequence_states = model.forward(
        reconstructed_items,
        reconstructed_behaviors,
    )
    return model.gather_indexes(sequence_states, prefix_lengths)


def mask_padding_and_history(scores, prefix_items):
    scores[:, 0] = -float("inf")
    row_indices = torch.arange(
        prefix_items.size(0), device=prefix_items.device
    ).unsqueeze(1).expand_as(prefix_items)
    valid_history = prefix_items != 0
    scores[
        row_indices[valid_history],
        prefix_items[valid_history],
    ] = -float("inf")


def build_sorted_candidate_union(prefix_top_items):
    """Vectorized per-row union padded to P*K with item ID 0."""
    if prefix_top_items.dim() != 3:
        raise ValueError("prefix_top_items must have shape [B, P, K].")
    batch_size = prefix_top_items.size(0)
    flattened = prefix_top_items.reshape(batch_size, -1)
    sorted_items = torch.sort(flattened, dim=1).values
    is_new = torch.ones_like(sorted_items, dtype=torch.bool)
    is_new[:, 1:] = sorted_items[:, 1:] != sorted_items[:, :-1]
    destinations = torch.cumsum(is_new.to(torch.long), dim=1) - 1

    candidate_items = torch.zeros_like(sorted_items)
    candidate_items.scatter_(1, destinations, sorted_items)
    union_sizes = is_new.sum(dim=1)
    candidate_mask = torch.arange(
        candidate_items.size(1), device=candidate_items.device
    ).unsqueeze(0) < union_sizes.unsqueeze(1)
    candidate_items = candidate_items.masked_fill(~candidate_mask, 0)
    return candidate_items, candidate_mask, union_sizes


def full_target_by_row(batch_size, positive_u, positive_i):
    positive_u = positive_u.detach().to("cpu", torch.long).reshape(-1)
    positive_i = positive_i.detach().to("cpu", torch.long).reshape(-1)
    if positive_u.numel() != batch_size or positive_i.numel() != batch_size:
        raise ValueError(
            "Test export requires exactly one positive target per test row."
        )
    sorted_rows = torch.sort(positive_u).values
    if not torch.equal(sorted_rows, torch.arange(batch_size)):
        raise ValueError("positive_u is not a permutation of batch rows.")
    targets = torch.empty(batch_size, dtype=torch.long)
    targets.scatter_(0, positive_u, positive_i)
    if torch.any(targets <= 0):
        raise ValueError("A test target uses padding item zero.")
    return targets


def unpack_test_batch(batch, item_field):
    """Return Interaction and row-aligned positives from an eval batch."""
    if isinstance(batch, (tuple, list)):
        if len(batch) != 4:
            raise TypeError(
                "Expected FullSortEvalDataLoader batches with four entries."
            )
        interaction, _, positive_u, positive_i = batch
        targets = full_target_by_row(
            batch_size=len(interaction),
            positive_u=positive_u,
            positive_i=positive_i,
        )
        if item_field in interaction.interaction:
            interaction_targets = (
                interaction[item_field].detach().cpu().to(torch.long)
            )
            if not torch.equal(interaction_targets, targets):
                raise ValueError(
                    "Interaction targets disagree with full-sort positives."
                )
        return interaction, targets

    interaction = batch
    if item_field not in interaction.interaction:
        raise KeyError(f"Test interaction has no target field {item_field!r}.")
    targets = interaction[item_field].detach().cpu().to(torch.long)
    return interaction, targets


def validate_native_readout_once(model, interaction, full_state, item_num):
    """Verify that state-dot-item logits equal native MBHT prediction."""
    native_scores = model.full_sort_predict(interaction).view(-1, item_num)
    manual_scores = torch.matmul(
        full_state,
        model.item_embedding.weight[:item_num].transpose(0, 1),
    )
    if native_scores.shape != manual_scores.shape:
        raise RuntimeError("Manual and native MBHT score shapes differ.")
    if not torch.allclose(
        native_scores,
        manual_scores,
        rtol=1e-4,
        atol=1e-5,
    ):
        max_error = (native_scores - manual_scores).abs().max().item()
        raise RuntimeError(
            "MBHT readout validation failed; maximum absolute error is "
            f"{max_error:.6g}."
        )


def validate_unique_keys(sample_ids, sequence_lengths, targets):
    keys = list(
        zip(
            sample_ids.tolist(),
            sequence_lengths.tolist(),
            targets.tolist(),
        )
    )
    if len(keys) != len(set(keys)):
        raise ValueError(
            "Composite key (session_id, sequence_length, target_item) is "
            "duplicated in the test export."
        )


def export_unified_prefix_logits(
    model,
    data_loader,
    dataset,
    config,
    checkpoint_path,
    output_path,
    requested_topk,
    score_dtype,
):
    if requested_topk <= 0:
        raise ValueError("topk must be positive.")
    if not hasattr(model, "item_embedding"):
        raise AttributeError("MBHT must expose item_embedding for logit export.")

    model.eval()
    device = next(model.parameters()).device
    item_field = config["ITEM_ID_FIELD"]
    item_seq_field = item_field + config["LIST_SUFFIX"]
    behavior_seq_field = "item_type_list"
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    sample_id_field = config["USER_ID_FIELD"]
    item_num = int(dataset.item_num)
    if model.item_embedding.weight.size(0) < item_num:
        raise ValueError("MBHT item embedding is smaller than the vocabulary.")
    effective_topk = min(int(requested_topk), item_num - 1)
    prefix_count = len(PREFIX_RATIOS)
    max_union_size = prefix_count * effective_topk
    stored_score_dtype = (
        torch.float16 if score_dtype == "float16" else torch.float32
    )

    sample_count = len(dataset)
    sample_ids_store = torch.empty(sample_count, dtype=torch.long)
    targets_store = torch.empty(sample_count, dtype=torch.long)
    sequence_lengths_store = torch.empty(sample_count, dtype=torch.long)
    prefix_lengths_store = torch.empty(
        (sample_count, prefix_count), dtype=torch.long
    )
    prefix_mask_store = torch.empty(
        (sample_count, prefix_count), dtype=torch.bool
    )
    transition_mask_store = torch.empty(
        (sample_count, prefix_count - 1), dtype=torch.bool
    )
    candidate_items_store = torch.empty(
        (sample_count, max_union_size), dtype=torch.int32
    )
    teacher_logits_store = torch.empty(
        (sample_count, prefix_count, max_union_size),
        dtype=stored_score_dtype,
    )

    cursor = 0
    readout_verified = False
    observed_union_size_sum = 0
    observed_union_size_min = max_union_size
    observed_union_size_max = 0

    with torch.no_grad():
        for batch in data_loader:
            interaction, targets = unpack_test_batch(batch, item_field)
            sample_ids = interaction[sample_id_field].detach().cpu().long()
            if length_field in interaction.interaction:
                sequence_lengths = interaction[length_field]
            else:
                sequence_lengths = (interaction[item_seq_field] != 0).sum(-1)
            sequence_lengths_cpu = sequence_lengths.detach().cpu().long()

            interaction = interaction.to(device)
            item_seq = interaction[item_seq_field]
            behavior_seq = interaction[behavior_seq_field]
            sequence_lengths_device = sequence_lengths.to(device)
            prefix_lengths, prefix_mask, transition_mask = four_prefix_lengths(
                sequence_lengths_device
            )

            prefix_states = []
            prefix_histories = []
            for prefix_index in range(prefix_count):
                current_lengths = prefix_lengths[:, prefix_index]
                prefix_items, prefix_behaviors = truncate_batch(
                    item_seq,
                    behavior_seq,
                    current_lengths,
                )
                prefix_states.append(
                    extract_prefix_state(
                        model,
                        prefix_items,
                        prefix_behaviors,
                        current_lengths,
                    )
                )
                prefix_histories.append(prefix_items)
            prefix_states = torch.stack(prefix_states, dim=1)

            if not readout_verified:
                validate_native_readout_once(
                    model=model,
                    interaction=interaction,
                    full_state=prefix_states[:, -1],
                    item_num=item_num,
                )
                readout_verified = True

            prefix_top_items = []
            for prefix_index in range(prefix_count):
                scores = torch.matmul(
                    prefix_states[:, prefix_index],
                    model.item_embedding.weight[:item_num].transpose(0, 1),
                )
                mask_padding_and_history(
                    scores,
                    prefix_histories[prefix_index],
                )
                top_scores, top_items = torch.topk(
                    scores,
                    k=effective_topk,
                    dim=-1,
                    largest=True,
                    sorted=True,
                )
                if not torch.isfinite(top_scores).all():
                    raise RuntimeError(
                        "A prefix has fewer valid candidates than requested "
                        "Top-K."
                    )
                prefix_top_items.append(top_items)
            prefix_top_items = torch.stack(prefix_top_items, dim=1)

            candidate_items, candidate_mask, union_sizes = (
                build_sorted_candidate_union(prefix_top_items)
            )
            candidate_embeddings = model.item_embedding(candidate_items)
            teacher_logits = torch.einsum(
                "bph,buh->bpu",
                prefix_states,
                candidate_embeddings,
            )
            teacher_logits = teacher_logits.masked_fill(
                ~candidate_mask.unsqueeze(1),
                0.0,
            )
            active_logit_mask = candidate_mask.unsqueeze(1).expand_as(
                teacher_logits
            )
            if not torch.isfinite(teacher_logits[active_logit_mask]).all():
                raise RuntimeError("Unified teacher logits contain NaN or Inf.")

            batch_size = sample_ids.numel()
            end = cursor + batch_size
            if end > sample_count:
                raise RuntimeError("Exporter produced more rows than test data.")
            sample_ids_store[cursor:end] = sample_ids
            targets_store[cursor:end] = targets
            sequence_lengths_store[cursor:end] = sequence_lengths_cpu
            prefix_lengths_store[cursor:end] = prefix_lengths.cpu()
            prefix_mask_store[cursor:end] = prefix_mask.cpu()
            transition_mask_store[cursor:end] = transition_mask.cpu()
            candidate_items_store[cursor:end] = candidate_items.to(
                device="cpu", dtype=torch.int32
            )
            stored_teacher_logits = teacher_logits.to(
                device="cpu", dtype=stored_score_dtype
            )
            if not torch.isfinite(stored_teacher_logits).all():
                raise RuntimeError(
                    "Teacher logits overflowed in the selected storage dtype."
                )
            teacher_logits_store[cursor:end] = stored_teacher_logits
            cursor = end

            union_sizes_cpu = union_sizes.cpu()
            observed_union_size_sum += int(union_sizes_cpu.sum().item())
            observed_union_size_min = min(
                observed_union_size_min,
                int(union_sizes_cpu.min().item()),
            )
            observed_union_size_max = max(
                observed_union_size_max,
                int(union_sizes_cpu.max().item()),
            )

    if cursor != sample_count:
        raise RuntimeError(
            f"Exporter wrote {cursor} rows, expected {sample_count}."
        )
    validate_unique_keys(
        sample_ids_store,
        sequence_lengths_store,
        targets_store,
    )
    mean_union_size = observed_union_size_sum / float(sample_count)

    payload = {
        "sample_ids": sample_ids_store,
        "target_items": targets_store,
        "sequence_lengths": sequence_lengths_store,
        "prefix_lengths": prefix_lengths_store,
        "prefix_mask": prefix_mask_store,
        "transition_mask": transition_mask_store,
        "candidate_items": candidate_items_store,
        "teacher_logits": teacher_logits_store,
        "metadata": {
            "teacher": config["model"],
            "dataset": config["dataset"],
            "phase": PHASE,
            "seed": int(config["seed"]),
            "prefix_ratios": list(PREFIX_RATIOS),
            "num_prefixes": prefix_count,
            "topk_per_prefix": effective_topk,
            "requested_topk": int(requested_topk),
            "max_union_size": max_union_size,
            "mean_union_size": mean_union_size,
            "min_union_size": observed_union_size_min,
            "max_observed_union_size": observed_union_size_max,
            "item_num": item_num,
            "checkpoint": str(checkpoint_path),
            "item_mapping_sha256": get_item_mapping_sha256(
                dataset, item_field
            ),
            "causal_prefix_export": True,
            "unified_candidate_space": True,
            "candidate_construction": (
                "union_of_history_masked_topk_from_four_prefixes"
            ),
            "prefix_definition": "ceil(L/4),ceil(L/2),ceil(3L/4),L",
            "short_sequence_duplicates_masked": True,
            "transition_mask_stored": True,
            "candidate_padding_item_id": 0,
            "candidate_items_sorted": True,
            "candidate_mask_definition": "candidate_items != 0",
            "teacher_logits_are_raw": True,
            "teacher_logit_definition": (
                "MBHT prefix state dot item embedding on unified candidates"
            ),
            "topk_selection_padding_masked": True,
            "topk_selection_prefix_history_masked": True,
            "item_id_dtype": "int32",
            "score_dtype": score_dtype,
            "native_readout_verified": readout_verified,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(output_path))
    print(f"Saved unified four-prefix test logits: {output_path}")
    print(f"metadata.phase: {payload['metadata']['phase']}")
    print(f"sample_ids shape: {tuple(payload['sample_ids'].shape)}")
    print(f"candidate_items shape: {tuple(payload['candidate_items'].shape)}")
    print(f"teacher_logits shape: {tuple(payload['teacher_logits'].shape)}")
    print(
        "union size min/mean/max: "
        f"{observed_union_size_min}/{mean_union_size:.2f}/"
        f"{observed_union_size_max}"
    )
    print(f"candidate_items dtype: {payload['candidate_items'].dtype}")
    print(f"teacher_logits dtype: {payload['teacher_logits'].dtype}")


def main():
    args = get_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    output_path = (
        Path(args.output)
        if args.output is not None
        else Path("teacher_unified_prefix_logits")
        / (
            f"MBHT_unified_prefix_top{args.topk}_trajectory_"
            f"{TAOBAO_DATASET}_test_seed{args.seed}.pt"
        )
    )

    config = Config(
        model="MBHT",
        dataset=TAOBAO_DATASET,
        config_file_list=["MBHT.yaml"],
        config_dict={"gpu_id": args.gpu_id, "seed": args.seed},
    )
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config, log_root="log")
    logger = getLogger()
    ensure_taobao_benchmark_files(logger)

    dataset = create_dataset(config)
    built_datasets = dataset.build()
    if len(built_datasets) != 3:
        raise RuntimeError("Expected fixed train/valid/test benchmark splits.")
    train_dataset, _, test_dataset = built_datasets
    verify_split_mappings(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        item_field=config["ITEM_ID_FIELD"],
    )
    test_data = get_dataloader(config, "test")(
        config,
        test_dataset,
        None,
        shuffle=False,
    )

    model = get_model(config["model"])(config, train_dataset)
    load_checkpoint(model, checkpoint_path, expected_seed=args.seed)
    model = model.to(config["device"])
    logger.info(f"Loaded MBHT checkpoint: {checkpoint_path}")

    export_unified_prefix_logits(
        model=model,
        data_loader=test_data,
        dataset=test_dataset,
        config=config,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        requested_topk=args.topk,
        score_dtype=args.score_dtype,
    )


if __name__ == "__main__":
    main()
