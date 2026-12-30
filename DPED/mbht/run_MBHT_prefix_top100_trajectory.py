import argparse
from filecmp import cmp as files_equal
import hashlib
from logging import getLogger
from pathlib import Path
from shutil import copyfile

import torch

from recbole.config import Config
from recbole.data import create_dataset
from recbole.data.interaction import Interaction
from recbole.data.utils import get_dataloader
from recbole.utils import get_model, init_logger, init_seed


TAOBAO_DATASET = "tmall_beh"
PHASE = "train"
AUXILIARY_PREFIX_RATIOS = (0.25, 0.50, 0.75)
EXPECTED_HEADER = (
    "session_id:token\titem_id_list:token_seq\t"
    "item_type_list:token_seq\titem_id:token"
)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Default: teacher_prefix_logits/"
            "MBHT_prefix_top100_trajectory_tmall_beh_train_seedSEED.pt"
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


def auxiliary_prefix_lengths(sequence_lengths):
    """Return 25/50/75% lengths and masks excluding the 100% endpoint."""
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
        ),
        dim=1,
    )
    prefix_mask = torch.ones_like(prefix_lengths, dtype=torch.bool)
    prefix_mask[:, 1:] = (
        prefix_lengths[:, 1:] != prefix_lengths[:, :-1]
    )

    # A short-sequence prefix can already equal 100%. That prediction is
    # handled by the existing final Top-K KD and must not be counted twice.
    prefix_mask &= prefix_lengths < lengths.unsqueeze(1)
    return prefix_lengths, prefix_mask


def truncate_batch(item_seq, behavior_seq, prefix_lengths):
    positions = torch.arange(
        item_seq.size(1), device=item_seq.device
    ).unsqueeze(0)
    keep = positions < prefix_lengths.unsqueeze(1)
    return (
        item_seq.masked_fill(~keep, 0),
        behavior_seq.masked_fill(~keep, 0),
    )


def build_prefix_interaction(
    interaction,
    item_seq_field,
    behavior_seq_field,
    length_field,
    prefix_items,
    prefix_behaviors,
    prefix_lengths,
):
    values = dict(interaction.interaction)
    values[item_seq_field] = prefix_items
    values[behavior_seq_field] = prefix_behaviors
    values[length_field] = prefix_lengths
    return Interaction(values)


def mask_padding_and_prefix_history(scores, prefix_items):
    scores[:, 0] = -float("inf")
    row_indices = torch.arange(
        prefix_items.size(0), device=prefix_items.device
    ).unsqueeze(1).expand_as(prefix_items)
    valid_history = prefix_items != 0
    scores[
        row_indices[valid_history],
        prefix_items[valid_history],
    ] = -float("inf")


def load_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError("The checkpoint must contain a dictionary.")
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=True)


def export_teacher_prefix_topk(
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

    model.eval()
    device = next(model.parameters()).device
    item_field = config["ITEM_ID_FIELD"]
    item_seq_field = item_field + config["LIST_SUFFIX"]
    behavior_seq_field = "item_type_list"
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    sample_id_field = config["USER_ID_FIELD"]
    item_num = int(dataset.item_num)
    effective_topk = min(int(requested_topk), item_num - 1)
    stored_score_dtype = (
        torch.float16 if score_dtype == "float16" else torch.float32
    )

    sample_count = len(dataset)
    prefix_count = len(AUXILIARY_PREFIX_RATIOS)
    sample_ids_store = torch.empty(sample_count, dtype=torch.long)
    targets_store = torch.empty(sample_count, dtype=torch.long)
    sequence_lengths_store = torch.empty(sample_count, dtype=torch.long)
    prefix_lengths_store = torch.empty(
        (sample_count, prefix_count), dtype=torch.long
    )
    prefix_mask_store = torch.empty(
        (sample_count, prefix_count), dtype=torch.bool
    )
    top_items_store = torch.empty(
        (sample_count, prefix_count, effective_topk), dtype=torch.int32
    )
    top_scores_store = torch.empty(
        (sample_count, prefix_count, effective_topk),
        dtype=stored_score_dtype,
    )

    cursor = 0
    with torch.no_grad():
        for interaction in data_loader:
            sample_ids = interaction[sample_id_field].detach().cpu().long()
            targets = interaction[item_field].detach().cpu().long()
            if length_field in interaction.interaction:
                sequence_lengths = interaction[length_field]
            else:
                sequence_lengths = (interaction[item_seq_field] != 0).sum(-1)
            sequence_lengths_cpu = sequence_lengths.detach().cpu().long()

            interaction = interaction.to(device)
            item_seq = interaction[item_seq_field]
            behavior_seq = interaction[behavior_seq_field]
            sequence_lengths_device = sequence_lengths.to(device)
            prefix_lengths, prefix_mask = auxiliary_prefix_lengths(
                sequence_lengths_device
            )

            batch_items = []
            batch_scores = []
            for prefix_index in range(prefix_count):
                current_lengths = prefix_lengths[:, prefix_index]
                prefix_items, prefix_behaviors = truncate_batch(
                    item_seq,
                    behavior_seq,
                    current_lengths,
                )
                prefix_interaction = build_prefix_interaction(
                    interaction=interaction,
                    item_seq_field=item_seq_field,
                    behavior_seq_field=behavior_seq_field,
                    length_field=length_field,
                    prefix_items=prefix_items,
                    prefix_behaviors=prefix_behaviors,
                    prefix_lengths=current_lengths,
                )
                scores = model.full_sort_predict(prefix_interaction).view(
                    -1, item_num
                )
                mask_padding_and_prefix_history(scores, prefix_items)
                top_scores, top_items = torch.topk(
                    scores,
                    k=effective_topk,
                    dim=-1,
                    largest=True,
                    sorted=True,
                )
                if not torch.isfinite(top_scores).all():
                    raise RuntimeError(
                        "A prefix has fewer valid candidates than requested Top-K."
                    )
                batch_items.append(top_items)
                batch_scores.append(top_scores)

            batch_items = torch.stack(batch_items, dim=1)
            batch_scores = torch.stack(batch_scores, dim=1)
            batch_size = sample_ids.numel()
            end = cursor + batch_size
            if end > sample_count:
                raise RuntimeError("Exporter produced more rows than the dataset.")

            sample_ids_store[cursor:end] = sample_ids
            targets_store[cursor:end] = targets
            sequence_lengths_store[cursor:end] = sequence_lengths_cpu
            prefix_lengths_store[cursor:end] = prefix_lengths.cpu()
            prefix_mask_store[cursor:end] = prefix_mask.cpu()
            top_items_store[cursor:end] = batch_items.to(
                device="cpu", dtype=torch.int32
            )
            top_scores_store[cursor:end] = batch_scores.to(
                device="cpu", dtype=stored_score_dtype
            )
            cursor = end

    if cursor != sample_count:
        raise RuntimeError(
            f"Exporter wrote {cursor} rows, expected {sample_count}."
        )

    payload = {
        "sample_ids": sample_ids_store,
        "target_items": targets_store,
        "sequence_lengths": sequence_lengths_store,
        "prefix_lengths": prefix_lengths_store,
        "prefix_mask": prefix_mask_store,
        "top_items": top_items_store,
        "top_scores": top_scores_store,
        "metadata": {
            "teacher": config["model"],
            "dataset": config["dataset"],
            "phase": PHASE,
            "seed": int(config["seed"]),
            "prefix_ratios": list(AUXILIARY_PREFIX_RATIOS),
            "num_auxiliary_prefixes": prefix_count,
            "final_prefix_ratio": 1.0,
            "final_prefix_source": "existing_final_topk_store",
            "topk": effective_topk,
            "requested_topk": int(requested_topk),
            "item_num": item_num,
            "checkpoint": str(checkpoint_path),
            "item_mapping_sha256": get_item_mapping_sha256(
                dataset, item_field
            ),
            "causal_prefix_export": True,
            "prefix_definition": "ceil(L/4),ceil(L/2),ceil(3L/4)",
            "full_sequence_auxiliary_prefix_masked": True,
            "short_sequence_duplicates_masked": True,
            "padding_item_masked": True,
            "prefix_history_items_masked": True,
            "score_type": f"native_full_sort_logits_{score_dtype}",
            "item_id_dtype": "int32",
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(output_path))
    print(f"Saved teacher auxiliary-prefix Top-{effective_topk}: {output_path}")
    print(f"sample_ids shape: {tuple(payload['sample_ids'].shape)}")
    print(f"prefix_lengths shape: {tuple(payload['prefix_lengths'].shape)}")
    print(f"top_items shape: {tuple(payload['top_items'].shape)}")
    print(f"top_scores shape: {tuple(payload['top_scores'].shape)}")
    print(f"top_items dtype: {payload['top_items'].dtype}")
    print(f"top_scores dtype: {payload['top_scores'].dtype}")


if __name__ == "__main__":
    args = get_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    output_path = (
        Path(args.output)
        if args.output is not None
        else Path("teacher_prefix_logits")
        / (
            f"MBHT_prefix_top{args.topk}_trajectory_"
            f"{TAOBAO_DATASET}_train_seed{args.seed}.pt"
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
    train_dataset = built_datasets[0]
    train_data = get_dataloader(config, "train")(
        config,
        train_dataset,
        None,
        shuffle=False,
    )

    model = get_model(config["model"])(config, train_dataset)
    load_checkpoint(model, checkpoint_path)
    model = model.to(config["device"])
    logger.info(f"Loaded MBHT checkpoint: {checkpoint_path}")

    export_teacher_prefix_topk(
        model=model,
        data_loader=train_data,
        dataset=train_dataset,
        config=config,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        requested_topk=args.topk,
        score_dtype=args.score_dtype,
    )
