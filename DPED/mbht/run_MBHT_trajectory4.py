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
PHASE = "train"
PREFIX_RATIOS = (0.25, 0.50, 0.75, 1.00)
EXPECTED_HEADER = (
    "session_id:token\titem_id_list:token_seq\t"
    "item_type_list:token_seq\titem_id:token"
)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Default: teacher_trajectories/MBHT_trajectory4_tmall_beh_train_seedSEED.pt",
    )
    parser.add_argument(
        "--save_dtype",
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


def four_prefix_lengths(sequence_lengths):
    """Return ceil(L/4), ceil(L/2), ceil(3L/4), L and a de-duplication mask."""
    if sequence_lengths.dim() != 1:
        raise ValueError("sequence_lengths must have shape [B].")
    if torch.any(sequence_lengths <= 0):
        raise ValueError("Every sequence must contain at least one item.")

    lengths = sequence_lengths.to(dtype=torch.long)
    positions = torch.stack(
        (
            (lengths + 3) // 4,
            (lengths + 1) // 2,
            (3 * lengths + 3) // 4,
            lengths,
        ),
        dim=1,
    )
    valid_mask = torch.ones_like(positions, dtype=torch.bool)
    valid_mask[:, 1:] = positions[:, 1:] != positions[:, :-1]
    return positions, valid_mask


def truncate_batch(item_seq, type_seq, prefix_lengths):
    positions = torch.arange(item_seq.size(1), device=item_seq.device).unsqueeze(0)
    keep = positions < prefix_lengths.unsqueeze(1)
    return item_seq.masked_fill(~keep, 0), type_seq.masked_fill(~keep, 0)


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


def extract_prefix_state(model, item_seq, type_seq, prefix_lengths):
    prefix_items, prefix_types = truncate_batch(
        item_seq, type_seq, prefix_lengths
    )
    reconstructed_items, reconstructed_types = model.reconstruct_test_data(
        prefix_items,
        prefix_lengths,
        prefix_types,
    )
    sequence_states = model.forward(reconstructed_items, reconstructed_types)
    return model.gather_indexes(sequence_states, prefix_lengths)


def export_teacher_trajectories(
    model,
    data_loader,
    dataset,
    config,
    checkpoint_path,
    output_path,
    save_dtype,
):
    model.eval()
    device = next(model.parameters()).device
    item_field = config["ITEM_ID_FIELD"]
    item_seq_field = item_field + config["LIST_SUFFIX"]
    type_seq_field = "item_type_list"
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    sample_id_field = config["USER_ID_FIELD"]
    output_dtype = torch.float16 if save_dtype == "float16" else torch.float32

    all_sample_ids = []
    all_targets = []
    all_lengths = []
    all_prefix_lengths = []
    all_prefix_masks = []
    all_states = []

    with torch.no_grad():
        for interaction in data_loader:
            sample_ids = interaction[sample_id_field]
            targets = interaction[item_field]
            if length_field in interaction.interaction:
                sequence_lengths = interaction[length_field]
            else:
                sequence_lengths = (interaction[item_seq_field] != 0).sum(-1)

            interaction = interaction.to(device)
            item_seq = interaction[item_seq_field]
            type_seq = interaction[type_seq_field]
            sequence_lengths_device = sequence_lengths.to(device)
            prefix_lengths, prefix_masks = four_prefix_lengths(
                sequence_lengths_device
            )

            prefix_states = []
            for prefix_index in range(len(PREFIX_RATIOS)):
                prefix_states.append(
                    extract_prefix_state(
                        model,
                        item_seq,
                        type_seq,
                        prefix_lengths[:, prefix_index],
                    )
                )
            prefix_states = torch.stack(prefix_states, dim=1)

            if not torch.isfinite(prefix_states).all():
                raise RuntimeError("Teacher trajectory contains NaN or Inf.")

            all_sample_ids.append(sample_ids.cpu())
            all_targets.append(targets.cpu())
            all_lengths.append(sequence_lengths.cpu())
            all_prefix_lengths.append(prefix_lengths.cpu())
            all_prefix_masks.append(prefix_masks.cpu())
            all_states.append(prefix_states.to(output_dtype).cpu())

    if not all_states:
        raise RuntimeError("No teacher trajectories were exported.")

    payload = {
        "sample_ids": torch.cat(all_sample_ids, dim=0),
        "target_items": torch.cat(all_targets, dim=0),
        "sequence_lengths": torch.cat(all_lengths, dim=0),
        "prefix_lengths": torch.cat(all_prefix_lengths, dim=0),
        "prefix_mask": torch.cat(all_prefix_masks, dim=0),
        "trajectory_states": torch.cat(all_states, dim=0),
        "metadata": {
            "teacher": config["model"],
            "dataset": config["dataset"],
            "phase": PHASE,
            "seed": config["seed"],
            "prefix_ratios": list(PREFIX_RATIOS),
            "num_prefixes": len(PREFIX_RATIOS),
            "hidden_size": int(model.hidden_size),
            "state_dtype": save_dtype,
            "checkpoint": str(checkpoint_path),
            "item_num": int(dataset.item_num),
            "item_mapping_sha256": get_item_mapping_sha256(dataset, item_field),
            "causal_prefix_export": True,
            "prefix_definition": "ceil(L/4),ceil(L/2),ceil(3L/4),L",
            "short_sequence_duplicates_masked": True,
            "teacher_readout": "MBHT mask-token state after separately truncated prefix",
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(output_path))
    print(f"Saved teacher 4-prefix trajectories: {output_path}")
    print(f"sample_ids shape: {tuple(payload['sample_ids'].shape)}")
    print(f"prefix_lengths shape: {tuple(payload['prefix_lengths'].shape)}")
    print(f"trajectory_states shape: {tuple(payload['trajectory_states'].shape)}")
    print(f"trajectory dtype: {payload['trajectory_states'].dtype}")


if __name__ == "__main__":
    args = get_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    output_path = (
        Path(args.output)
        if args.output is not None
        else Path("teacher_trajectories")
        / f"MBHT_trajectory4_{TAOBAO_DATASET}_train_seed{args.seed}.pt"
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

    export_teacher_trajectories(
        model=model,
        data_loader=train_data,
        dataset=train_dataset,
        config=config,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        save_dtype=args.save_dtype,
    )
