"""Export a dependency-free MBHT item-embedding artifact.

Run this script inside the original MBHT project, where the MBHT module used
by the RecBole checkpoint is importable. The exported file contains only CPU
tensors and plain metadata, so it can be loaded by the separate P3-State2
project without installing MBHT.
"""

import argparse
from filecmp import cmp as files_equal
import hashlib
from pathlib import Path
from shutil import copyfile

import torch

from recbole.config import Config
from recbole.data import create_dataset
from recbole.utils import init_seed


TAOBAO_DATASET = "tmall_beh"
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
        help=(
            "Default: teacher_embeddings/"
            "MBHT_item_embedding_tmall_beh_seedSEED.pt"
        ),
    )
    return parser.parse_args()


def ensure_taobao_benchmark_files():
    """Use exactly the same fixed benchmark files as the teacher exports."""
    data_dir = Path("dataset") / TAOBAO_DATASET
    missing_files = []

    for phase in ("train", "valid", "test"):
        target = data_dir / f"{TAOBAO_DATASET}.{phase}.inter"
        source = data_dir / f"mbht_taobao.{phase}.inter"
        if not target.exists() and source.exists():
            copyfile(source, target)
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


def item_mapping_sha256(dataset, item_field):
    tokens = dataset.field2id_token[item_field]
    serialized = "\n".join(map(str, tokens)).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(checkpoint_path):
    try:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "The checkpoint references the MBHT Python module. Run this "
            "script inside the original MBHT project and environment."
        ) from error

    if not isinstance(checkpoint, dict):
        raise TypeError("The checkpoint must contain a dictionary.")
    return checkpoint


def checkpoint_state_dict(checkpoint):
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError("The checkpoint state_dict is invalid.")
    return state_dict


def validate_checkpoint_seed(checkpoint, expected_seed):
    checkpoint_config = checkpoint.get("config")
    if checkpoint_config is None:
        return
    try:
        checkpoint_seed = int(checkpoint_config["seed"])
    except (KeyError, TypeError, ValueError):
        return
    if checkpoint_seed != int(expected_seed):
        raise ValueError(
            f"Checkpoint seed={checkpoint_seed}, requested seed={expected_seed}."
        )


def find_item_embedding(state_dict, expected_item_num):
    candidates = []
    for name, value in state_dict.items():
        if not str(name).endswith("item_embedding.weight"):
            continue
        if not torch.is_tensor(value) or value.dim() != 2:
            continue
        # MBHT allocates one additional row for its mask token, while
        # full_sort_predict scores only the first n_items rows.
        if value.size(0) not in {expected_item_num, expected_item_num + 1}:
            continue
        candidates.append((str(name), value))

    if len(candidates) != 1:
        names = [name for name, _ in candidates]
        raise ValueError(
            "Expected exactly one item_embedding.weight with "
            f"item_num={expected_item_num} or item_num+1 rows; found {names}."
        )

    source_key, embedding = candidates[0]
    source_row_count = int(embedding.size(0))
    mask_token_row_removed = source_row_count == expected_item_num + 1
    embedding = embedding[:expected_item_num].detach().to(
        device="cpu",
        dtype=torch.float32,
    ).contiguous()
    if not torch.isfinite(embedding).all():
        raise ValueError("The exported item embedding contains NaN or Inf.")
    return (
        source_key,
        embedding,
        source_row_count,
        mask_token_row_removed,
    )


def main():
    args = get_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {checkpoint_path}"
        )

    output_path = (
        Path(args.output)
        if args.output is not None
        else Path("teacher_embeddings")
        / f"MBHT_item_embedding_{TAOBAO_DATASET}_seed{args.seed}.pt"
    )

    # Constructing Config first ensures the MBHT module is registered before
    # the RecBole checkpoint is unpickled.
    config = Config(
        model="MBHT",
        dataset=TAOBAO_DATASET,
        config_file_list=["MBHT.yaml"],
        config_dict={"gpu_id": args.gpu_id, "seed": args.seed},
    )
    init_seed(config["seed"], config["reproducibility"])
    ensure_taobao_benchmark_files()
    dataset = create_dataset(config)

    checkpoint = load_checkpoint(checkpoint_path)
    validate_checkpoint_seed(checkpoint, args.seed)
    state_dict = checkpoint_state_dict(checkpoint)
    (
        source_key,
        embedding,
        source_row_count,
        mask_token_row_removed,
    ) = find_item_embedding(
        state_dict=state_dict,
        expected_item_num=int(dataset.item_num),
    )

    payload = {
        "item_embedding": embedding,
        "metadata": {
            "format_version": 1,
            "teacher": "MBHT",
            "dataset": config["dataset"],
            "seed": int(config["seed"]),
            "item_num": int(embedding.size(0)),
            "hidden_size": int(embedding.size(1)),
            "dtype": "float32",
            "padding_idx": 0,
            "source_key": source_key,
            "source_row_count": source_row_count,
            "mask_token_row_removed": mask_token_row_removed,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": file_sha256(checkpoint_path),
            "item_mapping_sha256": item_mapping_sha256(
                dataset,
                config["ITEM_ID_FIELD"],
            ),
            "teacher_score_rule": "state_dot_item_embedding",
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(output_path))

    print(f"Saved MBHT item embedding: {output_path}")
    print(f"source key: {source_key}")
    print(f"source row count: {source_row_count}")
    print(f"mask-token row removed: {mask_token_row_removed}")
    print(f"shape: {tuple(embedding.shape)}")
    print(f"dtype: {embedding.dtype}")
    print(f"seed: {config['seed']}")
    print(
        "item_mapping_sha256: "
        f"{payload['metadata']['item_mapping_sha256']}"
    )


if __name__ == "__main__":
    main()
