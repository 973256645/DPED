"""Export a P3/RCE-compatible item embedding from a RecBole checkpoint.

Supported teachers: SASRec, GRU4Rec, FEARec and CORE from RecBole 1.2.1. The output uses
only CPU tensors and plain metadata and therefore does not require RecBole when
loaded by the student project.
"""

import argparse
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from recbole.config import Config
from recbole.data import create_dataset
from recbole.utils import get_model, init_seed


SUPPORTED_TEACHERS = (
    "SASRec",
    "GRU4Rec",
    "FEARec",
    "CORE",
    "LightSANs",
)
BENCHMARK_PHASES = ("train", "valid", "test")


def is_core_teacher(model):
    return model.__class__.__name__.lower() == "core"


def get_args():
    parser = argparse.ArgumentParser(
        description="Export a RecBole teacher item embedding for P3/RCE."
    )
    parser.add_argument(
        "--teacher_model",
        choices=SUPPORTED_TEACHERS,
        required=True,
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument(
        "--output_dir", default="teacher_embeddings"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional exact output path; overrides --output_dir.",
    )
    return parser.parse_args()


def load_torch_file(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def item_mapping_sha256(dataset, item_field):
    try:
        tokens = dataset.field2id_token[item_field]
    except (AttributeError, KeyError) as error:
        raise ValueError(
            f"Cannot read token-to-ID mapping for {item_field!r}."
        ) from error
    serialized = "\n".join(map(str, tokens)).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def get_checkpoint_value(checkpoint, key):
    checkpoint_config = checkpoint.get("config")
    if checkpoint_config is None:
        return None
    try:
        return checkpoint_config[key]
    except (KeyError, TypeError):
        return None


def checkpoint_matches(checkpoint, model_name, dataset_name, seed):
    checkpoint_model = get_checkpoint_value(checkpoint, "model")
    checkpoint_dataset = get_checkpoint_value(checkpoint, "dataset")
    checkpoint_seed = get_checkpoint_value(checkpoint, "seed")
    try:
        checkpoint_seed = int(checkpoint_seed)
    except (TypeError, ValueError):
        return False
    return (
        checkpoint_model is not None
        and str(checkpoint_model).lower() == model_name.lower()
        and str(checkpoint_dataset) == dataset_name
        and checkpoint_seed == int(seed)
    )


def find_unique_checkpoint(config, model_name, dataset_name, seed):
    checkpoint_dir = Path(config["checkpoint_dir"])
    candidates = sorted(checkpoint_dir.glob(f"{model_name}-*.pth"))
    matches = []
    for candidate in candidates:
        try:
            checkpoint = load_torch_file(candidate)
        except Exception:
            continue
        if isinstance(checkpoint, dict) and checkpoint_matches(
            checkpoint, model_name, dataset_name, seed
        ):
            matches.append(candidate)
    if len(matches) > 1:
        listing = "\n".join(f"  - {path}" for path in matches)
        raise RuntimeError(
            "Multiple matching checkpoints were found. Pass --checkpoint "
            f"explicitly:\n{listing}"
        )
    if not matches:
        candidate_listing = (
            "\n".join(f"  - {path}" for path in candidates)
            if candidates
            else "  (none)"
        )
        raise FileNotFoundError(
            f"No checkpoint matches model={model_name}, dataset={dataset_name}, "
            f"seed={seed} in {checkpoint_dir}. Candidate files:\n"
            f"{candidate_listing}"
        )
    return matches[0]


def validate_benchmark_files(config):
    if list(config["benchmark_filename"] or []) != list(BENCHMARK_PHASES):
        raise ValueError(
            "The config must contain benchmark_filename: [train, valid, test]."
        )
    dataset_name = config["dataset"]
    dataset_path = Path(config["data_path"])
    user_field = config["USER_ID_FIELD"]
    item_field = config["ITEM_ID_FIELD"]
    item_list_field = item_field + config["LIST_SUFFIX"]
    required = {
        f"{user_field}:token",
        f"{item_list_field}:token_seq",
        f"{item_field}:token",
    }
    for phase in BENCHMARK_PHASES:
        path = dataset_path / f"{dataset_name}.{phase}.inter"
        if not path.is_file():
            raise FileNotFoundError(f"Missing fixed benchmark file: {path}")
        with path.open("r", encoding="utf-8") as file:
            header = file.readline().rstrip("\r\n").split("\t")
        missing = required.difference(header)
        if missing:
            raise ValueError(
                f"{path} is missing required columns: {sorted(missing)}"
            )


def build_config(args):
    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config does not exist: {config_path}")
    return Config(
        model=args.teacher_model,
        dataset=args.dataset,
        config_file_list=[str(config_path)],
        config_dict={"gpu_id": args.gpu_id, "seed": args.seed},
    )


def checkpoint_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        raise TypeError("RecBole checkpoint must contain a dictionary.")
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise KeyError("RecBole checkpoint is missing state_dict.")
    return state_dict


def validate_checkpoint(checkpoint, config, checkpoint_path):
    checkpoint_model = get_checkpoint_value(checkpoint, "model")
    checkpoint_dataset = get_checkpoint_value(checkpoint, "dataset")
    checkpoint_seed = get_checkpoint_value(checkpoint, "seed")
    if checkpoint_model is None or str(checkpoint_model).lower() != str(
        config["model"]
    ).lower():
        raise ValueError(
            f"Checkpoint model mismatch: requested {config['model']}, "
            f"checkpoint contains {checkpoint_model} ({checkpoint_path})."
        )
    if str(checkpoint_dataset) != str(config["dataset"]):
        raise ValueError(
            f"Checkpoint dataset mismatch: requested {config['dataset']}, "
            f"checkpoint contains {checkpoint_dataset} ({checkpoint_path})."
        )
    try:
        checkpoint_seed = int(checkpoint_seed)
    except (TypeError, ValueError) as error:
        raise ValueError("Checkpoint does not contain a valid seed.") from error
    if checkpoint_seed != int(config["seed"]):
        raise ValueError(
            f"Checkpoint seed={checkpoint_seed}, requested seed={config['seed']}."
        )


def load_model(config, train_dataset, checkpoint_path):
    checkpoint = load_torch_file(checkpoint_path)
    validate_checkpoint(checkpoint, config, checkpoint_path)
    model = get_model(config["model"])(config, train_dataset)
    model.load_state_dict(checkpoint_state_dict(checkpoint), strict=True)
    other_parameter = checkpoint.get("other_parameter")
    if other_parameter is not None and hasattr(model, "load_other_parameter"):
        model.load_other_parameter(other_parameter)
    return model


def main():
    args = get_args()
    config = build_config(args)
    init_seed(config["seed"], config["reproducibility"])
    validate_benchmark_files(config)

    dataset = create_dataset(config)
    split_datasets = dataset.build()
    if len(split_datasets) != 3:
        raise RuntimeError(
            f"Expected three benchmark splits, got {len(split_datasets)}."
        )

    if args.checkpoint is None:
        checkpoint_path = find_unique_checkpoint(
            config,
            args.teacher_model,
            args.dataset,
            args.seed,
        )
    else:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Explicit checkpoint does not exist: {checkpoint_path}"
            )

    model = load_model(config, split_datasets[0], checkpoint_path)
    embedding_layer = getattr(model, "item_embedding", None)
    if embedding_layer is None or not hasattr(embedding_layer, "weight"):
        raise AttributeError("Teacher model has no item_embedding.weight.")
    source_embedding = embedding_layer.weight
    item_num = int(dataset.item_num)
    if source_embedding.dim() != 2:
        raise ValueError(
            "item_embedding.weight must be 2-D, got "
            f"{tuple(source_embedding.shape)}."
        )
    if source_embedding.size(0) != item_num:
        raise ValueError(
            "Embedding row count differs from item_num; automatic truncation is "
            f"forbidden: rows={source_embedding.size(0)}, item_num={item_num}."
        )
    raw_embedding = source_embedding.detach().to(
        device="cpu", dtype=torch.float32
    ).contiguous()
    if is_core_teacher(model):
        score_temperature = float(getattr(model, "temperature", 0.0))
        if score_temperature <= 0:
            raise ValueError(
                "CORE checkpoint contains a non-positive temperature: "
                f"{score_temperature}."
            )
        embedding = (
            F.normalize(raw_embedding, p=2, dim=-1) / score_temperature
        ).contiguous()
        embedding_transform = (
            "l2_normalize_dim_minus_1_then_div_score_temperature"
        )
        native_score_rule = (
            "l2_normalized_state_dot_l2_normalized_item_div_temperature"
        )
        # CORE forward() already returns an L2-normalized state. Folding the
        # temperature into the exported item vectors makes the stored state
        # and stored embedding exactly reconstructable by the legacy P3/RCE
        # state-dot-item protocol.
        score_rule = "state_dot_item_embedding"
        temperature_folded_into_embedding = True
    else:
        embedding = raw_embedding
        embedding_transform = "none"
        score_rule = "state_dot_item_embedding"
        native_score_rule = score_rule
        score_temperature = 1.0
        temperature_folded_into_embedding = False
    if not torch.isfinite(embedding).all():
        raise ValueError("The exported item embedding contains NaN or Inf.")

    padding_idx = getattr(embedding_layer, "padding_idx", None)
    if padding_idx is None or int(padding_idx) != 0:
        raise ValueError(
            f"Expected item embedding padding_idx=0, got {padding_idx}."
        )

    output_path = (
        Path(args.output)
        if args.output is not None
        else Path(args.output_dir)
        / (
            f"{args.teacher_model}_item_embedding_{args.dataset}_"
            f"seed{args.seed}.pt"
        )
    )
    payload = {
        "item_embedding": embedding,
        "metadata": {
            "format_version": 1,
            "teacher": str(config["model"]),
            "dataset": str(config["dataset"]),
            "seed": int(config["seed"]),
            "item_num": int(embedding.size(0)),
            "hidden_size": int(embedding.size(1)),
            "dtype": "float32",
            "padding_idx": 0,
            "source_key": "item_embedding.weight",
            "source_row_count": int(source_embedding.size(0)),
            "mask_token_row_removed": False,
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_sha256": file_sha256(checkpoint_path),
            "item_mapping_sha256": item_mapping_sha256(
                dataset, config["ITEM_ID_FIELD"]
            ),
            "teacher_score_rule": score_rule,
            "native_teacher_score_rule": native_score_rule,
            "score_temperature": score_temperature,
            "embedding_transform": embedding_transform,
            "item_l2_normalized_for_scoring": is_core_teacher(model),
            "temperature_folded_into_item_embedding": (
                temperature_folded_into_embedding
            ),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(output_path))
    print(f"Saved {args.teacher_model} item embedding: {output_path}")
    print(f"shape: {tuple(embedding.shape)}")
    print(f"dtype: {embedding.dtype}")
    print(f"padding_idx: {padding_idx}")
    print(f"seed: {config['seed']}")
    print(
        "item_mapping_sha256: "
        f"{payload['metadata']['item_mapping_sha256']}"
    )


if __name__ == "__main__":
    main()
