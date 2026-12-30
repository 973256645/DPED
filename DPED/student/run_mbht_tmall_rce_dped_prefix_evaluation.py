"""Train/load RCE-KD and DPED, then evaluate four causal prefixes.

The script is intentionally tied to the paper's MBHT -> P3-State2 setting on
Tmall so the resulting prefix curves use exactly the same data protocol and
hyper-parameters as the main experiment.

Checkpoint policy
-----------------
* ``--rce_checkpoint PATH`` supplied: load PATH and never train RCE-KD.
* ``--rce_checkpoint`` omitted: train RCE-KD, then copy its best checkpoint to
  a deterministic, method-specific path.
* ``--dped_checkpoint`` follows the same rule independently.

An explicitly supplied path must exist.  A typo therefore fails fast instead
of silently starting a costly training run.

Prefix evaluation protocol
--------------------------
The input history is truncated to ceil(L/4), ceil(L/2), ceil(3L/4), and L,
while the original final next-item target is kept fixed.  Hit@10, NDCG@10,
and MRR@10 are computed with full-catalog ranking.  RecBole's sequential
full-sort loader does not mask input-history items, so this script also leaves
them unmasked.  The 100% result is checked against Trainer.evaluate to catch
protocol drift.
"""

import argparse
import copy
import csv
import gc
import json
import math
import shutil
from collections import OrderedDict
from pathlib import Path

import torch

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.interaction import Interaction
from recbole.trainer import Trainer
from recbole.utils import init_logger, init_seed

from mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient import (
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
)
from mamba4rec_behavior_p3_state2_rce_kd_SharedTeacher import (
    Mamba4RecBehaviorP3State2RCEKDSharedTeacher,
)


PREFIX_LABELS = ("25", "50", "75", "100")
TOPK = 10


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(
        "Expected a boolean value: true/false or 1/0."
    )


def get_args():
    parser = argparse.ArgumentParser(
        description=(
            "Load or train MBHT->P3 RCE-KD/DPED and evaluate full-sort "
            "performance at 25/50/75/100% prefixes."
        )
    )
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--teacher_seed", type=int, default=2022)

    parser.add_argument(
        "--rce_checkpoint",
        type=str,
        default=None,
        help="Existing RCE-KD checkpoint. Omit to train RCE-KD.",
    )
    parser.add_argument(
        "--dped_checkpoint",
        type=str,
        default=None,
        help="Existing DPED checkpoint. Omit to train DPED.",
    )
    parser.add_argument(
        "--generated_checkpoint_dir",
        type=str,
        default="./saved_prefix_evaluation",
        help="Destination for best checkpoints created by this script.",
    )

    parser.add_argument("--teacher_topk_path", type=str, default=None)
    parser.add_argument("--teacher_trajectory_path", type=str, default=None)
    parser.add_argument(
        "--teacher_unified_prefix_topk_path",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--teacher_item_embedding_path",
        type=str,
        default=None,
    )

    # Final paper hyper-parameters.  They remain overridable so this script can
    # reproduce an explicitly documented alternative setting if necessary.
    parser.add_argument("--rce_kd_weight", type=float, default=5.0)
    parser.add_argument("--trajectory_weight", type=float, default=1.0)
    parser.add_argument(
        "--prefix_distribution_temperature", type=float, default=1.0
    )
    parser.add_argument(
        "--prefix_distribution_weight", type=float, default=0.5
    )
    parser.add_argument("--evolution_temperature", type=float, default=1.0)
    parser.add_argument(
        "--direction_trajectory_weight", type=float, default=0.0
    )
    parser.add_argument(
        "--magnitude_trajectory_weight", type=float, default=0.0
    )
    parser.add_argument(
        "--magnitude_smooth_l1_beta", type=float, default=1.0
    )

    parser.add_argument("--show_progress", type=parse_bool, default=True)
    parser.add_argument(
        "--full_prefix_tolerance",
        type=float,
        default=5e-4,
        help=(
            "Maximum allowed absolute difference between this script's "
            "100% metrics and RecBole Trainer.evaluate."
        ),
    )
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--output_csv", type=str, default=None)
    return parser.parse_args()


def resolve_teacher_paths(args):
    teacher_seed = int(args.teacher_seed)
    return {
        "teacher_topk_path": args.teacher_topk_path
        or (
            "./teacher_logits/"
            f"MBHT_top100_tmall_beh_train_seed{teacher_seed}.pt"
        ),
        "teacher_trajectory_path": args.teacher_trajectory_path
        or (
            "./teacher_trajectories/"
            f"MBHT_trajectory4_tmall_beh_train_seed{teacher_seed}.pt"
        ),
        "teacher_unified_prefix_topk_path": (
            args.teacher_unified_prefix_topk_path
            or (
                "./teacher_unified_prefix_logits/"
                "MBHT_unified_prefix_top100_trajectory_"
                f"tmall_beh_train_seed{teacher_seed}.pt"
            )
        ),
        "teacher_item_embedding_path": args.teacher_item_embedding_path
        or (
            "./teacher_embeddings/"
            f"MBHT_item_embedding_tmall_beh_seed{teacher_seed}.pt"
        ),
    }


def method_specifications():
    return OrderedDict(
        (
            (
                "rce_kd",
                {
                    "display_name": "RCE-KD",
                    "model_class": (
                        Mamba4RecBehaviorP3State2RCEKDSharedTeacher
                    ),
                    "config_file": "config_behavior_p3_state2_rce_kd.yaml",
                    "checkpoint_argument": "rce_checkpoint",
                },
            ),
            (
                "dped",
                {
                    "display_name": "DPED",
                    "model_class": (
                        Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient
                    ),
                    "config_file": "config_behavior_p3_state2_rce_dped.yaml",
                    "checkpoint_argument": "dped_checkpoint",
                },
            ),
        )
    )


def validate_required_files(method_name, teacher_paths):
    required_keys = [
        "teacher_topk_path",
        "teacher_trajectory_path",
        "teacher_item_embedding_path",
    ]
    if method_name == "dped":
        required_keys.append("teacher_unified_prefix_topk_path")

    missing = [
        teacher_paths[key]
        for key in required_keys
        if not Path(teacher_paths[key]).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing teacher artifacts required by {}: {}".format(
                method_name, ", ".join(missing)
            )
        )


def build_config(args, method_name, specification, teacher_paths):
    checkpoint_dir = Path(args.generated_checkpoint_dir) / method_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    overrides = {
        "gpu_id": str(args.gpu_id),
        "seed": int(args.seed),
        "teacher_seed": int(args.teacher_seed),
        "checkpoint_dir": str(checkpoint_dir),
        "show_progress": bool(args.show_progress),
        "save_checkpoint": True,
        "teacher_topk_path": teacher_paths["teacher_topk_path"],
        "teacher_trajectory_path": teacher_paths[
            "teacher_trajectory_path"
        ],
        "teacher_item_embedding_path": teacher_paths[
            "teacher_item_embedding_path"
        ],
        "rce_kd_enabled": True,
        "rce_kd_weight": float(args.rce_kd_weight),
        "rce_kd_teacher_topk": 100,
        "rce_kd_student_topk": 100,
        "rce_kd_interesting_count": 100,
        "rce_kd_student_pool_size": 200,
        "rce_kd_temperature": 1.0,
        "rce_kd_sampling_temperature": 10.0,
        "rce_kd_beta": 5.0,
        "rce_kd_sample_rank": False,
        "rce_kd_max_teacher_count": 50.0,
        "rce_kd_exclude_history": True,
        "rce_kd_exclude_target": True,
        "rce_kd_validate_targets": True,
    }
    if method_name == "dped":
        overrides.update(
            {
                "teacher_unified_prefix_topk_path": teacher_paths[
                    "teacher_unified_prefix_topk_path"
                ],
                "trajectory_weight": float(args.trajectory_weight),
                "prefix_distribution_temperature": float(
                    args.prefix_distribution_temperature
                ),
                "prefix_distribution_weight": float(
                    args.prefix_distribution_weight
                ),
                "evolution_temperature": float(
                    args.evolution_temperature
                ),
                "direction_trajectory_weight": float(
                    args.direction_trajectory_weight
                ),
                "magnitude_trajectory_weight": float(
                    args.magnitude_trajectory_weight
                ),
                "magnitude_smooth_l1_beta": float(
                    args.magnitude_smooth_l1_beta
                ),
            }
        )

    return Config(
        model=specification["model_class"],
        config_file_list=[specification["config_file"]],
        config_dict=overrides,
    )


def deterministic_checkpoint_path(args, method_name):
    filename = (
        f"{method_name}_mbht_teacher{args.teacher_seed}_"
        f"tmall_student{args.seed}.pth"
    )
    return Path(args.generated_checkpoint_dir) / method_name / filename


def checkpoint_config_value(checkpoint, name):
    checkpoint_config = checkpoint.get("config")
    if checkpoint_config is None:
        return None
    try:
        return checkpoint_config[name]
    except (KeyError, TypeError):
        return None


def expected_checkpoint_parameters(args, method_name):
    expected = {
        "rce_kd_weight": float(args.rce_kd_weight),
        "valid_metric": "NDCG@10",
    }
    if method_name == "dped":
        expected.update(
            {
                "trajectory_weight": float(args.trajectory_weight),
                "prefix_distribution_temperature": float(
                    args.prefix_distribution_temperature
                ),
                "prefix_distribution_weight": float(
                    args.prefix_distribution_weight
                ),
                "evolution_temperature": float(
                    args.evolution_temperature
                ),
                "direction_trajectory_weight": float(
                    args.direction_trajectory_weight
                ),
                "magnitude_trajectory_weight": float(
                    args.magnitude_trajectory_weight
                ),
            }
        )
    return expected


def validate_checkpoint_parameters(checkpoint, args, method_name):
    missing_metadata = []
    for name, expected in expected_checkpoint_parameters(
        args, method_name
    ).items():
        stored = checkpoint_config_value(checkpoint, name)
        if stored is None:
            missing_metadata.append(name)
            continue
        if isinstance(expected, str):
            matches = str(stored).lower() == expected.lower()
        else:
            matches = math.isclose(
                float(stored),
                float(expected),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        if not matches:
            raise ValueError(
                "Checkpoint parameter mismatch for {}: stored={}, "
                "requested={}.".format(name, stored, expected)
            )
    return missing_metadata


def json_scalar(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError("Expected a scalar checkpoint metadata tensor.")
        return value.detach().cpu().item()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


def load_checkpoint(model, checkpoint_path, args, method_name):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Explicit checkpoint does not exist; training was not started: "
            f"{checkpoint_path}"
        )

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(
            f"Checkpoint has no state_dict dictionary: {checkpoint_path}"
        )

    stored_seed = checkpoint_config_value(checkpoint, "seed")
    if stored_seed is not None and int(stored_seed) != int(args.seed):
        raise ValueError(
            "Student seed mismatch: checkpoint={}, requested={}.".format(
                stored_seed, args.seed
            )
        )
    stored_teacher_seed = checkpoint_config_value(
        checkpoint, "teacher_seed"
    )
    if (
        stored_teacher_seed is not None
        and int(stored_teacher_seed) != int(args.teacher_seed)
    ):
        raise ValueError(
            "Teacher seed mismatch: checkpoint={}, requested={}.".format(
                stored_teacher_seed, args.teacher_seed
            )
        )

    missing_parameter_metadata = validate_checkpoint_parameters(
        checkpoint=checkpoint,
        args=args,
        method_name=method_name,
    )

    try:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            "{} checkpoint is incompatible with the selected model: {}"
            .format(method_name, checkpoint_path)
        ) from error
    model.load_other_parameter(checkpoint.get("other_parameter"))
    return {
        "path": str(checkpoint_path.resolve()),
        "epoch": json_scalar(checkpoint.get("epoch")),
        "best_valid_score": json_scalar(
            checkpoint.get("best_valid_score")
        ),
        "missing_parameter_metadata": missing_parameter_metadata,
    }


def train_or_load(
    args,
    method_name,
    specification,
    config,
    train_data,
    valid_data,
    model,
):
    checkpoint_argument = getattr(
        args, specification["checkpoint_argument"]
    )
    trainer = Trainer(config, model)

    if checkpoint_argument is not None:
        checkpoint_information = load_checkpoint(
            model=model,
            checkpoint_path=checkpoint_argument,
            args=args,
            method_name=method_name,
        )
        checkpoint_information["source"] = "provided_checkpoint"
        checkpoint_information["training_skipped"] = True
        best_valid_result = None
        return trainer, checkpoint_information, best_valid_result

    print(
        "[{}] No checkpoint argument was supplied; training from scratch."
        .format(specification["display_name"])
    )
    _, best_valid_result = trainer.fit(
        train_data,
        valid_data,
        saved=True,
        show_progress=config["show_progress"],
    )
    source_path = Path(trainer.saved_model_file)
    if not source_path.is_file():
        raise FileNotFoundError(
            "Trainer finished but its best checkpoint was not found: "
            f"{source_path}"
        )

    destination_path = deterministic_checkpoint_path(args, method_name)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    if source_path.resolve() != destination_path.resolve():
        shutil.copy2(str(source_path), str(destination_path))

    checkpoint_information = load_checkpoint(
        model=model,
        checkpoint_path=destination_path,
        args=args,
        method_name=method_name,
    )
    checkpoint_information.update(
        {
            "source": "trained_by_this_script",
            "training_skipped": False,
            "trainer_original_checkpoint": str(source_path.resolve()),
        }
    )
    return (
        trainer,
        checkpoint_information,
        normalize_result(best_valid_result),
    )


def four_prefix_lengths(sequence_lengths):
    """Return ceil(L/4), ceil(L/2), ceil(3L/4), and L."""
    if sequence_lengths.dim() != 1:
        raise ValueError("sequence_lengths must have shape [B].")
    if torch.any(sequence_lengths <= 0):
        raise ValueError("Every evaluated sequence must be non-empty.")
    lengths = sequence_lengths.to(dtype=torch.long)
    return torch.stack(
        (
            (lengths + 3) // 4,
            (lengths + 1) // 2,
            (3 * lengths + 3) // 4,
            lengths,
        ),
        dim=1,
    )


def clone_interaction(interaction):
    if not isinstance(interaction, Interaction):
        raise TypeError(
            "Expected recbole.data.interaction.Interaction, got {}.".format(
                type(interaction).__name__
            )
        )
    cloned = {}
    for name, value in interaction.interaction.items():
        if torch.is_tensor(value):
            cloned[name] = value.clone()
        else:
            cloned[name] = copy.deepcopy(value)
    return Interaction(cloned)


def build_prefix_interaction(
    interaction,
    item_sequence_field,
    behavior_sequence_field,
    length_field,
    prefix_lengths,
):
    prefix_interaction = clone_interaction(interaction)
    item_sequence = prefix_interaction[item_sequence_field]
    behavior_sequence = prefix_interaction[behavior_sequence_field]
    if item_sequence.dim() != 2 or behavior_sequence.shape != item_sequence.shape:
        raise ValueError(
            "Item and behavior sequences must both have shape [B, L]."
        )
    if prefix_lengths.shape != item_sequence.shape[:1]:
        raise ValueError("prefix_lengths must have shape [B].")

    positions = torch.arange(item_sequence.size(1)).unsqueeze(0)
    keep = positions < prefix_lengths.unsqueeze(1).cpu()
    prefix_interaction[item_sequence_field] = item_sequence.masked_fill(
        ~keep, 0
    )
    prefix_interaction[behavior_sequence_field] = (
        behavior_sequence.masked_fill(~keep, 0)
    )
    prefix_interaction[length_field] = prefix_lengths.to(
        device=prefix_interaction[length_field].device,
        dtype=prefix_interaction[length_field].dtype,
    )
    return prefix_interaction


def validate_right_padded_sequences(item_sequence, sequence_lengths):
    if item_sequence.dim() != 2 or sequence_lengths.dim() != 1:
        raise ValueError("Expected item_sequence [B,L] and lengths [B].")
    positions = torch.arange(item_sequence.size(1)).unsqueeze(0)
    valid = positions < sequence_lengths.cpu().unsqueeze(1)
    if torch.any(item_sequence.cpu()[valid] == 0):
        raise RuntimeError(
            "A padding item appears inside a declared sequence. The prefix "
            "script assumes RecBole's right-padded sequential layout."
        )
    if torch.any(item_sequence.cpu()[~valid] != 0):
        raise RuntimeError(
            "A non-padding item appears after item_length. The prefix script "
            "assumes RecBole's right-padded sequential layout."
        )


def empty_metric_accumulator():
    return {
        label: {
            "sample_count": 0,
            "prefix_length_sum": 0.0,
            "hit_sum": 0.0,
            "ndcg_sum": 0.0,
            "mrr_sum": 0.0,
        }
        for label in PREFIX_LABELS
    }


def update_topk_metrics(accumulator, scores, positive_u, positive_i):
    if scores.dim() != 2:
        raise ValueError("Full-sort scores must have shape [B, item_num].")
    positive_u = torch.as_tensor(
        positive_u, device=scores.device, dtype=torch.long
    ).reshape(-1)
    positive_i = torch.as_tensor(
        positive_i, device=scores.device, dtype=torch.long
    ).reshape(-1)
    if positive_u.numel() != positive_i.numel():
        raise ValueError("positive_u and positive_i have different lengths.")
    if torch.any(positive_i <= 0):
        raise ValueError("A positive target uses padding item ID zero.")

    evaluated_scores = scores.index_select(0, positive_u)
    effective_topk = min(TOPK, scores.size(1) - 1)
    top_items = torch.topk(
        evaluated_scores, k=effective_topk, dim=1
    ).indices
    matches = top_items.eq(positive_i.unsqueeze(1))
    hits = matches.any(dim=1)
    ranks = matches.to(torch.int64).argmax(dim=1) + 1
    ranks = ranks.to(torch.float64)
    hit_values = hits.to(torch.float64)

    accumulator["sample_count"] += int(hits.numel())
    accumulator["hit_sum"] += float(hit_values.sum().item())
    accumulator["mrr_sum"] += float(
        (hit_values / ranks).sum().item()
    )
    accumulator["ndcg_sum"] += float(
        (hit_values / torch.log2(ranks + 1.0)).sum().item()
    )


def finalize_metrics(accumulators):
    result = OrderedDict()
    for label in PREFIX_LABELS:
        current = accumulators[label]
        count = current["sample_count"]
        if count <= 0:
            raise RuntimeError(f"No samples were evaluated at prefix {label}%.")
        result[label] = {
            "prefix_ratio": float(label) / 100.0,
            "sample_count": count,
            "mean_prefix_length": current["prefix_length_sum"] / count,
            "hit@10": current["hit_sum"] / count,
            "ndcg@10": current["ndcg_sum"] / count,
            "mrr@10": current["mrr_sum"] / count,
        }
    return result


@torch.no_grad()
def evaluate_four_prefixes(model, test_data, config):
    model.eval()
    device = config["device"]
    item_num = int(test_data.dataset.item_num)
    item_sequence_field = (
        config["ITEM_ID_FIELD"] + config["LIST_SUFFIX"]
    )
    behavior_sequence_field = config["BEHAVIOR_SEQ_FIELD"]
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    accumulators = empty_metric_accumulator()

    for batched_data in test_data:
        if not isinstance(batched_data, (tuple, list)) or len(batched_data) != 4:
            raise TypeError(
                "Expected FullSortEvalDataLoader batches with four entries."
            )
        interaction, history_index, positive_u, positive_i = batched_data
        if history_index is not None:
            raise RuntimeError(
                "This script expects RecBole's sequential full-sort loader, "
                "whose history_index is None."
            )

        item_sequence = interaction[item_sequence_field]
        sequence_lengths = interaction[length_field].to(torch.long)
        validate_right_padded_sequences(item_sequence, sequence_lengths)
        prefix_lengths = four_prefix_lengths(sequence_lengths)

        for prefix_index, label in enumerate(PREFIX_LABELS):
            current_lengths = prefix_lengths[:, prefix_index]
            prefix_interaction = build_prefix_interaction(
                interaction=interaction,
                item_sequence_field=item_sequence_field,
                behavior_sequence_field=behavior_sequence_field,
                length_field=length_field,
                prefix_lengths=current_lengths,
            )
            scores = model.full_sort_predict(prefix_interaction.to(device))
            scores = scores.view(-1, item_num)
            scores[:, 0] = -float("inf")
            update_topk_metrics(
                accumulators[label], scores, positive_u, positive_i
            )
            accumulators[label]["prefix_length_sum"] += float(
                current_lengths.to(torch.float64).sum().item()
            )

    return finalize_metrics(accumulators)


def normalize_result(result):
    return {str(name).lower(): float(value) for name, value in result.items()}


def check_full_prefix_consistency(
    reference_test_result, prefix_metrics, tolerance
):
    normalized_reference = normalize_result(reference_test_result)
    full_prefix = prefix_metrics["100"]
    differences = {}
    for metric in ("hit@10", "ndcg@10", "mrr@10"):
        if metric not in normalized_reference:
            raise KeyError(
                f"Trainer.evaluate did not return required metric {metric}."
            )
        differences[metric] = abs(
            normalized_reference[metric] - full_prefix[metric]
        )
    maximum_difference = max(differences.values())
    if maximum_difference > tolerance:
        raise RuntimeError(
            "100% prefix metrics disagree with Trainer.evaluate: "
            f"differences={differences}, tolerance={tolerance}."
        )
    return {
        "passed": True,
        "tolerance": float(tolerance),
        "absolute_differences": differences,
    }


def run_method(args, method_name, specification, teacher_paths):
    validate_required_files(method_name, teacher_paths)
    config = build_config(
        args=args,
        method_name=method_name,
        specification=specification,
        teacher_paths=teacher_paths,
    )
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    init_seed(
        config["seed"] + config["local_rank"],
        config["reproducibility"],
    )
    model = specification["model_class"](
        config, train_data.dataset
    ).to(config["device"])
    trainer, checkpoint_information, best_valid_result = train_or_load(
        args=args,
        method_name=method_name,
        specification=specification,
        config=config,
        train_data=train_data,
        valid_data=valid_data,
        model=model,
    )

    # The model already contains the selected checkpoint.  Avoid asking
    # Trainer.evaluate to load a second, possibly differently named file.
    reference_test_result = trainer.evaluate(
        test_data,
        load_best_model=False,
        show_progress=config["show_progress"],
    )
    prefix_metrics = evaluate_four_prefixes(
        model=model,
        test_data=test_data,
        config=config,
    )
    consistency = check_full_prefix_consistency(
        reference_test_result=reference_test_result,
        prefix_metrics=prefix_metrics,
        tolerance=args.full_prefix_tolerance,
    )

    return {
        "method": specification["display_name"],
        "student_seed": int(args.seed),
        "teacher_seed": int(args.teacher_seed),
        "checkpoint": checkpoint_information,
        "best_valid_result_from_current_training": best_valid_result,
        "reference_full_test": normalize_result(reference_test_result),
        "prefix_metrics": prefix_metrics,
        "full_prefix_consistency": consistency,
    }


def release_cuda_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def default_output_paths(args):
    base_name = (
        f"mbht_teacher{args.teacher_seed}_tmall_student{args.seed}_"
        "rce_dped_prefixes"
    )
    output_directory = Path("./prefix_evaluation_results")
    json_path = Path(args.output_json) if args.output_json else (
        output_directory / f"{base_name}.json"
    )
    csv_path = Path(args.output_csv) if args.output_csv else (
        output_directory / f"{base_name}.csv"
    )
    return json_path, csv_path


def write_csv(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "student_seed",
        "teacher_seed",
        "checkpoint_source",
        "checkpoint_path",
        "prefix",
        "prefix_ratio",
        "sample_count",
        "mean_prefix_length",
        "hit@10",
        "ndcg@10",
        "mrr@10",
    ]
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for method_result in results.values():
            for prefix, metrics in method_result["prefix_metrics"].items():
                writer.writerow(
                    {
                        "method": method_result["method"],
                        "student_seed": method_result["student_seed"],
                        "teacher_seed": method_result["teacher_seed"],
                        "checkpoint_source": method_result["checkpoint"][
                            "source"
                        ],
                        "checkpoint_path": method_result["checkpoint"][
                            "path"
                        ],
                        "prefix": prefix,
                        **metrics,
                    }
                )


def print_summary(results, json_path, csv_path):
    print("\nFour-prefix full-sort evaluation")
    print("=" * 72)
    for method_result in results.values():
        print(
            "{} | checkpoint={} | source={}".format(
                method_result["method"],
                method_result["checkpoint"]["path"],
                method_result["checkpoint"]["source"],
            )
        )
        for prefix, metrics in method_result["prefix_metrics"].items():
            print(
                "  {:>3}%: H@10={:.6f}, NDCG@10={:.6f}, "
                "MRR@10={:.6f}, n={}".format(
                    prefix,
                    metrics["hit@10"],
                    metrics["ndcg@10"],
                    metrics["mrr@10"],
                    metrics["sample_count"],
                )
            )
    print(f"JSON: {json_path}")
    print(f"CSV : {csv_path}")


def main():
    args = get_args()
    if args.full_prefix_tolerance < 0:
        raise ValueError("full_prefix_tolerance cannot be negative.")
    for name in (
        "rce_kd_weight",
        "trajectory_weight",
        "prefix_distribution_weight",
        "direction_trajectory_weight",
        "magnitude_trajectory_weight",
    ):
        if getattr(args, name) < 0:
            raise ValueError(f"{name} cannot be negative.")

    teacher_paths = resolve_teacher_paths(args)
    results = OrderedDict()
    for method_name, specification in method_specifications().items():
        print("\n" + "#" * 72)
        print(f"Preparing {specification['display_name']}")
        print("#" * 72)
        results[method_name] = run_method(
            args=args,
            method_name=method_name,
            specification=specification,
            teacher_paths=teacher_paths,
        )
        release_cuda_memory()

    payload = {
        "schema_version": 1,
        "experiment": "MBHT_to_P3_Tmall_four_prefix_full_sort",
        "protocol": {
            "split": "test",
            "prefix_definition": "ceil(L/4),ceil(L/2),ceil(3L/4),L",
            "prefix_labels": list(PREFIX_LABELS),
            "fixed_target": "original final next-item target",
            "catalog": "full catalog",
            "history_mask": (
                "none, matching RecBole sequential full-sort evaluation"
            ),
            "checkpoint_selection": "Valid NDCG@10 only",
            "test_prefix_metrics_used_for_model_selection": False,
        },
        "hyper_parameters": {
            "rce_kd_weight": args.rce_kd_weight,
            "trajectory_weight": args.trajectory_weight,
            "prefix_distribution_temperature": (
                args.prefix_distribution_temperature
            ),
            "prefix_distribution_weight": (
                args.prefix_distribution_weight
            ),
            "evolution_temperature": args.evolution_temperature,
            "direction_trajectory_weight": (
                args.direction_trajectory_weight
            ),
            "magnitude_trajectory_weight": (
                args.magnitude_trajectory_weight
            ),
            "magnitude_smooth_l1_beta": (
                args.magnitude_smooth_l1_beta
            ),
        },
        "teacher_artifacts": teacher_paths,
        "results": results,
    }

    json_path, csv_path = default_output_paths(args)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_csv(csv_path, results)
    print_summary(results, json_path, csv_path)


if __name__ == "__main__":
    main()
