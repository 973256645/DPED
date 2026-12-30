"""Evaluate paired RCE-KD and DPED checkpoints by input-history length.

The script is evaluation-only: both student checkpoints are required and a
missing path fails immediately.  It reuses the original RecBole test split and
full-catalog ranking protocol, then partitions every valid test sample exactly
once according to the model-visible ``item_length`` after dataset truncation.
"""

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import torch

from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import init_logger, init_seed

import run_mbht_tmall_rce_dped_prefix_evaluation as legacy


TOPK = 10


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected true/false or 1/0.")


def get_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate one paired RCE-KD/DPED student seed in fixed "
            "model-input-length groups without training."
        )
    )
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--teacher_seed", type=int, default=2022)
    parser.add_argument("--rce_checkpoint", type=str, required=True)
    parser.add_argument("--dped_checkpoint", type=str, required=True)
    parser.add_argument(
        "--length_boundaries",
        type=int,
        nargs="+",
        default=[20, 50, 100],
        help=(
            "Inclusive upper bounds before the final MAX_ITEM_LIST_LENGTH "
            "group. Defaults to 20 50 100."
        ),
    )

    parser.add_argument("--teacher_topk_path", type=str, default=None)
    parser.add_argument("--teacher_trajectory_path", type=str, default=None)
    parser.add_argument(
        "--teacher_unified_prefix_topk_path", type=str, default=None
    )
    parser.add_argument("--teacher_item_embedding_path", type=str, default=None)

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

    parser.add_argument("--show_progress", type=parse_bool, default=False)
    parser.add_argument(
        "--reference_tolerance",
        type=float,
        default=5e-4,
        help=(
            "Maximum difference between recomputed overall metrics and "
            "RecBole Trainer.evaluate (which may round its output)."
        ),
    )
    parser.add_argument(
        "--generated_checkpoint_dir",
        type=str,
        default="./saved_prefix_evaluation",
        help="Compatibility setting only; this script never writes checkpoints.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="./sequence_length_group_results/seed_result.json",
    )
    parser.add_argument("--output_csv", type=str, default=None)
    parser.add_argument("--output_tex", type=str, default=None)
    return parser.parse_args()


def full_target_by_row(batch_size, positive_u, positive_i):
    positive_u = positive_u.detach().to("cpu", torch.long).reshape(-1)
    positive_i = positive_i.detach().to("cpu", torch.long).reshape(-1)
    if positive_u.numel() != batch_size or positive_i.numel() != batch_size:
        raise ValueError(
            "Length-group evaluation requires exactly one positive target "
            "per sequential test row."
        )
    sorted_rows = torch.sort(positive_u).values
    if not torch.equal(sorted_rows, torch.arange(batch_size)):
        raise ValueError("positive_u is not a permutation of batch rows.")
    targets = torch.empty(batch_size, dtype=torch.long)
    targets.scatter_(0, positive_u, positive_i)
    if torch.any(targets <= 0):
        raise ValueError("A test target uses padding item zero.")
    return targets


def build_groups(maximum_length, boundaries):
    boundaries = [int(value) for value in boundaries]
    if maximum_length <= 0:
        raise ValueError("MAX_ITEM_LIST_LENGTH must be positive.")
    if not boundaries:
        raise ValueError("At least one fixed length boundary is required.")
    if boundaries != sorted(set(boundaries)):
        raise ValueError("length_boundaries must be strictly increasing.")
    if boundaries[0] <= 0 or boundaries[-1] >= maximum_length:
        raise ValueError(
            "Every length boundary must be positive and smaller than "
            f"MAX_ITEM_LIST_LENGTH={maximum_length}."
        )
    groups = []
    lower = 1
    for upper in boundaries + [maximum_length]:
        groups.append(
            {
                "label": f"{lower}-{upper}",
                "lower": lower,
                "upper": upper,
            }
        )
        lower = upper + 1
    return groups


def empty_accumulator(group):
    return {
        "label": group["label"],
        "lower": int(group["lower"]),
        "upper": int(group["upper"]),
        "sample_count": 0,
        "observed_min_length": None,
        "observed_max_length": None,
        "hit_sum": 0.0,
        "ndcg_sum": 0.0,
        "mrr_sum": 0.0,
    }


def per_sample_metrics(scores, targets):
    if scores.dim() != 2:
        raise ValueError("Full-sort scores must have shape [B, item_num].")
    if targets.shape != scores.shape[:1]:
        raise ValueError("Target shape disagrees with full-sort scores.")
    if scores.size(1) < TOPK:
        raise ValueError("The item vocabulary is smaller than Top-10.")
    top_items = torch.topk(
        scores, k=TOPK, dim=1, largest=True, sorted=True
    ).indices
    matches = top_items.eq(targets.to(scores.device).unsqueeze(1))
    hit = matches.any(dim=1)
    first_position = matches.to(torch.int64).argmax(dim=1) + 1
    rank = torch.where(hit, first_position, torch.ones_like(first_position))
    hit_float = hit.to(torch.float64)
    ndcg = hit_float / torch.log2(rank.to(torch.float64) + 1.0)
    mrr = hit_float / rank.to(torch.float64)
    return hit_float.cpu(), ndcg.cpu(), mrr.cpu()


def update_accumulator(accumulator, mask, lengths, hit, ndcg, mrr):
    selected_lengths = lengths[mask].to(torch.long)
    count = int(selected_lengths.numel())
    if count == 0:
        return
    accumulator["sample_count"] += count
    current_min = int(selected_lengths.min().item())
    current_max = int(selected_lengths.max().item())
    accumulator["observed_min_length"] = (
        current_min
        if accumulator["observed_min_length"] is None
        else min(accumulator["observed_min_length"], current_min)
    )
    accumulator["observed_max_length"] = (
        current_max
        if accumulator["observed_max_length"] is None
        else max(accumulator["observed_max_length"], current_max)
    )
    accumulator["hit_sum"] += float(hit[mask].sum().item())
    accumulator["ndcg_sum"] += float(ndcg[mask].sum().item())
    accumulator["mrr_sum"] += float(mrr[mask].sum().item())


def finalize_accumulator(accumulator):
    count = int(accumulator["sample_count"])
    result = {
        "label": accumulator["label"],
        "configured_range": [accumulator["lower"], accumulator["upper"]],
        "observed_range": (
            None
            if count == 0
            else [
                int(accumulator["observed_min_length"]),
                int(accumulator["observed_max_length"]),
            ]
        ),
        "sample_count": count,
    }
    if count == 0:
        result.update({"hit@10": None, "ndcg@10": None, "mrr@10": None})
    else:
        result.update(
            {
                "hit@10": accumulator["hit_sum"] / count,
                "ndcg@10": accumulator["ndcg_sum"] / count,
                "mrr@10": accumulator["mrr_sum"] / count,
            }
        )
    return result


def group_memberships(lengths, groups):
    memberships = torch.stack(
        [
            (lengths >= group["lower"]) & (lengths <= group["upper"])
            for group in groups
        ],
        dim=1,
    )
    assignment_count = memberships.to(torch.int64).sum(dim=1)
    if torch.any(assignment_count == 0):
        bad_lengths = lengths[assignment_count == 0][:10].tolist()
        raise RuntimeError(
            f"Some valid test samples are not covered by a group: {bad_lengths}"
        )
    if torch.any(assignment_count > 1):
        bad_lengths = lengths[assignment_count > 1][:10].tolist()
        raise RuntimeError(
            f"Length groups overlap for test samples: {bad_lengths}"
        )
    return memberships


def normalize_result(result):
    return {str(name).lower(): float(value) for name, value in result.items()}


def compare_reference(reference_result, overall_result, tolerance):
    reference = normalize_result(reference_result)
    differences = {}
    for metric in ("hit@10", "ndcg@10", "mrr@10"):
        if metric not in reference:
            raise KeyError(f"Trainer.evaluate did not return {metric}.")
        differences[metric] = abs(reference[metric] - overall_result[metric])
    if max(differences.values()) > tolerance:
        raise RuntimeError(
            "Grouped evaluator disagrees with Trainer.evaluate: "
            f"differences={differences}, tolerance={tolerance}."
        )
    return {
        "passed": True,
        "tolerance": float(tolerance),
        "absolute_differences": differences,
        "trainer_result": reference,
    }


def validate_checkpoint_identity(checkpoint_path, expected_seed, teacher_seed):
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(f"Invalid checkpoint structure: {checkpoint_path}")
    stored_seed = legacy.checkpoint_config_value(checkpoint, "seed")
    if stored_seed is None:
        raise ValueError(
            "Checkpoint metadata does not record the student seed, so paired "
            f"seed identity cannot be verified: {checkpoint_path}"
        )
    if int(stored_seed) != int(expected_seed):
        raise ValueError(
            f"Student seed mismatch for {checkpoint_path}: stored="
            f"{stored_seed}, requested={expected_seed}."
        )
    stored_teacher_seed = legacy.checkpoint_config_value(
        checkpoint, "teacher_seed"
    )
    if stored_teacher_seed is None:
        raise ValueError(
            "Checkpoint metadata does not record teacher_seed, so the fixed "
            f"teacher identity cannot be verified: {checkpoint_path}"
        )
    if int(stored_teacher_seed) != int(teacher_seed):
        raise ValueError(
            f"Teacher seed mismatch for {checkpoint_path}: stored="
            f"{stored_teacher_seed}, requested={teacher_seed}."
        )
    return {
        "student_seed": int(stored_seed),
        "teacher_seed": int(stored_teacher_seed),
    }


@torch.no_grad()
def evaluate_groups(model, test_data, config, groups):
    model.eval()
    device = config["device"]
    item_field = config["ITEM_ID_FIELD"]
    item_sequence_field = item_field + config["LIST_SUFFIX"]
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    sample_id_field = config["USER_ID_FIELD"]
    item_num = int(test_data.dataset.item_num)
    accumulators = [empty_accumulator(group) for group in groups]
    overall = {
        "sample_count": 0,
        "hit_sum": 0.0,
        "ndcg_sum": 0.0,
        "mrr_sum": 0.0,
    }
    audit = {
        "processed_samples": 0,
        "membership_assignments": 0,
        "uncovered_samples": 0,
        "multiply_assigned_samples": 0,
        "sequence_padding_mismatch_count": 0,
        "sample_id_sum": 0,
        "sample_id_square_sum": 0,
        "target_id_sum": 0,
        "target_id_square_sum": 0,
        "length_sum": 0,
        "length_square_sum": 0,
    }

    for batched_data in test_data:
        if not isinstance(batched_data, (tuple, list)) or len(batched_data) != 4:
            raise TypeError("Expected FullSortEvalDataLoader four-part batches.")
        interaction, history_index, positive_u, positive_i = batched_data
        if history_index is not None:
            raise RuntimeError(
                "The established sequential full-sort protocol is expected "
                "to return history_index=None; refusing to change the original "
                "history-item filtering rule."
            )
        item_sequence = interaction[item_sequence_field]
        lengths = interaction[length_field].detach().cpu().to(torch.long)
        sample_ids = interaction[sample_id_field].detach().cpu().to(torch.long)
        targets = full_target_by_row(
            batch_size=item_sequence.size(0),
            positive_u=positive_u,
            positive_i=positive_i,
        )
        if item_field in interaction and not torch.equal(
            interaction[item_field].detach().cpu().to(torch.long), targets
        ):
            raise ValueError("Interaction targets disagree with evaluator targets.")

        nonpadding_counts = (item_sequence != 0).sum(dim=1).to(torch.long)
        mismatch = nonpadding_counts != lengths
        audit["sequence_padding_mismatch_count"] += int(mismatch.sum().item())
        if torch.any(mismatch):
            raise RuntimeError(
                "item_length disagrees with the non-padding model input."
            )
        memberships = group_memberships(lengths, groups)
        assignment_count = memberships.to(torch.int64).sum(dim=1)
        audit["uncovered_samples"] += int((assignment_count == 0).sum().item())
        audit["multiply_assigned_samples"] += int(
            (assignment_count > 1).sum().item()
        )
        audit["membership_assignments"] += int(assignment_count.sum().item())

        scores = model.full_sort_predict(interaction.to(device))
        scores = scores.view(-1, item_num)
        scores[:, 0] = -float("inf")
        hit, ndcg, mrr = per_sample_metrics(scores, targets)

        for index, accumulator in enumerate(accumulators):
            update_accumulator(
                accumulator=accumulator,
                mask=memberships[:, index],
                lengths=lengths,
                hit=hit,
                ndcg=ndcg,
                mrr=mrr,
            )
        batch_size = int(lengths.numel())
        overall["sample_count"] += batch_size
        overall["hit_sum"] += float(hit.sum().item())
        overall["ndcg_sum"] += float(ndcg.sum().item())
        overall["mrr_sum"] += float(mrr.sum().item())

        sample_ids_64 = sample_ids.to(torch.int64)
        targets_64 = targets.to(torch.int64)
        lengths_64 = lengths.to(torch.int64)
        audit["processed_samples"] += batch_size
        audit["sample_id_sum"] += int(sample_ids_64.sum().item())
        audit["sample_id_square_sum"] += int(sample_ids_64.square().sum().item())
        audit["target_id_sum"] += int(targets_64.sum().item())
        audit["target_id_square_sum"] += int(targets_64.square().sum().item())
        audit["length_sum"] += int(lengths_64.sum().item())
        audit["length_square_sum"] += int(lengths_64.square().sum().item())

    group_results = [finalize_accumulator(value) for value in accumulators]
    total_group_samples = sum(row["sample_count"] for row in group_results)
    if total_group_samples != overall["sample_count"]:
        raise RuntimeError(
            "Length groups do not cover the full evaluated sample set exactly."
        )
    if audit["membership_assignments"] != overall["sample_count"]:
        raise RuntimeError("A test sample was not assigned to exactly one group.")
    if audit["uncovered_samples"] or audit["multiply_assigned_samples"]:
        raise RuntimeError("Length-group coverage or disjointness check failed.")

    count = overall["sample_count"]
    if count <= 0:
        raise RuntimeError("No test samples were evaluated.")
    overall_result = {
        "sample_count": count,
        "hit@10": overall["hit_sum"] / count,
        "ndcg@10": overall["ndcg_sum"] / count,
        "mrr@10": overall["mrr_sum"] / count,
    }
    for metric in ("hit@10", "ndcg@10", "mrr@10"):
        recomposed = sum(
            row[metric] * row["sample_count"]
            for row in group_results
            if row["sample_count"] > 0
        ) / count
        if not math.isclose(
            recomposed, overall_result[metric], rel_tol=0.0, abs_tol=1e-12
        ):
            raise RuntimeError(
                f"Grouped {metric} does not recompose to the overall metric."
            )
    return group_results, overall_result, audit


def run_method(
    args,
    method_name,
    specification,
    config,
    train_dataset,
    test_data,
    groups,
):
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = specification["model_class"](config, train_dataset).to(
        config["device"]
    )
    checkpoint_path = (
        args.rce_checkpoint if method_name == "rce_kd" else args.dped_checkpoint
    )
    checkpoint = legacy.load_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
        args=args,
        method_name=method_name,
    )
    trainer = Trainer(config, model)
    reference_result = trainer.evaluate(
        test_data,
        load_best_model=False,
        show_progress=config["show_progress"],
    )
    group_results, overall_result, audit = evaluate_groups(
        model=model,
        test_data=test_data,
        config=config,
        groups=groups,
    )
    consistency = compare_reference(
        reference_result=reference_result,
        overall_result=overall_result,
        tolerance=args.reference_tolerance,
    )
    result = {
        "method": method_name,
        "student_seed": int(args.seed),
        "checkpoint": checkpoint,
        "groups": group_results,
        "overall": overall_result,
        "trainer_consistency": consistency,
        "audit": audit,
    }
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def run(args):
    if args.reference_tolerance < 0:
        raise ValueError("reference_tolerance cannot be negative.")
    for checkpoint_path in (args.rce_checkpoint, args.dped_checkpoint):
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(
                "Required checkpoint does not exist; training was not "
                f"started: {checkpoint_path}"
            )
        validate_checkpoint_identity(
            checkpoint_path=Path(checkpoint_path),
            expected_seed=args.seed,
            teacher_seed=args.teacher_seed,
        )

    specifications = legacy.method_specifications()
    teacher_paths = legacy.resolve_teacher_paths(args)
    for method_name in specifications:
        legacy.validate_required_files(method_name, teacher_paths)
    configs = {
        method_name: legacy.build_config(
            args=args,
            method_name=method_name,
            specification=specification,
            teacher_paths=teacher_paths,
        )
        for method_name, specification in specifications.items()
    }
    reference_config = configs["dped"]
    maximum_length = int(reference_config["MAX_ITEM_LIST_LENGTH"])
    groups = build_groups(maximum_length, args.length_boundaries)
    init_seed(reference_config["seed"], reference_config["reproducibility"])
    init_logger(reference_config)
    dataset = create_dataset(reference_config)
    train_data, _, test_data = data_preparation(reference_config, dataset)

    method_results = {}
    for method_name in ("rce_kd", "dped"):
        method_results[method_name] = run_method(
            args=args,
            method_name=method_name,
            specification=specifications[method_name],
            config=configs[method_name],
            train_dataset=train_data.dataset,
            test_data=test_data,
            groups=groups,
        )

    rce_result = method_results["rce_kd"]
    dped_result = method_results["dped"]
    if rce_result["audit"] != dped_result["audit"]:
        raise RuntimeError(
            "RCE-KD and DPED were not evaluated on identical test samples, "
            "targets, lengths, and group assignments."
        )
    rce_counts = [row["sample_count"] for row in rce_result["groups"]]
    dped_counts = [row["sample_count"] for row in dped_result["groups"]]
    if rce_counts != dped_counts:
        raise RuntimeError("Paired methods have different group sample counts.")

    return {
        "protocol": {
            "dataset": str(reference_config["dataset"]),
            "split": "test",
            "student_seed": int(args.seed),
            "teacher_seed": int(args.teacher_seed),
            "ranking": "full catalog",
            "topk": TOPK,
            "history_item_filtering": (
                "unchanged from the established sequential full-sort "
                "protocol (history_index=None; padding item 0 excluded)"
            ),
            "length_basis": (
                "model-visible item_length after RecBole truncation/padding, "
                "not the pre-truncation raw history length"
            ),
            "maximum_model_input_length": maximum_length,
            "fixed_length_boundaries": list(args.length_boundaries),
            "groups": groups,
            "checkpoint_selection": "validation NDCG@10",
            "training_started": False,
        },
        "methods": method_results,
        "paired_audit": {
            "same_test_samples": True,
            "same_student_seed": True,
            "groups_disjoint": True,
            "groups_cover_all_valid_test_samples": True,
            "group_sample_counts": rce_counts,
            "total_sample_count": sum(rce_counts),
        },
    }


def write_outputs(output, args):
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    output_csv = (
        Path(args.output_csv)
        if args.output_csv
        else output_json.with_suffix(".csv")
    )
    output_tex = (
        Path(args.output_tex)
        if args.output_tex
        else output_json.with_suffix(".tex")
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_tex.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "student_seed",
        "length_group",
        "configured_lower",
        "configured_upper",
        "observed_min",
        "observed_max",
        "sample_count",
        "hit@10",
        "ndcg@10",
        "mrr@10",
    ]
    rows = []
    for method_name in ("rce_kd", "dped"):
        method_result = output["methods"][method_name]
        for group in method_result["groups"]:
            observed = group["observed_range"] or [None, None]
            rows.append(
                {
                    "method": method_name,
                    "student_seed": method_result["student_seed"],
                    "length_group": group["label"],
                    "configured_lower": group["configured_range"][0],
                    "configured_upper": group["configured_range"][1],
                    "observed_min": observed[0],
                    "observed_max": observed[1],
                    "sample_count": group["sample_count"],
                    "hit@10": group["hit@10"],
                    "ndcg@10": group["ndcg@10"],
                    "mrr@10": group["mrr@10"],
                }
            )
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    latex_lines = []
    for row in rows:
        display_method = "RCE-KD" if row["method"] == "rce_kd" else "DPED"
        if row["sample_count"] == 0:
            metric_cells = ("--", "--", "--")
        else:
            metric_cells = tuple(
                f"{float(row[metric]):.4f}"
                for metric in ("hit@10", "ndcg@10", "mrr@10")
            )
        latex_lines.append(
            "{} & {} & {} & {} & {} & {} \\\\".format(
                row["length_group"].replace("-", "--"),
                display_method,
                row["sample_count"],
                *metric_cells,
            )
        )
    output_tex.write_text("\n".join(latex_lines) + "\n", encoding="utf-8")
    return output_json, output_csv, output_tex


def main():
    args = get_args()
    output = run(args)
    paths = write_outputs(output, args)
    print("Sequence-length group evaluation completed without training.")
    print(
        "Length basis: model-visible item_length after truncation/padding, "
        "not raw pre-truncation length."
    )
    for path in paths:
        print(path.resolve())
    for method_name in ("rce_kd", "dped"):
        for row in output["methods"][method_name]["groups"]:
            print(
                method_name,
                row["label"],
                "n=",
                row["sample_count"],
                "HR@10=",
                row["hit@10"],
                "NDCG@10=",
                row["ndcg@10"],
                "MRR@10=",
                row["mrr@10"],
            )


if __name__ == "__main__":
    main()
