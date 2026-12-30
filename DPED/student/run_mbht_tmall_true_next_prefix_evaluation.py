"""Evaluate the real next item at multiple sequence prefixes.

For an original test instance with input history ``x_1, ..., x_L`` and final
target ``y``, the target at a prefix of length ``t`` is ``x_{t+1}`` when
``t < L`` and ``y`` when ``t == L``.  This differs from the earlier prefix
diagnostic, which retained ``y`` at every prefix.

The script is evaluation-only: both RCE-KD and DPED checkpoints are required.
It preserves the current RecBole sequential full-sort protocol: every item is
ranked, padding item zero is excluded, and no extra history mask is applied
when the loader returns ``history_index=None``.
"""

import argparse
import csv
import gc
import json
from collections import OrderedDict
from pathlib import Path

import torch

from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import init_logger, init_seed

import run_mbht_tmall_rce_dped_prefix_evaluation as legacy


PREFIX_LABELS = legacy.PREFIX_LABELS
TOPK = legacy.TOPK


def get_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate MBHT->P3 RCE-KD and DPED on the true next item at "
            "25/50/75/100% prefixes."
        )
    )
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--teacher_seed", type=int, default=2022)
    parser.add_argument("--rce_checkpoint", required=True)
    parser.add_argument("--dped_checkpoint", required=True)
    parser.add_argument(
        "--generated_checkpoint_dir",
        default="./saved_prefix_evaluation",
        help="Used only to construct the unchanged RecBole configuration.",
    )

    parser.add_argument("--teacher_topk_path", default=None)
    parser.add_argument("--teacher_trajectory_path", default=None)
    parser.add_argument(
        "--teacher_unified_prefix_topk_path",
        default=None,
    )
    parser.add_argument("--teacher_item_embedding_path", default=None)

    parser.add_argument("--rce_kd_weight", type=float, default=5.0)
    parser.add_argument("--trajectory_weight", type=float, default=1.0)
    parser.add_argument(
        "--prefix_distribution_temperature",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--prefix_distribution_weight",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--evolution_temperature",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--direction_trajectory_weight",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--magnitude_trajectory_weight",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--magnitude_smooth_l1_beta",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--show_progress",
        type=legacy.parse_bool,
        default=True,
    )
    parser.add_argument(
        "--full_prefix_tolerance",
        type=float,
        default=5e-4,
    )
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--output_csv", default=None)
    return parser.parse_args()


def full_target_by_row(batch_size, positive_u, positive_i):
    positive_u = torch.as_tensor(positive_u, dtype=torch.long).reshape(-1)
    positive_i = torch.as_tensor(positive_i, dtype=torch.long).reshape(-1)
    if positive_u.numel() != positive_i.numel():
        raise ValueError("positive_u and positive_i have different lengths.")
    row_counts = torch.zeros(batch_size, dtype=torch.long)
    row_counts.scatter_add_(
        0,
        positive_u.cpu(),
        torch.ones_like(positive_u, device="cpu"),
    )
    if torch.any(row_counts != 1):
        raise RuntimeError(
            "True-next evaluation requires exactly one positive target per "
            "sequential test row."
        )
    targets = torch.empty(batch_size, dtype=torch.long)
    targets.scatter_(0, positive_u.cpu(), positive_i.cpu())
    if torch.any(targets <= 0):
        raise ValueError("A full-sequence target uses padding item zero.")
    return targets


def true_next_targets(item_sequence, sequence_lengths, prefix_lengths, full_targets):
    """Return x[t] for t<L and the dataset target for t=L (zero based)."""
    if item_sequence.dim() != 2:
        raise ValueError("item_sequence must have shape [B, L_max].")
    if not (
        sequence_lengths.shape
        == prefix_lengths.shape
        == full_targets.shape
    ):
        raise ValueError("Lengths, prefixes, and targets must have shape [B].")
    use_internal_next = prefix_lengths < sequence_lengths
    safe_indices = prefix_lengths.clamp_max(item_sequence.size(1) - 1)
    internal_targets = item_sequence.gather(
        1, safe_indices.unsqueeze(1)
    ).squeeze(1)
    if torch.any(use_internal_next & (internal_targets == 0)):
        raise RuntimeError(
            "An internal true-next target points to padding; sequence lengths "
            "or right-padding semantics are inconsistent."
        )
    targets = torch.where(
        use_internal_next,
        internal_targets,
        full_targets,
    )
    if torch.any(targets <= 0):
        raise ValueError("A true-next target uses padding item zero.")
    return targets, use_internal_next


def empty_accumulators():
    return {
        label: {
            "sample_count": 0,
            "prefix_length_sum": 0,
            "internal_next_count": 0,
            "final_target_count": 0,
            "target_repeated_in_history_count": 0,
            "target_id_sum": 0,
            "target_id_square_sum": 0,
            "hit_sum": 0.0,
            "ndcg_sum": 0.0,
            "mrr_sum": 0.0,
        }
        for label in PREFIX_LABELS
    }


def update_metric_sums(accumulator, scores, targets):
    if scores.dim() != 2:
        raise ValueError("Full-sort scores must have shape [B, item_num].")
    targets = targets.to(device=scores.device, dtype=torch.long)
    if targets.numel() != scores.size(0):
        raise ValueError("Each score row must have exactly one target.")
    if torch.any(targets <= 0) or torch.any(targets >= scores.size(1)):
        raise ValueError("A true-next target is outside the item vocabulary.")
    effective_topk = min(TOPK, scores.size(1) - 1)
    top_items = torch.topk(scores, k=effective_topk, dim=1).indices
    matches = top_items.eq(targets.unsqueeze(1))
    hits = matches.any(dim=1)
    ranks = matches.to(torch.int64).argmax(dim=1) + 1
    hit_values = hits.to(torch.float64)
    ranks = ranks.to(torch.float64)
    accumulator["sample_count"] += int(targets.numel())
    accumulator["hit_sum"] += float(hit_values.sum().item())
    accumulator["mrr_sum"] += float((hit_values / ranks).sum().item())
    accumulator["ndcg_sum"] += float(
        (hit_values / torch.log2(ranks + 1.0)).sum().item()
    )


def finalize(accumulators):
    result = OrderedDict()
    for label in PREFIX_LABELS:
        current = accumulators[label]
        count = current["sample_count"]
        if count <= 0:
            raise RuntimeError(f"No samples were evaluated at {label}%.")
        result[label] = {
            "prefix_ratio": float(label) / 100.0,
            "sample_count": count,
            "mean_prefix_length": current["prefix_length_sum"] / count,
            "internal_next_count": current["internal_next_count"],
            "final_target_count": current["final_target_count"],
            "target_repeated_in_history_count": current[
                "target_repeated_in_history_count"
            ],
            "target_id_sum": current["target_id_sum"],
            "target_id_square_sum": current["target_id_square_sum"],
            "hit@10": current["hit_sum"] / count,
            "ndcg@10": current["ndcg_sum"] / count,
            "mrr@10": current["mrr_sum"] / count,
        }
    return result


@torch.no_grad()
def evaluate_true_next_prefixes(model, test_data, config):
    model.eval()
    device = config["device"]
    item_num = int(test_data.dataset.item_num)
    item_field = config["ITEM_ID_FIELD"]
    item_sequence_field = item_field + config["LIST_SUFFIX"]
    behavior_sequence_field = config["BEHAVIOR_SEQ_FIELD"]
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    accumulators = empty_accumulators()

    for batched_data in test_data:
        if not isinstance(batched_data, (tuple, list)) or len(batched_data) != 4:
            raise TypeError(
                "Expected FullSortEvalDataLoader batches with four entries."
            )
        interaction, history_index, positive_u, positive_i = batched_data
        if history_index is not None:
            raise RuntimeError(
                "The current sequential full-sort protocol is expected to "
                "return history_index=None. Applying the full-sequence history "
                "index to shorter prefixes would leak future interactions; "
                "evaluation stopped instead of changing the filtering rule."
            )

        item_sequence = interaction[item_sequence_field]
        sequence_lengths = interaction[length_field].to(torch.long)
        legacy.validate_right_padded_sequences(
            item_sequence,
            sequence_lengths,
        )
        full_targets = full_target_by_row(
            batch_size=item_sequence.size(0),
            positive_u=positive_u,
            positive_i=positive_i,
        )
        prefix_matrix = legacy.four_prefix_lengths(sequence_lengths)
        positions = torch.arange(item_sequence.size(1)).unsqueeze(0)

        for prefix_index, label in enumerate(PREFIX_LABELS):
            current_lengths = prefix_matrix[:, prefix_index]
            targets, internal_mask = true_next_targets(
                item_sequence=item_sequence,
                sequence_lengths=sequence_lengths,
                prefix_lengths=current_lengths,
                full_targets=full_targets,
            )
            prefix_interaction = legacy.build_prefix_interaction(
                interaction=interaction,
                item_sequence_field=item_sequence_field,
                behavior_sequence_field=behavior_sequence_field,
                length_field=length_field,
                prefix_lengths=current_lengths,
            )
            legacy.validate_right_padded_sequences(
                prefix_interaction[item_sequence_field],
                current_lengths,
            )
            prefix_behaviors = prefix_interaction[behavior_sequence_field]
            kept_positions = positions < current_lengths.unsqueeze(1).cpu()
            if torch.any(prefix_behaviors.cpu()[~kept_positions] != 0):
                raise RuntimeError(
                    "A future behavior remains visible after prefix truncation."
                )
            # full_sort_predict does not consume POS_ITEM_ID, but replacing it
            # makes the interaction semantically self-consistent and guards
            # against a future model implementation reading that field.
            prefix_interaction[item_field] = targets.to(
                device=prefix_interaction[item_field].device,
                dtype=prefix_interaction[item_field].dtype,
            )
            scores = model.full_sort_predict(prefix_interaction.to(device))
            scores = scores.view(-1, item_num)
            scores[:, 0] = -float("inf")
            update_metric_sums(accumulators[label], scores, targets)

            history_positions = positions < current_lengths.unsqueeze(1).cpu()
            repeated = (
                (item_sequence == targets.unsqueeze(1)) & history_positions
            ).any(dim=1)
            current = accumulators[label]
            current["prefix_length_sum"] += int(current_lengths.sum().item())
            current["internal_next_count"] += int(internal_mask.sum().item())
            current["final_target_count"] += int((~internal_mask).sum().item())
            current["target_repeated_in_history_count"] += int(
                repeated.sum().item()
            )
            targets_64 = targets.to(torch.int64)
            current["target_id_sum"] += int(targets_64.sum().item())
            current["target_id_square_sum"] += int(
                targets_64.square().sum().item()
            )

    return finalize(accumulators)


def target_audit(metrics):
    fields = (
        "sample_count",
        "mean_prefix_length",
        "internal_next_count",
        "final_target_count",
        "target_repeated_in_history_count",
        "target_id_sum",
        "target_id_square_sum",
    )
    return {
        label: {field: metrics[label][field] for field in fields}
        for label in PREFIX_LABELS
    }


def teacher_checkpoint_identity(model):
    store = getattr(model, "teacher_topk_store", None)
    metadata = getattr(store, "metadata", {})
    return {
        "teacher": str(metadata.get("teacher", "MBHT")),
        "seed": int(metadata.get("seed", -1)),
        "checkpoint": str(metadata.get("checkpoint", "")),
        "checkpoint_sha256": str(metadata.get("checkpoint_sha256", "")),
    }


def protocol_signature(config, args, teacher_identity):
    return {
        "dataset": str(config["dataset"]),
        "teacher_seed": int(args.teacher_seed),
        "teacher_identity": teacher_identity,
        "prefix_ratios": [0.25, 0.50, 0.75, 1.00],
        "target_rule": "x[t] when t<L; dataset target when t=L",
        "ranking": "full item vocabulary",
        "history_filter_rule": "RecBole sequential: history_index=None",
        "padding_item_filtered": True,
        "topk": TOPK,
        "valid_metric": str(config["valid_metric"]),
        "rce_kd_weight": float(config["rce_kd_weight"]),
        "trajectory_weight": float(args.trajectory_weight),
        "prefix_distribution_temperature": float(
            args.prefix_distribution_temperature
        ),
        "prefix_distribution_weight": float(
            args.prefix_distribution_weight
        ),
        "direction_trajectory_weight": float(
            args.direction_trajectory_weight
        ),
        "magnitude_trajectory_weight": float(
            args.magnitude_trajectory_weight
        ),
    }


def run_method(args, method_name, specification, teacher_paths):
    legacy.validate_required_files(method_name, teacher_paths)
    config = legacy.build_config(
        args=args,
        method_name=method_name,
        specification=specification,
        teacher_paths=teacher_paths,
    )
    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    dataset = create_dataset(config)
    train_data, _, test_data = data_preparation(config, dataset)
    init_seed(
        config["seed"] + config["local_rank"],
        config["reproducibility"],
    )
    model = specification["model_class"](
        config,
        train_data.dataset,
    ).to(config["device"])
    checkpoint_path = getattr(
        args,
        specification["checkpoint_argument"],
    )
    checkpoint = legacy.load_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
        args=args,
        method_name=method_name,
    )
    checkpoint["source"] = "provided_checkpoint"
    checkpoint["training_skipped"] = True

    trainer = Trainer(config, model)
    reference_test = trainer.evaluate(
        test_data,
        load_best_model=False,
        show_progress=config["show_progress"],
    )
    metrics = evaluate_true_next_prefixes(model, test_data, config)
    consistency = legacy.check_full_prefix_consistency(
        reference_test_result=reference_test,
        prefix_metrics=metrics,
        tolerance=args.full_prefix_tolerance,
    )
    teacher_identity = teacher_checkpoint_identity(model)
    if teacher_identity["seed"] != int(args.teacher_seed):
        raise ValueError(
            "Loaded teacher artifact seed does not match --teacher_seed."
        )
    result = {
        "method": specification["display_name"],
        "student_seed": int(args.seed),
        "teacher_seed": int(args.teacher_seed),
        "checkpoint": checkpoint,
        "reference_full_test": legacy.normalize_result(reference_test),
        "prefix_metrics": metrics,
        "target_audit": target_audit(metrics),
        "full_prefix_consistency": consistency,
        "protocol_signature": protocol_signature(
            config,
            args,
            teacher_identity,
        ),
    }
    del trainer, model, train_data, test_data, dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def default_paths(args):
    stem = (
        f"mbht_teacher{args.teacher_seed}_tmall_student{args.seed}_"
        "rce_dped_true_next_prefixes"
    )
    directory = Path("./true_next_prefix_evaluation_results")
    json_path = Path(args.output_json) if args.output_json else directory / (
        stem + ".json"
    )
    csv_path = Path(args.output_csv) if args.output_csv else directory / (
        stem + ".csv"
    )
    return json_path, csv_path


def write_csv(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "method",
        "student_seed",
        "teacher_seed",
        "checkpoint_path",
        "prefix",
        "prefix_ratio",
        "sample_count",
        "mean_prefix_length",
        "internal_next_count",
        "final_target_count",
        "target_repeated_in_history_count",
        "hit@10",
        "ndcg@10",
        "mrr@10",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method_result in results.values():
            for label, metrics in method_result["prefix_metrics"].items():
                writer.writerow(
                    {
                        "method": method_result["method"],
                        "student_seed": method_result["student_seed"],
                        "teacher_seed": method_result["teacher_seed"],
                        "checkpoint_path": method_result["checkpoint"]["path"],
                        "prefix": label,
                        **{
                            key: metrics[key]
                            for key in fields
                            if key in metrics
                        },
                    }
                )


def main():
    args = get_args()
    if args.full_prefix_tolerance < 0:
        raise ValueError("full_prefix_tolerance cannot be negative.")
    for checkpoint_path in (args.rce_checkpoint, args.dped_checkpoint):
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(
                f"Evaluation-only checkpoint does not exist: {checkpoint_path}"
            )

    teacher_paths = legacy.resolve_teacher_paths(args)
    results = OrderedDict()
    for method_name, specification in legacy.method_specifications().items():
        results[method_name] = run_method(
            args=args,
            method_name=method_name,
            specification=specification,
            teacher_paths=teacher_paths,
        )

    rce_result = results["rce_kd"]
    dped_result = results["dped"]
    if rce_result["target_audit"] != dped_result["target_audit"]:
        raise RuntimeError(
            "RCE-KD and DPED did not evaluate the same prefix targets."
        )
    if (
        rce_result["protocol_signature"]
        != dped_result["protocol_signature"]
    ):
        raise RuntimeError(
            "RCE-KD and DPED protocol signatures differ."
        )

    json_path, csv_path = default_paths(args)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(
            {
                "protocol": rce_result["protocol_signature"],
                "target_audit": rce_result["target_audit"],
                "methods": results,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    write_csv(csv_path, results)
    print("True-prefix next-item evaluation completed.")
    for method_result in results.values():
        print(method_result["method"])
        for label, metrics in method_result["prefix_metrics"].items():
            print(
                "  {}%: Hit@10={:.6f}, NDCG@10={:.6f}, "
                "MRR@10={:.6f}, n={}".format(
                    label,
                    metrics["hit@10"],
                    metrics["ndcg@10"],
                    metrics["mrr@10"],
                    metrics["sample_count"],
                )
            )
    print(f"JSON: {json_path}")
    print(f"CSV : {csv_path}")


if __name__ == "__main__":
    main()
