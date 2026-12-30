"""Run three paired seeds and summarize true-prefix next-item performance."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


PREFIXES = ("25", "50", "75", "100")
METHODS = ("rce_kd", "dped")
METRICS = ("hit@10", "ndcg@10", "mrr@10")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--teacher_seed", type=int, default=2022)
    parser.add_argument(
        "--student_seeds",
        type=int,
        nargs=3,
        default=(2021, 2023, 2024),
        metavar=("SEED1", "SEED2", "SEED3"),
    )
    parser.add_argument(
        "--runner",
        default="run_mbht_tmall_true_next_prefix_evaluation.py",
    )
    parser.add_argument(
        "--rce_checkpoint_template",
        default=(
            "./saved_prefix_evaluation/rce_kd/"
            "rce_kd_mbht_teacher{teacher_seed}_tmall_student{seed}.pth"
        ),
    )
    parser.add_argument(
        "--dped_checkpoint_template",
        default=(
            "./saved_prefix_evaluation/dped/"
            "dped_mbht_teacher{teacher_seed}_tmall_student{seed}.pth"
        ),
    )
    parser.add_argument(
        "--output_dir",
        default="true_next_prefix_evaluation_results",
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
        "--direction_trajectory_weight",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--magnitude_trajectory_weight",
        type=float,
        default=0.0,
    )
    parser.add_argument("--show_progress", default="true")
    parser.add_argument("--skip_completed", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def checkpoint_path(template, teacher_seed, seed):
    return template.format(teacher_seed=teacher_seed, seed=seed)


def run_seed(args, seed, output_json, output_csv):
    rce_checkpoint = checkpoint_path(
        args.rce_checkpoint_template,
        args.teacher_seed,
        seed,
    )
    dped_checkpoint = checkpoint_path(
        args.dped_checkpoint_template,
        args.teacher_seed,
        seed,
    )
    command = [
        sys.executable,
        args.runner,
        "--gpu_id",
        str(args.gpu_id),
        "--seed",
        str(seed),
        "--teacher_seed",
        str(args.teacher_seed),
        "--rce_checkpoint",
        rce_checkpoint,
        "--dped_checkpoint",
        dped_checkpoint,
        "--rce_kd_weight",
        str(args.rce_kd_weight),
        "--trajectory_weight",
        str(args.trajectory_weight),
        "--prefix_distribution_temperature",
        str(args.prefix_distribution_temperature),
        "--prefix_distribution_weight",
        str(args.prefix_distribution_weight),
        "--direction_trajectory_weight",
        str(args.direction_trajectory_weight),
        "--magnitude_trajectory_weight",
        str(args.magnitude_trajectory_weight),
        "--show_progress",
        str(args.show_progress),
        "--output_json",
        str(output_json),
        "--output_csv",
        str(output_csv),
    ]
    optional_paths = {
        "--teacher_topk_path": args.teacher_topk_path,
        "--teacher_trajectory_path": args.teacher_trajectory_path,
        "--teacher_unified_prefix_topk_path": (
            args.teacher_unified_prefix_topk_path
        ),
        "--teacher_item_embedding_path": args.teacher_item_embedding_path,
    }
    for flag, value in optional_paths.items():
        if value is not None:
            command.extend((flag, value))
    print("RUN:", " ".join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, check=True)


def verify_records(records, expected_seeds):
    if [record["methods"]["rce_kd"]["student_seed"] for record in records] != list(
        expected_seeds
    ):
        raise RuntimeError("Result files do not match the requested seed order.")
    protocol = records[0]["protocol"]
    target_audit = records[0]["target_audit"]
    for record in records[1:]:
        if record["protocol"] != protocol:
            raise RuntimeError("Protocol changed across student seeds.")
        if record["target_audit"] != target_audit:
            raise RuntimeError("True-prefix targets changed across student seeds.")
    for record in records:
        rce_seed = record["methods"]["rce_kd"]["student_seed"]
        dped_seed = record["methods"]["dped"]["student_seed"]
        if rce_seed != dped_seed:
            raise RuntimeError("RCE-KD and DPED student seeds are not paired.")
        for method in METHODS:
            if not record["methods"][method]["full_prefix_consistency"]["passed"]:
                raise RuntimeError("A 100% prefix consistency check failed.")


def summarize(records):
    rows = []
    for prefix in PREFIXES:
        for method in METHODS:
            row = {
                "prefix": prefix,
                "prefix_ratio": float(prefix) / 100.0,
                "method": method,
                "student_seeds": [
                    record["methods"][method]["student_seed"]
                    for record in records
                ],
            }
            first_metrics = records[0]["methods"][method]["prefix_metrics"][
                prefix
            ]
            row["sample_count"] = first_metrics["sample_count"]
            row["mean_prefix_length"] = first_metrics["mean_prefix_length"]
            row["internal_next_count"] = first_metrics[
                "internal_next_count"
            ]
            row["final_target_count"] = first_metrics["final_target_count"]
            row["target_repeated_in_history_count"] = first_metrics[
                "target_repeated_in_history_count"
            ]
            for metric in METRICS:
                values = [
                    record["methods"][method]["prefix_metrics"][prefix][
                        metric
                    ]
                    for record in records
                ]
                row[metric] = {
                    "values": values,
                    "mean": statistics.mean(values),
                    "sample_std": statistics.stdev(values),
                }
            rows.append(row)

    gains = []
    for prefix in PREFIXES:
        rce = next(
            row
            for row in rows
            if row["prefix"] == prefix and row["method"] == "rce_kd"
        )
        dped = next(
            row
            for row in rows
            if row["prefix"] == prefix and row["method"] == "dped"
        )
        gains.append(
            {
                "prefix": prefix,
                **{
                    metric: (
                        (dped[metric]["mean"] - rce[metric]["mean"])
                        / rce[metric]["mean"]
                        * 100.0
                    )
                    for metric in METRICS
                },
            }
        )
    return rows, gains


def write_outputs(output_dir, records, rows, gains):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = output_dir / "true_next_prefix_summary.json"
    summary_csv = output_dir / "true_next_prefix_summary.csv"
    latex_path = output_dir / "true_next_prefix_rows.tex"

    summary_json.write_text(
        json.dumps(
            {
                "protocol": records[0]["protocol"],
                "target_audit": records[0]["target_audit"],
                "rows": rows,
                "dped_relative_gain_percent": gains,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Prefix",
                "Method",
                "Sample count",
                "Mean prefix length",
                "HR@10 mean",
                "HR@10 sample std",
                "NDCG@10 mean",
                "NDCG@10 sample std",
                "MRR@10 mean",
                "MRR@10 sample std",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["prefix"],
                    row["method"],
                    row["sample_count"],
                    row["mean_prefix_length"],
                    row["hit@10"]["mean"],
                    row["hit@10"]["sample_std"],
                    row["ndcg@10"]["mean"],
                    row["ndcg@10"]["sample_std"],
                    row["mrr@10"]["mean"],
                    row["mrr@10"]["sample_std"],
                ]
            )

    labels = {"rce_kd": "RCE-KD", "dped": "DPED"}
    lines = []
    for row in rows:
        lines.append(
            "{}\\% & {} & ${:.4f} \\pm {:.4f}$ & "
            "${:.4f} \\pm {:.4f}$ & ${:.4f} \\pm {:.4f}$ \\\\".format(
                row["prefix"],
                labels[row["method"]],
                row["hit@10"]["mean"],
                row["hit@10"]["sample_std"],
                row["ndcg@10"]["mean"],
                row["ndcg@10"]["sample_std"],
                row["mrr@10"]["mean"],
                row["mrr@10"]["sample_std"],
            )
        )
    latex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_json, summary_csv, latex_path


def main():
    args = get_args()
    if len(set(args.student_seeds)) != 3:
        raise ValueError("Exactly three distinct student seeds are required.")
    output_dir = Path(args.output_dir)
    paths = []
    for seed in args.student_seeds:
        output_json = output_dir / f"true_next_prefix_seed{seed}.json"
        output_csv = output_dir / f"true_next_prefix_seed{seed}.csv"
        paths.append(output_json)
        if args.skip_completed and output_json.is_file():
            continue
        run_seed(args, seed, output_json, output_csv)

    if args.dry_run:
        return
    records = [
        json.loads(path.read_text(encoding="utf-8")) for path in paths
    ]
    verify_records(records, args.student_seeds)
    rows, gains = summarize(records)
    outputs = write_outputs(output_dir, records, rows, gains)
    print("Saved:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()
