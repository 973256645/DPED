"""Run and summarize the 3 x 3 equal-candidate Table 7 control.

The script launches one isolated RecBole process per student seed and
candidate-space strategy.  The teacher seed and artifacts are fixed, while the
single-run program verifies and records the remaining protocol fields.
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


MODES = ("final_topk", "adjacent_union", "global_union")
METRICS = ("Hit@10", "NDCG@10", "MRR@10")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--teacher_seed", type=int, default=2022)
    parser.add_argument(
        "--student_seeds",
        type=int,
        nargs=3,
        default=(2020, 2021, 2022),
        metavar=("SEED1", "SEED2", "SEED3"),
    )
    parser.add_argument(
        "--runner",
        default=(
            "run_behavior_p3_state2_rce_dped_candidate_space_ablation.py"
        ),
    )
    parser.add_argument(
        "--output_dir",
        default="equal_candidate_control_results",
    )
    parser.add_argument(
        "--target_count",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--hash_seed",
        type=int,
        default=20260924,
    )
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
    parser.add_argument("--teacher_topk_path", default=None)
    parser.add_argument("--teacher_trajectory_path", default=None)
    parser.add_argument(
        "--teacher_unified_prefix_topk_path",
        default=None,
    )
    parser.add_argument("--teacher_item_embedding_path", default=None)
    parser.add_argument("--skip_completed", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def metric_value(result, metric):
    aliases = {
        "Hit@10": ("hit@10", "hr@10"),
        "NDCG@10": ("ndcg@10",),
        "MRR@10": ("mrr@10",),
    }[metric]
    lowered = {str(key).lower(): value for key, value in result.items()}
    for alias in aliases:
        if alias in lowered:
            return float(lowered[alias])
    raise KeyError(
        f"Could not find {metric}; available metrics are {sorted(result)}."
    )


def run_one(args, mode, seed, result_path):
    command = [
        sys.executable,
        args.runner,
        "--gpu_id",
        str(args.gpu_id),
        "--seed",
        str(seed),
        "--teacher_seed",
        str(args.teacher_seed),
        "--candidate_space_mode",
        mode,
        "--equal_candidate_count_enabled",
        "true",
        "--equal_candidate_target_count",
        str(args.target_count),
        "--equal_candidate_hash_seed",
        str(args.hash_seed),
        "--result_json",
        str(result_path),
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


def assert_fixed_protocol(records):
    reference = records[0]["protocol_signature"]
    for record in records[1:]:
        if record["protocol_signature"] != reference:
            raise RuntimeError(
                "The control runs do not share one fixed protocol.\n"
                f"Reference: {reference}\n"
                f"Mismatch: {record['protocol_signature']}"
            )


def summarize(records):
    grouped = {mode: [] for mode in MODES}
    for record in records:
        grouped[record["candidate_space_mode"]].append(record)

    rows = []
    for mode in MODES:
        mode_records = grouped[mode]
        if len(mode_records) != 3:
            raise RuntimeError(
                f"Expected three runs for {mode}, found {len(mode_records)}."
            )
        row = {"candidate_space": mode, "student_seeds": []}
        for record in mode_records:
            row["student_seeds"].append(record["student_seed"])
        for metric in METRICS:
            values = [
                metric_value(record["test_result"], metric)
                for record in mode_records
            ]
            row[metric] = {
                "values": values,
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values),
            }

        candidate_stats = [
            record["candidate_statistics"] for record in mode_records
        ]
        selected = [stats["selected"] for stats in candidate_stats]
        row["actual_candidate_count"] = {
            "mean": statistics.mean(item["mean"] for item in selected),
            "population_std": statistics.mean(
                item["population_std"] for item in selected
            ),
            "min": min(item["min"] for item in selected),
            "max": max(item["max"] for item in selected),
            "shortage_rate": statistics.mean(
                stats["shortage_rate"] for stats in candidate_stats
            ),
        }
        for source_name in (
            "final_source",
            "adjacent_source",
            "global_source",
        ):
            row[source_name + "_count"] = {
                "mean": statistics.mean(
                    stats[source_name]["mean"] for stats in candidate_stats
                ),
                "min": min(
                    stats[source_name]["min"] for stats in candidate_stats
                ),
                "max": max(
                    stats[source_name]["max"] for stats in candidate_stats
                ),
            }
        rows.append(row)

    global_row = next(
        row for row in rows if row["candidate_space"] == "global_union"
    )
    wins = {}
    for metric in METRICS:
        alternatives = [
            row[metric]["mean"]
            for row in rows
            if row["candidate_space"] != "global_union"
        ]
        wins[metric] = global_row[metric]["mean"] > max(alternatives)
    win_count = sum(wins.values())
    if win_count == len(METRICS):
        conclusion = (
            "Global Union retains its mean-performance advantage on all "
            "three metrics after candidate-count control."
        )
    elif win_count > 0:
        conclusion = (
            "Global Union retains only a partial mean-performance advantage "
            "after candidate-count control."
        )
    else:
        conclusion = (
            "Global Union does not retain a mean-performance advantage after "
            "candidate-count control."
        )
    return rows, {
        "metric_wins": wins,
        "conclusion": conclusion,
        "caution": (
            "This is a three-seed descriptive comparison; do not claim "
            "statistical significance without a paired test."
        ),
    }


def write_outputs(output_dir, records, rows, judgement):
    summary = {
        "protocol_signature": records[0]["protocol_signature"],
        "strategies": rows,
        "judgement": judgement,
    }
    json_path = output_dir / "equal_candidate_control_summary.json"
    json_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    csv_path = output_dir / "equal_candidate_control_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Candidate space",
                "HR@10 mean",
                "HR@10 sample std",
                "NDCG@10 mean",
                "NDCG@10 sample std",
                "MRR@10 mean",
                "MRR@10 sample std",
                "Actual candidates mean",
                "Actual candidates population std",
                "Actual candidates min",
                "Actual candidates max",
                "Shortage rate",
            ]
        )
        for row in rows:
            counts = row["actual_candidate_count"]
            writer.writerow(
                [
                    row["candidate_space"],
                    row["Hit@10"]["mean"],
                    row["Hit@10"]["sample_std"],
                    row["NDCG@10"]["mean"],
                    row["NDCG@10"]["sample_std"],
                    row["MRR@10"]["mean"],
                    row["MRR@10"]["sample_std"],
                    counts["mean"],
                    counts["population_std"],
                    counts["min"],
                    counts["max"],
                    counts["shortage_rate"],
                ]
            )

    tex_path = output_dir / "equal_candidate_control_rows.tex"
    labels = {
        "final_topk": "Final Top-K",
        "adjacent_union": "Adjacent Union",
        "global_union": "Global Union",
    }
    lines = []
    for row in rows:
        counts = row["actual_candidate_count"]
        lines.append(
            "{} & ${:.4f} \\pm {:.4f}$ & ${:.4f} \\pm {:.4f}$ & "
            "${:.4f} \\pm {:.4f}$ & ${:.2f}$ \\\\".format(
                labels[row["candidate_space"]],
                row["Hit@10"]["mean"],
                row["Hit@10"]["sample_std"],
                row["NDCG@10"]["mean"],
                row["NDCG@10"]["sample_std"],
                row["MRR@10"]["mean"],
                row["MRR@10"]["sample_std"],
                counts["mean"],
            )
        )
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, tex_path


def main():
    args = get_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_paths = []
    for mode in MODES:
        for seed in args.student_seeds:
            result_path = output_dir / f"{mode}_student_seed{seed}.json"
            result_paths.append(result_path)
            if args.skip_completed and result_path.is_file():
                continue
            run_one(args, mode, seed, result_path)

    if args.dry_run:
        return
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in result_paths
    ]
    assert_fixed_protocol(records)
    rows, judgement = summarize(records)
    paths = write_outputs(output_dir, records, rows, judgement)
    print(json.dumps({"outputs": [str(path) for path in paths], **judgement}, indent=2))


if __name__ == "__main__":
    main()
