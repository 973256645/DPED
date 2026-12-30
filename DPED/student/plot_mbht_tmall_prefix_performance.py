#!/usr/bin/env python3
"""Plot prefix-level RCE-KD versus RCE-KD+DPED performance.

The input can be either:
  1. prefix_evaluation_results.zip; or
  2. a directory containing the extracted JSON result files.

Example:
    python plot_mbht_tmall_prefix_performance.py \
        ./prefix_evaluation_results.zip \
        --output_prefix ./figures/mbht_tmall_prefix_performance

The script writes:
  - <output_prefix>.png
  - <output_prefix>.pdf
  - <output_prefix>_summary.csv
  - <output_prefix>_relative_gain.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


PREFIXES = (25, 50, 75, 100)
METHOD_ORDER = ("rce_kd", "dped")
METHOD_LABELS = {"rce_kd": "RCE-KD", "dped": "DPED"}
METRICS = (
    ("hit@10", "H@10"),
    ("ndcg@10", "NDCG@10"),
    ("mrr@10", "MRR@10"),
)
COLORS = {"rce_kd": "#4C78A8", "dped": "#E45756"}
MARKERS = {"rce_kd": "o", "dped": "s"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate prefix-evaluation JSON files and draw a publication-ready figure."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to prefix_evaluation_results.zip or its extracted directory.",
    )
    parser.add_argument(
        "--output_prefix",
        type=Path,
        default=Path("./mbht_tmall_prefix_performance"),
        help="Output path without extension (default: ./mbht_tmall_prefix_performance).",
    )
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default: 300).")
    parser.add_argument(
        "--title",
        default="",
        help="Optional figure title. Keep empty for a paper-ready figure without a title.",
    )
    return parser.parse_args()


def iter_json_documents(input_path: Path) -> Iterable[Tuple[str, Mapping[str, object]]]:
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(input_path) as archive:
            for member in sorted(archive.namelist()):
                if member.endswith("_rce_dped_prefixes.json"):
                    with archive.open(member) as handle:
                        yield member, json.load(handle)
        return

    if input_path.is_dir():
        for json_path in sorted(input_path.rglob("*_rce_dped_prefixes.json")):
            with json_path.open("r", encoding="utf-8") as handle:
                yield str(json_path), json.load(handle)
        return

    raise FileNotFoundError(
        f"Input must be a ZIP file or extracted directory, but received: {input_path}"
    )


def find_mapping(document: Mapping[str, object], candidate_keys: Iterable[str]) -> Mapping[str, object]:
    for key in candidate_keys:
        value = document.get(key)
        if isinstance(value, Mapping):
            return value
    return {}


def find_seed(document: Mapping[str, object], source_name: str) -> int:
    for key in ("student_seed", "seed"):
        value = document.get(key)
        if value is not None:
            return int(value)

    metadata = find_mapping(document, ("metadata", "experiment", "protocol"))
    for key in ("student_seed", "seed"):
        value = metadata.get(key)
        if value is not None:
            return int(value)

    results = document.get("results")
    if isinstance(results, Mapping):
        discovered = {
            int(value["student_seed"])
            for value in results.values()
            if isinstance(value, Mapping) and value.get("student_seed") is not None
        }
        if len(discovered) == 1:
            return discovered.pop()
        if len(discovered) > 1:
            raise ValueError(f"Conflicting student seeds in {source_name}: {sorted(discovered)}")

    match = re.search(r"student[_-]?(\d{4})", Path(source_name).stem, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    raise ValueError(f"Could not determine the student seed from {source_name}")


def normalize_method_name(name: str) -> str | None:
    normalized = name.lower().replace("-", "_").replace("+", "_")
    if "dped" in normalized:
        return "dped"
    if "rce" in normalized and "kd" in normalized:
        return "rce_kd"
    return None


def extract_method_blocks(document: Mapping[str, object]) -> Dict[str, Mapping[str, object]]:
    blocks: Dict[str, Mapping[str, object]] = {}

    for container_key in ("methods", "results", "prefix_results", "evaluation"):
        container = document.get(container_key)
        if isinstance(container, Mapping):
            for key, value in container.items():
                if isinstance(value, Mapping):
                    method = normalize_method_name(str(key))
                    if method:
                        blocks[method] = value

    for key, value in document.items():
        if isinstance(value, Mapping):
            method = normalize_method_name(str(key))
            if method:
                blocks[method] = value

    if set(blocks) != set(METHOD_ORDER):
        raise ValueError(
            "Each JSON must contain both RCE-KD and DPED result blocks; "
            f"found {sorted(blocks)}."
        )
    return blocks


def extract_prefix_metrics(method_block: Mapping[str, object], prefix: int) -> Mapping[str, object]:
    candidates = (
        str(prefix),
        f"{prefix}%",
        f"prefix_{prefix}",
        f"prefix{prefix}",
        f"p{prefix}",
    )
    for key in candidates:
        value = method_block.get(key)
        if isinstance(value, Mapping):
            return value

    nested = find_mapping(
        method_block, ("prefix_metrics", "prefix", "prefixes", "metrics", "results")
    )
    for key in candidates:
        value = nested.get(key)
        if isinstance(value, Mapping):
            return value

    raise KeyError(f"Missing metrics for prefix {prefix}%")


def get_metric(metrics: Mapping[str, object], metric_key: str) -> float:
    aliases = {
        "hit@10": ("hit@10", "hit_at_10", "hit10", "recall@10"),
        "ndcg@10": ("ndcg@10", "ndcg_at_10", "ndcg10"),
        "mrr@10": ("mrr@10", "mrr_at_10", "mrr10"),
    }
    lower_lookup = {str(key).lower(): value for key, value in metrics.items()}
    for alias in aliases[metric_key]:
        if alias in lower_lookup:
            return float(lower_lookup[alias])
    raise KeyError(f"Missing {metric_key}; available keys are {sorted(lower_lookup)}")


def load_records(input_path: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    seen_seeds = set()

    for source_name, document in iter_json_documents(input_path):
        seed = find_seed(document, source_name)
        if seed in seen_seeds:
            raise ValueError(f"Duplicate student seed {seed} found in {source_name}")
        seen_seeds.add(seed)

        blocks = extract_method_blocks(document)
        for method in METHOD_ORDER:
            for prefix in PREFIXES:
                metrics = extract_prefix_metrics(blocks[method], prefix)
                for metric_key, _ in METRICS:
                    records.append(
                        {
                            "seed": seed,
                            "method": method,
                            "prefix": prefix,
                            "metric": metric_key,
                            "value": get_metric(metrics, metric_key),
                        }
                    )

    if not records:
        raise RuntimeError(f"No '*_rce_dped_prefixes.json' files found under {input_path}")
    return records


def aggregate(records: Iterable[Mapping[str, object]]) -> Dict[Tuple[str, int, str], Dict[str, float]]:
    grouped: MutableMapping[Tuple[str, int, str], List[float]] = defaultdict(list)
    for row in records:
        key = (str(row["method"]), int(row["prefix"]), str(row["metric"]))
        grouped[key].append(float(row["value"]))

    summary: Dict[Tuple[str, int, str], Dict[str, float]] = {}
    for key, values in grouped.items():
        summary[key] = {
            "n": float(len(values)),
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        }
    return summary


def write_summary_csv(
    output_path: Path,
    records: Iterable[Mapping[str, object]],
    summary: Mapping[Tuple[str, int, str], Mapping[str, float]],
) -> None:
    seeds = sorted({int(row["seed"]) for row in records})
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "prefix_percent", "metric", "seed_count", "mean", "sample_std", "seeds"])
        for method in METHOD_ORDER:
            for prefix in PREFIXES:
                for metric_key, _ in METRICS:
                    stats = summary[(method, prefix, metric_key)]
                    writer.writerow(
                        [
                            METHOD_LABELS[method],
                            prefix,
                            metric_key,
                            int(stats["n"]),
                            f"{stats['mean']:.10f}",
                            f"{stats['std']:.10f}",
                            ";".join(map(str, seeds)),
                        ]
                    )


def write_relative_gain_csv(
    output_path: Path,
    summary: Mapping[Tuple[str, int, str], Mapping[str, float]],
) -> None:
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["prefix_percent", "metric", "rce_kd_mean", "dped_mean", "relative_gain_percent"])
        for prefix in PREFIXES:
            for metric_key, _ in METRICS:
                baseline = summary[("rce_kd", prefix, metric_key)]["mean"]
                dped = summary[("dped", prefix, metric_key)]["mean"]
                gain = 100.0 * (dped - baseline) / baseline if baseline != 0 else math.nan
                writer.writerow(
                    [prefix, metric_key, f"{baseline:.10f}", f"{dped:.10f}", f"{gain:.4f}"]
                )


def draw_figure(
    output_prefix: Path,
    summary: Mapping[Tuple[str, int, str], Mapping[str, float]],
    dpi: int,
    title: str,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.15), sharex=True)
    for axis, (metric_key, metric_label) in zip(axes, METRICS):
        for method in METHOD_ORDER:
            means = [summary[(method, prefix, metric_key)]["mean"] for prefix in PREFIXES]
            stds = [summary[(method, prefix, metric_key)]["std"] for prefix in PREFIXES]
            lower = [max(0.0, mean - std) for mean, std in zip(means, stds)]
            upper = [mean + std for mean, std in zip(means, stds)]
            axis.plot(
                PREFIXES,
                means,
                label=METHOD_LABELS[method],
                color=COLORS[method],
                marker=MARKERS[method],
                linewidth=2.0,
                markersize=5.0,
            )
            axis.fill_between(PREFIXES, lower, upper, color=COLORS[method], alpha=0.14, linewidth=0)

        axis.set_title(metric_label)
        axis.set_xlabel("Observed sequence prefix (%)")
        axis.set_xticks(PREFIXES)
        axis.set_xlim(22, 103)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3f}"))

    axes[0].set_ylabel("Metric value")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.01))
    if title:
        fig.suptitle(title, y=1.08, fontsize=12)
        top = 0.80
    else:
        top = 0.84
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.19, top=top, wspace=0.29)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)

    records = load_records(args.input_path)
    summary = aggregate(records)
    write_summary_csv(
        args.output_prefix.with_name(args.output_prefix.name + "_summary.csv"), records, summary
    )
    write_relative_gain_csv(
        args.output_prefix.with_name(args.output_prefix.name + "_relative_gain.csv"), summary
    )
    draw_figure(args.output_prefix, summary, args.dpi, args.title)

    seeds = sorted({int(row["seed"]) for row in records})
    print(f"Loaded student seeds: {seeds}")
    print(f"Saved: {args.output_prefix.with_suffix('.png')}")
    print(f"Saved: {args.output_prefix.with_suffix('.pdf')}")
    print(f"Saved: {args.output_prefix.with_name(args.output_prefix.name + '_summary.csv')}")
    print(f"Saved: {args.output_prefix.with_name(args.output_prefix.name + '_relative_gain.csv')}")


if __name__ == "__main__":
    main()
