"""Recompute the paired tests. Pass one family (main or long) at a time."""
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t, ttest_rel

MAIN = [
    ("Tmall", "LightSANs", "SASRec"),
    ("IJCAI", "LightSANs", "SASRec"),
    ("ML-1M", "LightSANs", "SASRec"),
    ("Tmall", "CORE", "SASRec"),
    ("Tmall", "CORE", "GRU4Rec"),
    ("Tmall", "MBHT", "BC-Mamba4Rec"),
]
LONG = [("Tmall-101-200", "MBHT", "BC-Mamba4Rec")]
METRICS = ("hr10", "ndcg10", "mrr10")
FIELDS = ["dataset", "teacher", "student", "pair_id", "method", *METRICS]


def holm(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    corrected = [0.] * len(values)
    high = 0.
    for i, j in enumerate(order):
        high = max(high, min(1., (len(values) - i) * values[j]))
        corrected[j] = high
    return corrected


def collect(rows, groups, count):
    data = defaultdict(dict)
    for n, row in enumerate(rows, 2):
        key = tuple(row[k].strip() for k in FIELDS[:3])
        method, pair = row["method"].strip(), row["pair_id"].strip()
        if key not in groups or not pair or method not in ("RCE-KD", "DPED"):
            raise ValueError(f"Unexpected setting or pair in row {n}: {key} {method} {pair}")
        if (pair, method) in data[key]:
            raise ValueError(f"Duplicate record in row {n}")
        scores = [float(row[k]) for k in METRICS]
        h, nd, mr = scores
        if not 0 <= mr <= nd <= h <= 1:
            raise ValueError(f"Unexpected metric order in row {n}")
        data[key][pair, method] = scores
    for key in groups:
        ids = {pair for pair, method in data[key]}
        if len(ids) != count or len(data[key]) != count * 2:
            raise ValueError(f"Expected {count} complete pairs for {key}")
    return data


def compute(rows, groups, count):
    data = collect(rows, groups, count)
    results = []
    for group in groups:
        runs = data[group]
        ids = sorted({i for i, m in runs})
        for j, metric in enumerate(METRICS):
            r, d = [[runs[i, m][j] for i in ids] for m in ("RCE-KD", "DPED")]
            delta = [b - a for b, a in zip(d, r)]
            center = mean(delta)
            half = t.ppf(.975, count - 1) * stdev(delta) / math.sqrt(count)
            if stdev(delta) == 0:
                raise ValueError(f"Undefined paired t statistic (constant differences) at {group} {metric}")
            raw = float(ttest_rel(d, r).pvalue)
            if not math.isfinite(raw):
                raise ValueError("Nonfinite t-test result")
            results.append(dict(dataset=group[0], teacher=group[1], student=group[2], metric=metric,
                                n=count, rce_mean=mean(r), dped_mean=mean(d), dped_sd=stdev(d),
                                delta=center, ci_low=center-half, ci_high=center+half, p=raw))
    for row, adjusted in zip(results, holm([row["p"] for row in results])):
        row["holm_p"] = adjusted
        row["raw_lt_05"] = int(row["p"] < .05)
        row["holm_lt_05"] = int(adjusted < .05)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="CSV columns: " + ",".join(FIELDS))
    p.add_argument("--family", choices=["main", "long"], default="main")
    args = p.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as fp:
        rows = csv.DictReader(fp)
        if not set(FIELDS) <= set(rows.fieldnames or []):
            p.error("Expected fields " + ",".join(FIELDS))
        out = compute(rows, MAIN, 5) if args.family == "main" else compute(rows, LONG, 3)
    w = csv.DictWriter(sys.stdout, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)


if __name__ == "__main__":
    main()
