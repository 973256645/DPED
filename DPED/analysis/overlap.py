"""Tmall overlap sensitivity from fixed ranked predictions. No retraining."""
import argparse
import csv
import json
import math
from pathlib import Path


def split(folder, name):
    with (folder / f"mbht_taobao.{name}.inter").open(encoding="utf-8-sig") as f:
        rows = csv.reader(f, delimiter="\t")
        hdr = [x.split(":")[0] for x in next(rows)]
        if hdr != ["session_id", "item_id_list", "item_type_list", "item_id"]:
            raise ValueError("Unexpected split columns")
        for row in rows:
            if row:
                sid, hist, _, y = row
                yield sid, hist.split(), y


def evaluate(folder, predictions):
    test = [(s, y) for s, _, y in split(folder, 'test')]
    targets = dict(test)
    if not test or len(targets) != len(test):
        raise ValueError("Expected one Tmall test instance per session identifier.")
    # Reproduce the token mapping in the archived fixed-split evaluation:
    # scalar IDs across all splits precede history-only item tokens.
    sessions, items, flagged = {"[PAD]": 0}, {"[PAD]": 0}, set()
    for phase in ("train", "valid", "test"):
        for s, history, y in split(folder, phase):
            sessions.setdefault(s, len(sessions))
            items.setdefault(y, len(items))
            if phase == "train" and s in targets and targets[s] in history:
                flagged.add(s)
    with predictions.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    if len(data) != len(test):
        raise ValueError("The row count does not match the test split")
    keep = []
    methods = ("rce_kd", "dped")
    for idx, (row, (s, y)) in enumerate(zip(data, test)):
        if (int(row["test_index"]), int(row["session_internal_id"]), int(row["target_internal_id"])) != (
                idx, sessions[s], items[y]):
            raise ValueError(f"Prediction IDs or ordering differ at test index {idx}")
        for model in methods:
            rank = int(row[model + "_rank10"])
            if not 0 <= rank <= 10:
                raise ValueError(f"Invalid rank at {idx}")
            if model + "_top10" in row:
                top = [int(x) for x in row[model + "_top10"].split()]
                if len(set(top)) != 10 or len(top) != 10 or min(top) < 1:
                    raise ValueError(f"Invalid top-10 list at {idx}")
                if rank != (1 + top.index(items[y]) if items[y] in top else 0):
                    raise ValueError(f"Hit rank mismatch at {idx}")
        if s not in flagged:
            keep.append(row)
    if not keep:
        raise ValueError("No test instances remain")
    report = {"excluded": len(flagged)}
    for name, rows in [("full", data), ("filtered", keep)]:
        report[name] = {}
        for model in methods:
            n = len(rows)
            hits = [int(r[model + "_rank10"]) for r in rows if int(r[model + "_rank10"])]
            report[name][model] = {"n": n, "hits": len(hits), "hr10": len(hits)/n,
                "ndcg10": math.fsum(1/math.log2(r+1) for r in hits)/n,
                "mrr10": math.fsum(1/r for r in hits)/n}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("per_instance", type=Path)
    a = parser.parse_args()
    print(json.dumps(evaluate(a.data_dir, a.per_instance), indent=2))
