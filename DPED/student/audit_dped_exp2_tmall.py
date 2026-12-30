#!/usr/bin/env python3
"""Audit the existing Tmall splits for rolling-prefix next-item evaluation.

Run with Python 3.8 or later. The audit reads the benchmark files on CPU.
The split records carry item and behavior sequences, so the results are
conditional on the provenance of session IDs and of the teacher's splits.
"""

import argparse
import filecmp
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
TEACHER_CHECKPOINT = "MBHT-tmall_beh-Sep-01-2026_21-45-11.pth"
PHASES = ("train", "valid", "test")
PREFIX_PERCENTAGES = (25, 50, 75)
MAX_HISTORY = 199
FIELDS = ("session_id", "item_id_list", "item_type_list", "item_id")


@dataclass(frozen=True)
class SequenceRow:
    session_id: str
    items: tuple
    behaviors: tuple
    label: str


@dataclass
class PrefixTarget:
    percentage: int
    items: tuple
    behaviors: tuple
    next_behavior: str
    history_phases: set = field(default_factory=set)
    label_phases: set = field(default_factory=set)
    matching_phases: set = field(default_factory=set)


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        header = stream.readline().rstrip("\r\n").split("\t")
        names = [column.split(":", 1)[0] for column in header]
        if len(set(names)) != len(names) or any(name not in names for name in FIELDS):
            raise ValueError(
                f"{path} must contain these columns once each: {', '.join(FIELDS)}"
            )
        indices = [names.index(name) for name in FIELDS]
        for line_number, line in enumerate(stream, 2):
            if not line.strip():
                continue
            columns = line.rstrip("\r\n").split("\t")
            if len(columns) != len(header):
                raise ValueError(f"Unexpected number of columns in {path}:{line_number}")
            session_id, items, behaviors, label = (columns[index] for index in indices)
            items = tuple(items.split())
            behaviors = tuple(behaviors.split())
            if not session_id or not items or not label or len(items) != len(behaviors):
                raise ValueError(
                    f"Invalid session, history, behavior sequence, or target in {path}:{line_number}"
                )
            yield SequenceRow(session_id, items, behaviors, label)


def group_test_targets(path):
    targets = defaultdict(lambda: defaultdict(list))
    test_sessions = set()
    test_rows = set()
    skipped_full = Counter()
    skipped_duplicate = Counter()
    row_count = 0
    for row in read_rows(path):
        row_count += 1
        test_sessions.add(row.session_id)
        test_rows.add(row)
        items = row.items[-MAX_HISTORY:]
        behaviors = row.behaviors[-MAX_HISTORY:]
        endpoints = set()
        for percentage in PREFIX_PERCENTAGES:
            endpoint = (percentage * len(items) + 99) // 100
            if endpoint == len(items):
                skipped_full[percentage] += 1
                continue
            if endpoint in endpoints:
                skipped_duplicate[percentage] += 1
                continue
            endpoints.add(endpoint)
            targets[row.session_id][items[endpoint]].append(
                PrefixTarget(percentage, items[:endpoint], behaviors[:endpoint], behaviors[endpoint])
            )
    if row_count == 0:
        raise ValueError(f"Empty test split: {path}")
    summary = {
        "test_rows": row_count,
        "test_sessions": len(test_sessions),
        "duplicate_test_rows": row_count - len(test_rows),
    }
    return targets, test_rows, test_sessions, skipped_full, skipped_duplicate, summary


def mark_matches(row, position, targets, phase):
    in_history = position < len(row.items)
    for target in targets:
        if in_history:
            target.history_phases.add(phase)
        else:
            target.label_phases.add(phase)
        start = position - len(target.items)
        if (
            start >= 0
            and row.items[start:position] == target.items
            and row.behaviors[start:position] == target.behaviors
            and (not in_history or row.behaviors[position] == target.next_behavior)
        ):
            target.matching_phases.add(phase)


def audit_exposure(path, phase, targets, test_rows, test_sessions):
    sessions = set()
    matching_test_rows = set()
    row_count = 0
    for row in read_rows(path):
        row_count += 1
        if row.session_id not in test_sessions:
            continue
        sessions.add(row.session_id)
        if row in test_rows:
            matching_test_rows.add(row)
        session_targets = targets.get(row.session_id)
        if not session_targets:
            continue
        for position, item in enumerate(row.items):
            cases = session_targets.get(item)
            if cases:
                mark_matches(row, position, cases, phase)
        label_cases = session_targets.get(row.label)
        if label_cases:
            mark_matches(row, len(row.items), label_cases, phase)
    if row_count == 0:
        raise ValueError(f"Empty exposure split: {path}")
    return sessions, {
        "path": str(path),
        "rows": row_count,
        "sessions_overlapping_test": len(sessions),
        "distinct_test_rows_identically_present": len(matching_test_rows),
    }


def collect_exposure_sources(splits, teacher_data_dir):
    sources = [
        (phase, splits[phase], f"benchmark_{phase}") for phase in ("train", "valid")
    ]
    teacher_splits = {}
    for phase in ("train", "valid"):
        path = teacher_data_dir / f"tmall_beh.{phase}.inter"
        exists = path.is_file()
        same = filecmp.cmp(path, splits[phase], shallow=False) if exists else None
        teacher_splits[phase] = {"path": str(path), "exists": exists, "same_file_content": same}
        if exists and not same:
            sources.append((phase, path, f"teacher_{phase}"))
    return sources, teacher_splits


def summarize_prefixes(targets, exposed_sessions, skipped_full, skipped_duplicate):
    counts = {percentage: Counter() for percentage in PREFIX_PERCENTAGES}
    for session_id, by_item in targets.items():
        for group in by_item.values():
            for target in group:
                values = counts[target.percentage]
                values["targets"] += 1
                values["session_not_in_train_or_valid"] += int(session_id not in exposed_sessions)
                values["target_absent_from_same_session_train_and_valid"] += int(
                    not (target.history_phases or target.label_phases)
                )
                for phase in ("train", "valid"):
                    values[f"target_in_{phase}_history"] += int(phase in target.history_phases)
                    values[f"target_in_{phase}_labels"] += int(phase in target.label_phases)
                    values[f"matching_prefix_and_target_in_{phase}"] += int(phase in target.matching_phases)

    rows = {}
    for percentage, values in counts.items():
        rows[f"{percentage}%"] = {
            "targets": values["targets"],
            "session_not_in_train_or_valid": values["session_not_in_train_or_valid"],
            "target_absent_from_same_session_train_and_valid": values[
                "target_absent_from_same_session_train_and_valid"
            ],
            "target_seen_in_same_session": (
                values["targets"] - values["target_absent_from_same_session_train_and_valid"]
            ),
            "target_in_train_history": values["target_in_train_history"],
            "target_in_train_labels": values["target_in_train_labels"],
            "target_in_valid_history": values["target_in_valid_history"],
            "target_in_valid_labels": values["target_in_valid_labels"],
            "matching_prefix_and_target_in_train": values["matching_prefix_and_target_in_train"],
            "matching_prefix_and_target_in_valid": values["matching_prefix_and_target_in_valid"],
            "skipped_full_length": skipped_full[percentage],
            "skipped_duplicate_endpoint": skipped_duplicate[percentage],
        }
    return rows


def find_teacher_artifacts(project_root, teacher_seed, checkpoint):
    caches = (
        f"teacher_logits/MBHT_top100_tmall_beh_train_seed{teacher_seed}.pt",
        f"teacher_trajectories/MBHT_trajectory4_tmall_beh_train_seed{teacher_seed}.pt",
        "teacher_unified_prefix_logits/"
        f"MBHT_unified_prefix_top100_trajectory_tmall_beh_train_seed{teacher_seed}.pt",
        f"teacher_embeddings/MBHT_item_embedding_tmall_beh_seed{teacher_seed}.pt",
    )
    missing = [str(project_root / cache) for cache in caches if not (project_root / cache).is_file()]
    return {
        "seed": teacher_seed,
        "checkpoint_path": str(checkpoint) if checkpoint else None,
        "checkpoint_found": checkpoint.is_file() if checkpoint else None,
        "required_train_caches_found": len(caches) - len(missing),
        "missing_train_caches": missing,
    }


def make_report(project_root, data_dir, teacher_data_dir, teacher_seed, checkpoint):
    splits = {phase: data_dir / f"mbht_taobao.{phase}.inter" for phase in PHASES}
    targets, test_rows, test_sessions, skipped_full, skipped_duplicate, test_summary = (
        group_test_targets(splits["test"])
    )
    sources, teacher_splits = collect_exposure_sources(splits, teacher_data_dir)
    exposed_sessions = set()
    exposure_report = {}
    for phase, path, name in sources:
        sessions, counts = audit_exposure(path, phase, targets, test_rows, test_sessions)
        exposed_sessions.update(sessions)
        exposure_report[name] = counts

    prefixes = summarize_prefixes(targets, exposed_sessions, skipped_full, skipped_duplicate)
    planned = sum(row["targets"] for row in prefixes.values())
    eligible = sum(row["target_absent_from_same_session_train_and_valid"] for row in prefixes.values())
    if planned == 0:
        conclusion = "没有可用的中间滚动前缀。"
    elif eligible == 0:
        conclusion = "仅凭会话和物品记录，未筛出可核实留出的中间目标。可用原始事件信息进一步核查。"
    elif eligible == planned:
        conclusion = "所有中间目标通过会话内筛查。核实会话标识和旧权重的数据来源后，可复用教师。"
    else:
        conclusion = "部分中间目标通过会话内筛查。核实数据来源后，可在通过筛查的子集复用教师。"

    return {
        "conclusion": conclusion,
        "intermediate_targets": planned,
        "eligible_under_stable_session_ids": eligible,
        "test_data": {
            "path": str(splits["test"]),
            **test_summary,
            "sessions_not_in_audited_train_or_valid": len(test_sessions - exposed_sessions),
        },
        "exposure_data": exposure_report,
        "current_mbht_train_and_valid_files": teacher_splits,
        "teacher_artifact_presence": find_teacher_artifacts(project_root, teacher_seed, checkpoint),
        "by_prefix": prefixes,
        "reuse_conditions": [
            "同一次原始交互在各分区使用相同的会话标识和物品 ID，且旧师生的训练及选参只用了核查过的分区。",
            "同会话物品或前缀模式重复属于重叠线索，原始事件 ID 或时间戳可进一步确认是否是同一次交互。",
            "现有缓存要继续对应同一教师检查点、训练样本和物品映射。此处记录文件存在性。",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument(
        "--data_dir", type=Path,
        help="Directory containing mbht_taobao.{train,valid,test}.inter",
    )
    parser.add_argument(
        "--teacher_data_dir", type=Path,
        help="Directory containing tmall_beh.{train,valid}.inter",
    )
    parser.add_argument("--teacher_seed", type=int, default=2020)
    parser.add_argument("--teacher_checkpoint", type=Path)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    data_dir = (args.data_dir or project_root / "dataset" / "mbht_taobao").resolve()
    teacher_data_dir = (args.teacher_data_dir or project_root / "dataset" / "tmall_beh").resolve()
    checkpoint = args.teacher_checkpoint
    if checkpoint is None and args.teacher_seed == 2020:
        checkpoint = project_root / "saved" / TEACHER_CHECKPOINT
    if checkpoint:
        checkpoint = checkpoint.resolve()

    try:
        report = make_report(project_root, data_dir, teacher_data_dir, args.teacher_seed, checkpoint)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Audit failed: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
