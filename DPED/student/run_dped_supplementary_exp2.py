"""Train three paired Tmall students and evaluate audited rolling next items."""

import argparse
import csv
import hashlib
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import audit_dped_exp2_tmall as audit


DATASET = "mbht_taobao"
BASE_CONFIG = "config_behavior_p3_state2_rce_dped.yaml"
TEACHER_DATA_DIR = Path(__file__).resolve().parent.parent / "mbht" / "dataset" / "tmall_beh"
METHODS = ("rce_kd", "dped", "prefix_ce")
PREFIXES = tuple(str(value) for value in audit.PREFIX_PERCENTAGES)
METRICS = ("hit@10", "ndcg@10", "mrr@10")
PAPER_CONFIG = {
    "MAX_ITEM_LIST_LENGTH": audit.MAX_HISTORY,
    "seq_len": None,
    "benchmark_filename": list(audit.PHASES),
    "epochs": 100,
    "eval_step": 1,
    "stopping_step": 5,
    "train_batch_size": 2048,
    "eval_batch_size": 1024,
    "learner": "adam",
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "clip_grad_norm": {"max_norm": 5.0, "norm_type": 2.0},
    "train_neg_sample_args": None,
    "eval_args": {"order": "TO", "mode": "full"},
    "loss_type": "CE",
    "hidden_size": 64,
    "num_layers": 1,
    "d_state": 32,
    "d_conv": 4,
    "expand": 2,
    "dropout_prob": 0.2,
    "behavior_state_scale": 0.1,
    "delta_scale": 0.1,
    "transition_scale": 0.1,
    "metrics": ["Hit", "NDCG", "MRR"],
    "topk": [10],
    "valid_metric": "NDCG@10",
    "kd_enabled": True,
    "kd_topk": 100,
    "kd_weight": 0.0,
    "kd_validate_targets": True,
    "rce_kd_enabled": True,
    "rce_kd_weight": 5.0,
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
    "trajectory_weight": 1.0,
    "trajectory_normalize": True,
    "prefix_distribution_topk": 100,
    "prefix_distribution_temperature": 1.0,
    "prefix_distribution_weight": 0.5,
    "direction_magnitude_enabled": False,
    "direction_trajectory_weight": 0.0,
    "magnitude_trajectory_weight": 0.0,
    "log_wandb": False,
    "reproducibility": True,
    "save_dataset": False,
    "save_dataloaders": False,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data_dir", type=Path, help="Default: PROJECT/dataset/mbht_taobao.")
    parser.add_argument("--teacher_data_dir", type=Path, default=TEACHER_DATA_DIR)
    parser.add_argument("--teacher_checkpoint", type=Path)
    parser.add_argument("--audit_json", type=Path, help="Compare counts with a prior Tmall audit JSON.")
    parser.add_argument("--output_dir", type=Path, help="Default: PROJECT/dped_supplementary_exp2_results.")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--student_seeds", type=int, nargs="+", default=[2020, 2021, 2022])
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--prefix_ce_chunk_size", type=int, default=128)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check_only", action="store_true", help="Audit the cohort and validate all four caches on CPU.")
    mode.add_argument("--dry_run", action="store_true", help="List jobs without reading data or checkpoints.")
    parser.add_argument("--worker_method", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--worker_seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.project_root = args.project_root.resolve()
    args.data_dir = (args.data_dir or args.project_root / "dataset" / DATASET).resolve()
    args.teacher_data_dir = args.teacher_data_dir.resolve()
    args.teacher_checkpoint = (
        args.teacher_checkpoint or args.project_root / "saved" / audit.TEACHER_CHECKPOINT
    ).resolve()
    args.output_dir = (args.output_dir or args.project_root / "dped_supplementary_exp2_results").resolve()
    default_audit = args.project_root / "dped_exp2_tmall_audit_with_mbht.json"
    if args.audit_json is not None:
        args.audit_json = args.audit_json.resolve()
    elif default_audit.is_file():
        args.audit_json = default_audit
    if args.data_dir.name != DATASET:
        parser.error(f"--data_dir must point to the {DATASET} benchmark directory.")
    if any(len(values) != len(set(values)) for values in (args.student_seeds, args.methods)):
        parser.error("Give each method and student seed once.")
    if args.prefix_ce_chunk_size <= 0:
        parser.error("--prefix_ce_chunk_size must be positive.")
    return args


def cache_paths(project_root):
    return {
        "teacher_topk_path": project_root / "teacher_logits/MBHT_top100_tmall_beh_train_seed2020.pt",
        "teacher_trajectory_path": project_root / "teacher_trajectories/MBHT_trajectory4_tmall_beh_train_seed2020.pt",
        "teacher_unified_prefix_topk_path": project_root / (
            "teacher_unified_prefix_logits/MBHT_unified_prefix_top100_trajectory_tmall_beh_train_seed2020.pt"
        ),
        "teacher_item_embedding_path": project_root / "teacher_embeddings/MBHT_item_embedding_tmall_beh_seed2020.pt",
    }


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(partial(stream.read, 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def atomic_write(path, write, newline=None):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline=newline,
                                     dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            write(stream)
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def save_json(path, value):
    atomic_write(path, partial(json.dump, value, ensure_ascii=False, allow_nan=False))


def save_csv(path, rows, columns=None):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write, newline="")


def build_cohort(splits, teacher_data_dir, previous_audit=None):
    targets, test_rows, test_sessions, skipped_full, skipped_duplicates, test_summary = (
        audit.group_test_targets(splits["test"])
    )
    sources, teacher_splits = audit.collect_exposure_sources(splits, teacher_data_dir)
    missing = [entry["path"] for entry in teacher_splits.values() if not entry["exists"]]
    if missing:
        raise FileNotFoundError("Provide the MBHT train/valid data used by the checkpoint: " + ", ".join(missing))
    exposed_sessions = set()
    exposure = {}
    for phase, path, name in sources:
        sessions, exposure[name] = audit.audit_exposure(path, phase, targets, test_rows, test_sessions)
        exposed_sessions.update(sessions)
    summary = audit.summarize_prefixes(targets, exposed_sessions, skipped_full, skipped_duplicates)
    if previous_audit is not None and read_json(previous_audit)["by_prefix"] != summary:
        raise ValueError(f"The rolling-prefix counts differ from {previous_audit}. Check the split paths.")

    cases = {prefix: [] for prefix in PREFIXES}
    for session, target_items in targets.items():
        for item, group in target_items.items():
            for target in group:
                if not (target.history_phases or target.label_phases):
                    cases[str(target.percentage)].append([session, target.items, target.behaviors, item])
    for prefix, examples in cases.items():
        expected = summary[f"{prefix}%"]["target_absent_from_same_session_train_and_valid"]
        if len(examples) != expected or expected == 0:
            raise ValueError(f"Invalid or empty rolling-prefix cohort for {prefix}%.")
    return cases, {
        "test_data": test_summary,
        "teacher_splits": teacher_splits,
        "exposure_data": exposure,
        "by_prefix": summary,
        "rolling_target_count": sum(values["targets"] for values in summary.values()),
        "eligible_target_count": sum(map(len, cases.values())),
    }


def prepare(args):
    splits = {phase: args.data_dir / f"{DATASET}.{phase}.inter" for phase in audit.PHASES}
    inputs = {
        **splits,
        **cache_paths(args.project_root),
        "teacher_checkpoint": args.teacher_checkpoint,
        "student_yaml": args.project_root / BASE_CONFIG,
    }
    for path in inputs.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    cases, cohort_audit = build_cohort(splits, args.teacher_data_dir, args.audit_json)
    cohort_path = args.output_dir / "rolling_cohort.json"
    cohort_text = json.dumps(cases, ensure_ascii=False, allow_nan=False)
    protocol = {
        "teacher_seed": 2020,
        "teacher_checkpoint_sha256": file_sha256(args.teacher_checkpoint),
        "prefix_ce_chunk_size": args.prefix_ce_chunk_size,
        "paper_config": PAPER_CONFIG,
        "source_sha256": {
            path.name: file_sha256(path) for path in (
                Path(__file__).resolve(),
                Path(audit.__file__).resolve(),
                Path(__file__).with_name("dped_supplementary_exp2_model.py").resolve(),
                args.project_root / BASE_CONFIG,
                args.project_root / "mamba4rec_behavior_p3_state2_rce_kd_SharedTeacher.py",
                args.project_root / "mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient.py",
            )
        },
        "inputs": {
            name: {"path": str(path), "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for name, path in inputs.items()
        },
        "cohort_sha256": hashlib.sha256(cohort_text.encode("utf-8")).hexdigest(),
        "cohort_audit": cohort_audit,
        "evaluation": "Full catalog, padding excluded, no history mask (RecBole sequential full sort).",
        "prefix_ce": "Distinct auxiliary endpoints only, mean CE over valid endpoints, real item catalog.",
    }
    protocol["id"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol_path = args.output_dir / "protocol.json"
    if any(args.output_dir.glob("*_student_seed*.json")) and (
        not protocol_path.is_file() or read_json(protocol_path)["id"] != protocol["id"]
    ):
        raise ValueError(f"The requested protocol differs from completed runs in {args.output_dir}. Use a new --output_dir.")
    atomic_write(cohort_path, lambda stream: stream.write(cohort_text))
    save_json(protocol_path, protocol)
    print(json.dumps(cohort_audit, ensure_ascii=False, indent=2), flush=True)
    return protocol


def retain_recent_histories(dataset, config, torch):
    fields = (
        config["ITEM_ID_FIELD"] + config["LIST_SUFFIX"],
        config["BEHAVIOR_SEQ_FIELD"],
    )
    features = dataset.inter_feat
    items, behaviors = (features[key] for key in fields)
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    lengths = features[length_field].long()
    max_length = int(config["MAX_ITEM_LIST_LENGTH"])
    if items.shape != behaviors.shape or ((lengths <= 0) | (lengths > items.size(1))).any():
        raise ValueError("The loaded Tmall histories or behavior sequences are invalid.")
    if items.size(1) > max_length:
        positions = torch.arange(max_length).unsqueeze(0)
        for key in fields:
            original = features[key]
            kept = original.new_empty((len(lengths), max_length))
            for offset in range(0, len(lengths), 4096):
                batch = slice(offset, offset + 4096)
                start = (lengths[batch] - max_length).clamp_min(0).unsqueeze(1)
                kept[batch] = original[batch].gather(1, start + positions)
            features[key] = kept
        features[length_field] = lengths.clamp_max(max_length)


def validate_teacher(model, train_dataset, config, expected_checkpoint, checkpoint_sha256, torch):
    stores = {"final": model.teacher_topk_store, "trajectory": model.teacher_trajectory_store}
    unified = getattr(model, "teacher_unified_prefix_store", None)
    if unified is not None:
        stores["unified"] = unified
    embedding = torch.load(config["teacher_item_embedding_path"], map_location="cpu")["metadata"]
    metadata = {**{name: store.metadata for name, store in stores.items()}, "embedding": embedding}
    mapping = stores["final"].metadata["item_mapping_sha256"]
    for name, source in metadata.items():
        if int(source.get("seed", -1)) != 2020 or source.get("item_mapping_sha256") != mapping:
            raise ValueError(f"Teacher cache {name} has a different seed or item mapping.")
        cached_checkpoint = source.get("checkpoint")
        if cached_checkpoint and Path(cached_checkpoint).name != expected_checkpoint.name:
            raise ValueError(f"Teacher cache {name} was generated from {cached_checkpoint}.")
        cached_hash = source.get("checkpoint_sha256")
        if cached_hash and cached_hash != checkpoint_sha256:
            raise ValueError(f"Teacher cache {name} does not match the supplied MBHT checkpoint hash.")
    if not all(metadata[name].get("checkpoint") or metadata[name].get("checkpoint_sha256") for name in stores):
        raise ValueError("A teacher training cache has no checkpoint identifier.")

    features = train_dataset.inter_feat
    keys = [
        features[field].detach().cpu().long()
        for field in (config["USER_ID_FIELD"], config["ITEM_LIST_LENGTH_FIELD"], config["ITEM_ID_FIELD"])
    ]
    visited = {name: torch.zeros(len(store), dtype=torch.bool) for name, store in stores.items()}
    if any(len(store) != len(train_dataset) for store in stores.values()):
        raise ValueError("A teacher cache has a different number of Tmall training rows.")
    for start in range(0, len(train_dataset), 4096):
        batch = slice(start, start + 4096)
        rows = {name: store._find_rows(*(key[batch] for key in keys)) for name, store in stores.items()}
        for name, indices in rows.items():
            if indices.unique().numel() != indices.numel() or visited[name][indices].any():
                raise ValueError(f"Repeated training-row key in the {name} teacher cache.")
            visited[name][indices] = True
        if unified is not None:
            trajectory = stores["trajectory"]
            if (
                not torch.equal(unified.prefix_lengths[rows["unified"]], trajectory.prefix_lengths[rows["trajectory"]])
                or not torch.equal(unified.prefix_mask[rows["unified"]], trajectory.prefix_mask[rows["trajectory"]])
            ):
                raise ValueError("The unified-list and state caches disagree about auxiliary prefixes.")
    trajectory = stores["trajectory"]
    auxiliary = trajectory.prefix_mask[:, :-1] & (
        trajectory.prefix_lengths[:, :-1] < trajectory.sequence_lengths[:, None]
    )
    return {
        "seed": 2020,
        "checkpoint": str(expected_checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "cache_checkpoint_hash_recorded": {name: bool(source.get("checkpoint_sha256")) for name, source in metadata.items()},
        "item_mapping_sha256": mapping,
        "cache_rows": {name: len(store) for name, store in stores.items()},
        "auxiliary_training_counts": dict(zip(PREFIXES, auxiliary.sum(dim=0).tolist())),
    }


def encode_cases(cases, dataset, config, torch):
    item_field = config["ITEM_ID_FIELD"]
    item_list_field = item_field + config["LIST_SUFFIX"]
    behavior_field = config["BEHAVIOR_SEQ_FIELD"]
    item_ids = dataset.field2token_id[item_field]
    behavior_ids = dataset.field2token_id[behavior_field]
    encoded = {}
    for prefix, examples in cases.items():
        lengths = [len(items) for _, items, _, _ in examples]
        shape = (len(examples), max(lengths))
        item_lists = torch.zeros(shape, dtype=torch.long)
        behavior_lists = torch.zeros(shape, dtype=torch.long)
        labels = torch.empty(len(examples), dtype=torch.long)
        for row, (session, items, behaviors, target) in enumerate(examples):
            length = lengths[row]
            try:
                item_lists[row, :length] = torch.tensor([item_ids[item] for item in items])
                behavior_lists[row, :length] = torch.tensor([behavior_ids[behavior] for behavior in behaviors])
                labels[row] = item_ids[target]
            except KeyError as error:
                raise ValueError(f"Unknown RecBole token at {prefix}% in Tmall session {session}: {error}") from error
        if (labels <= 0).any():
            raise ValueError(f"Padding used as a rolling target at {prefix}%.")
        encoded[prefix] = ({
            item_list_field: item_lists,
            behavior_field: behavior_lists,
            config["ITEM_LIST_LENGTH_FIELD"]: torch.tensor(lengths, dtype=torch.long),
        }, labels)
    return encoded


def evaluate_rolling(model, encoded, config, torch):
    from recbole.data.interaction import Interaction

    model.eval()
    metrics = {}
    with torch.no_grad():
        for prefix, (fields, labels) in encoded.items():
            count = labels.numel()
            hits, ndcg, mrr = 0, 0.0, 0.0
            batch_size = int(config["eval_batch_size"])
            for offset in range(0, count, batch_size):
                batch = slice(offset, offset + batch_size)
                interaction = Interaction({key: values[batch] for key, values in fields.items()})
                scores = model.full_sort_predict(interaction.to(config["device"])).reshape(-1, model.n_items)
                scores[:, 0] = -torch.inf
                top = scores.topk(min(10, model.n_items - 1), dim=1).indices
                positive = labels[batch].to(scores.device)
                _, rank_index = (top == positive[:, None]).nonzero(as_tuple=True)
                ranks = rank_index.to(torch.float64) + 1.0
                hits += ranks.numel()
                ndcg += (1.0 / torch.log2(ranks + 1)).sum().item()
                mrr += ranks.reciprocal().sum().item()
            metrics[prefix] = {"n_cases": count, "hit@10": hits / count, "ndcg@10": ndcg / count, "mrr@10": mrr / count}
    return metrics


class PatienceReached(Exception):
    """Five consecutive evaluations without a higher validation NDCG."""


def result_path(args, method, seed):
    return args.output_dir / f"{method}_student_seed{seed}.json"


def run_worker(args):
    sys.path.insert(0, str(args.project_root))
    os.chdir(args.project_root)

    import torch
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.trainer import Trainer
    from recbole.utils import init_logger, init_seed
    from dped_supplementary_exp2_model import Mamba4RecDPEDPrefixCE
    from mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient import (
        Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
    )
    from mamba4rec_behavior_p3_state2_rce_kd_SharedTeacher import (
        Mamba4RecBehaviorP3State2RCEKDSharedTeacher,
    )

    method, seed = args.worker_method, args.worker_seed
    classes = {
        "rce_kd": Mamba4RecBehaviorP3State2RCEKDSharedTeacher,
        "dped": Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
        "prefix_ce": Mamba4RecDPEDPrefixCE,
    }
    protocol = read_json(args.output_dir / "protocol.json")
    cohort_path = args.output_dir / "rolling_cohort.json"
    if file_sha256(cohort_path) != protocol["cohort_sha256"]:
        raise ValueError("The rolling cohort changed after preparation.")
    config = Config(
        model=classes[method], dataset=DATASET, config_file_list=[str(args.project_root / BASE_CONFIG)],
        config_dict={
            **PAPER_CONFIG,
            **{name: str(path) for name, path in cache_paths(args.project_root).items()},
            "seed": seed,
            "teacher_seed": 2020,
            "data_path": str(args.data_dir.parent),
            "gpu_id": str(args.gpu_id),
            "use_gpu": not args.check_only,
            "checkpoint_dir": str(args.output_dir / "checkpoints" / method / str(seed)),
            "trajectory_enabled": method != "rce_kd",
            "prefix_distribution_enabled": method == "dped",
            "prefix_ce_chunk_size": args.prefix_ce_chunk_size,
        },
    )
    if not args.check_only and config["device"].type != "cuda":
        raise RuntimeError("Run training in the CUDA environment used for BC-Mamba4Rec.")
    init_seed(seed, config["reproducibility"])
    init_logger(config)
    train_data, valid_data, test_data = data_preparation(config, create_dataset(config))
    for loader in (train_data, valid_data, test_data):
        retain_recent_histories(loader.dataset, config, torch)
    if len(test_data.dataset) != protocol["cohort_audit"]["test_data"]["test_rows"]:
        raise ValueError("RecBole loaded a different number of Tmall test rows from the audit.")
    if next(iter(test_data))[1] is not None:
        raise ValueError("Expected sequential full-sort evaluation with history_index=None.")
    encoded = encode_cases(read_json(cohort_path), test_data.dataset, config, torch)
    init_seed(seed + config["local_rank"], config["reproducibility"])
    model = classes[method](config, train_data.dataset)
    identity = validate_teacher(
        model, train_data.dataset, config, args.teacher_checkpoint, protocol["teacher_checkpoint_sha256"], torch
    )
    if args.check_only:
        report = {"teacher": identity, "cohort": protocol["cohort_audit"]}
        save_json(args.output_dir / "check_report.json", report)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return

    init_seed(seed + config["local_rank"], config["reproducibility"])
    trainer = Trainer(config, model.to(config["device"]))
    validation = []
    best_score = -math.inf
    stalled = 0

    def record_validation(epoch, score):
        nonlocal best_score, stalled
        score = float(score)
        if not math.isfinite(score):
            raise ValueError(f"Non-finite validation NDCG@10 at epoch {epoch + 1}.")
        validation.append({"epoch": epoch + 1, "ndcg@10": score})
        if score > best_score:
            best_score, stalled = score, 0
        else:
            stalled += 1
        if stalled >= PAPER_CONFIG["stopping_step"]:
            raise PatienceReached()

    start = time.perf_counter()
    try:
        trainer.fit(train_data, valid_data, saved=True, show_progress=False, callback_fn=record_validation)
    except PatienceReached:
        print(f"Early stopping at epoch {len(validation)}.", flush=True)
    fit_seconds = time.perf_counter() - start
    final_test = trainer.evaluate(test_data, load_best_model=True, show_progress=False)
    rolling = evaluate_rolling(model, encoded, config, torch)
    save_json(result_path(args, method, seed), {
        "protocol_id": protocol["id"],
        "method": method,
        "student_seed": seed,
        "teacher": identity,
        "checkpoint": str(Path(trainer.saved_model_file).resolve()),
        "fit_seconds": fit_seconds,
        "validation_curve": validation,
        "final_test": {name: float(value) for name, value in final_test.items()},
        "rolling": rolling,
    })
    print(f"{method}, student seed {seed}, rolling metrics: {rolling}", flush=True)


def read_result(path, protocol, method, seed):
    result = read_json(path)
    if (
        result["protocol_id"] != protocol["id"]
        or result["method"] != method
        or result["student_seed"] != seed
        or not Path(result["checkpoint"]).is_file()
    ):
        raise ValueError(f"{path} belongs to another run or its checkpoint is missing. Use a new --output_dir.")
    for prefix in PREFIXES:
        expected = protocol["cohort_audit"]["by_prefix"][f"{prefix}%"]["target_absent_from_same_session_train_and_valid"]
        if result["rolling"][prefix]["n_cases"] != expected:
            raise ValueError(f"{path} uses a different rolling cohort at {prefix}%.")
    return result


def summarize(args, results):
    per_seed = []
    summary = []
    paired = []
    for prefix in PREFIXES:
        for method in args.methods:
            rows = [results[method, seed]["rolling"][prefix] for seed in args.student_seeds]
            for seed, row in zip(args.student_seeds, rows):
                per_seed.append({"prefix_pct": prefix, "method": method, "student_seed": seed, **row})
            for metric in METRICS:
                values = [row[metric] for row in rows]
                summary.append({
                    "prefix_pct": prefix, "method": method, "metric": metric, "n_cases": rows[0]["n_cases"],
                    "mean": statistics.mean(values), "sample_std": statistics.stdev(values) if len(values) > 1 else None,
                    "n_student_seeds": len(values),
                })
        for baseline in ("rce_kd", "prefix_ce"):
            if "dped" not in args.methods or baseline not in args.methods:
                continue
            for seed in args.student_seeds:
                dped = results["dped", seed]["rolling"][prefix]
                other = results[baseline, seed]["rolling"][prefix]
                paired.append({
                    "prefix_pct": prefix, "baseline": baseline, "student_seed": seed,
                    **{f"delta_{metric}": dped[metric] - other[metric] for metric in METRICS},
                })
    save_csv(args.output_dir / "per_seed.csv", per_seed)
    save_csv(args.output_dir / "summary.csv", summary)
    save_csv(
        args.output_dir / "paired_differences.csv", paired,
        columns=["prefix_pct", "baseline", "student_seed", *(f"delta_{metric}" for metric in METRICS)],
    )
    print(f"Summary: {args.output_dir / 'summary.csv'}", flush=True)


def launch_command(args, method, seed):
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--project_root", str(args.project_root), "--data_dir", str(args.data_dir),
        "--teacher_data_dir", str(args.teacher_data_dir), "--teacher_checkpoint", str(args.teacher_checkpoint),
        "--output_dir", str(args.output_dir), "--gpu_id", str(args.gpu_id),
        "--prefix_ce_chunk_size", str(args.prefix_ce_chunk_size),
        "--worker_method", method, "--worker_seed", str(seed),
    ]
    if args.check_only:
        command.append("--check_only")
    return command


def main():
    args = parse_args()
    if args.worker_method is not None:
        run_worker(args)
        return
    jobs = [(method, seed) for seed in args.student_seeds for method in args.methods]
    if args.dry_run:
        for method, seed in jobs:
            print(shlex.join(launch_command(args, method, seed)))
        return

    import fcntl

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another run is using {args.output_dir}.") from error
        protocol = prepare(args)
        if args.check_only:
            subprocess.run(launch_command(args, "dped", args.student_seeds[0]), check=True)
            return
        results = {}
        for method, seed in jobs:
            path = result_path(args, method, seed)
            if path.is_file():
                print(f"Reusing completed result {path.name}", flush=True)
            else:
                subprocess.run(launch_command(args, method, seed), check=True)
            results[method, seed] = read_result(path, protocol, method, seed)
        summarize(args, results)


if __name__ == "__main__":
    main()
