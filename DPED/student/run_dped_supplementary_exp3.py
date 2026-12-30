"""Run the paired, same-candidate-pool comparison on Tmall."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


DATASET = "mbht_taobao"
METHODS = ("dped_prefix_only", "prefix_rce_kd")
METRICS = ("hit@10", "ndcg@10", "mrr@10")
PHASES = ("train", "valid", "test")
BASE_CONFIG = "config_behavior_p3_state2_rce_dped.yaml"
BASE_MODEL = "mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient.py"
MODEL_FILE = "dped_supplementary_exp3_model.py"
CACHE_PATTERNS = {
    "teacher_topk_path": "teacher_logits/MBHT_top100_tmall_beh_train_seed{seed}.pt",
    "teacher_trajectory_path": "teacher_trajectories/MBHT_trajectory4_tmall_beh_train_seed{seed}.pt",
    "teacher_unified_prefix_topk_path": (
        "teacher_unified_prefix_logits/"
        "MBHT_unified_prefix_top100_trajectory_tmall_beh_train_seed{seed}.pt"
    ),
    "teacher_item_embedding_path": "teacher_embeddings/MBHT_item_embedding_tmall_beh_seed{seed}.pt",
}

# The common Tmall protocol used for the supplementary experiments.
PAPER_CONFIG = {
    "benchmark_filename": list(PHASES),
    "MAX_ITEM_LIST_LENGTH": 199,
    "seq_len": None,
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
    "kd_temperature": 1.0,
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
    "trajectory_enabled": True,
    "trajectory_weight": 0.0,
    "trajectory_normalize": True,
    "prefix_distribution_enabled": True,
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
    parser.add_argument("--output_dir", type=Path, help="Default: PROJECT/dped_supplementary_exp3_results.")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--teacher_seed", type=int, default=2020)
    parser.add_argument("--student_seeds", type=int, nargs="+", default=[2020, 2021, 2022])
    parser.add_argument("--check_only", action="store_true", help="Validate the dataset and cache alignment on CPU.")
    for name in CACHE_PATTERNS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--worker_method", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--worker_seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.project_root = args.project_root.resolve()
    args.data_dir = (args.data_dir or args.project_root / "dataset" / DATASET).resolve()
    args.output_dir = (
        args.output_dir or args.project_root / "dped_supplementary_exp3_results"
    ).resolve()
    if args.data_dir.name != DATASET:
        parser.error(f"--data_dir must be the {DATASET} benchmark directory.")
    if len(args.student_seeds) != len(set(args.student_seeds)):
        parser.error("List each student seed once.")
    return args


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, writer):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=str(path.parent), delete=False
    ) as stream:
        pending = Path(stream.name)
        try:
            writer(stream)
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def save_json(path, data):
    def write(stream):
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")

    atomic_write(path, write)


def save_csv(path, rows):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, write)


def make_protocol(args):
    caches = {
        name: (getattr(args, name) or args.project_root / pattern.format(seed=args.teacher_seed)).resolve()
        for name, pattern in CACHE_PATTERNS.items()
    }
    splits = {phase: args.data_dir / f"{DATASET}.{phase}.inter" for phase in PHASES}
    yaml = args.project_root / BASE_CONFIG
    source_files = [
        Path(__file__).resolve(),
        Path(__file__).resolve().with_name(MODEL_FILE),
        args.project_root / BASE_MODEL,
        args.project_root / "rce_kd_loss.py",
        yaml,
    ]
    inputs = {}
    for file in [*splits.values(), *caches.values(), *source_files]:
        if not file.is_file():
            raise FileNotFoundError(f"Missing Experiment 3 input: {file}")
        status = file.stat()
        inputs[str(file)] = {"size": status.st_size, "mtime_ns": status.st_mtime_ns}
    protocol = {
        "project_root": str(args.project_root),
        "data_dir": str(args.data_dir),
        "config_file": str(yaml),
        "teacher_seed": args.teacher_seed,
        "teacher_caches": {name: str(path) for name, path in caches.items()},
        "training_config": PAPER_CONFIG,
        "files": inputs,
        "source_sha256": {
            str(file): hashlib.sha256(file.read_bytes()).hexdigest() for file in source_files
        },
        "candidate_pool": "Cached global union with the same padding and prefix-history mask for both methods.",
        "valid_auxiliary_prefixes": "Distinct 25/50/75 percent endpoints strictly before full length with at least two available candidates.",
        "prefix_rce_budget": "Student pool min(200,n). Teacher Top-K, anchors and interesting items each min(100,floor(n/2)).",
        "test": "Original final next item, full-history input, fixed Tmall test split, full ranking.",
    }
    encoded = json.dumps(protocol, sort_keys=True).encode("utf-8")
    protocol["id"] = hashlib.sha256(encoded).hexdigest()
    return protocol


def retain_recent_histories(dataset, config, torch):
    features = dataset.inter_feat
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    item_field = config["ITEM_ID_FIELD"] + config["LIST_SUFFIX"]
    behavior_field = config["BEHAVIOR_SEQ_FIELD"]
    original_lengths = features[length_field].long()
    items, behaviors = features[item_field], features[behavior_field]
    if items.shape != behaviors.shape or (
        (original_lengths <= 0) | (original_lengths > items.size(1))
    ).any():
        raise ValueError("Item and behavior histories must align with the recorded lengths.")
    limit = config["MAX_ITEM_LIST_LENGTH"]
    if items.size(1) > limit:
        offsets = torch.arange(limit).unsqueeze(0)
        for field in (item_field, behavior_field):
            original = features[field]
            trimmed = original.new_empty((len(original_lengths), limit))
            for start in range(0, len(original_lengths), 4096):
                rows = slice(start, start + 4096)
                starts = (original_lengths[rows] - limit).clamp_min(0).unsqueeze(1)
                trimmed[rows] = original[rows].gather(1, starts + offsets)
            features[field] = trimmed
        features[length_field] = original_lengths.clamp_max(limit)


def teacher_stores(model):
    return {
        "final_topk": model.teacher_topk_store,
        "trajectory": model.teacher_trajectory_store,
        "unified": model.teacher_unified_prefix_store,
    }


def validate_teacher_files(model, train_dataset, config, torch):
    stores = teacher_stores(model)
    if any(len(store) != len(train_dataset) for store in stores.values()):
        raise ValueError("The teacher caches and Tmall training split have different row counts.")
    metadata = {name: store.metadata for name, store in stores.items()}
    # The parent verifies the embedding seed, item vocabulary and readout rule.
    metadata["item_embedding"] = torch.load(
        config["teacher_item_embedding_path"], map_location="cpu"
    )["metadata"]
    checkpoints = {
        Path(str(meta["checkpoint"])).name for meta in metadata.values() if meta.get("checkpoint")
    }
    hashes = {
        str(meta["checkpoint_sha256"]) for meta in metadata.values() if meta.get("checkpoint_sha256")
    }
    if len(checkpoints) != 1 or len(hashes) > 1:
        raise ValueError("The four teacher caches must identify one MBHT checkpoint.")
    return {
        "seed": int(config["teacher_seed"]),
        "checkpoint": next(iter(checkpoints)),
        "checkpoint_sha256": next(iter(hashes), None),
        "item_mapping_sha256": model.teacher_topk_store.metadata["item_mapping_sha256"],
        "train_rows": len(train_dataset),
    }


def verify_training_keys(model, train_dataset, config, torch):
    stores = teacher_stores(model)
    features = train_dataset.inter_feat
    columns = [
        features[name].detach().cpu().long()
        for name in (
            config["USER_ID_FIELD"], config["ITEM_LIST_LENGTH_FIELD"], config["ITEM_ID_FIELD"]
        )
    ]
    visited = {name: torch.zeros(len(store), dtype=torch.bool) for name, store in stores.items()}
    for start in range(0, len(train_dataset), 4096):
        batch = slice(start, start + 4096)
        keys = [column[batch] for column in columns]
        indices = {name: store._find_rows(*keys) for name, store in stores.items()}
        for name, rows in indices.items():
            if rows.unique().numel() != rows.numel() or visited[name][rows].any():
                raise ValueError(f"Duplicate training row in the {name} teacher cache.")
            visited[name][rows] = True
        trajectory, unified = stores["trajectory"], stores["unified"]
        left, right = indices["trajectory"], indices["unified"]
        if (
            not torch.equal(trajectory.prefix_lengths[left], unified.prefix_lengths[right])
            or not torch.equal(trajectory.prefix_mask[left], unified.prefix_mask[right])
        ):
            raise ValueError("The trajectory and unified logits files disagree on training prefixes.")


def normalize_metrics(result):
    values = {key.lower(): float(value) for key, value in result.items()}
    if any(key not in values or not math.isfinite(values[key]) for key in METRICS):
        raise ValueError(f"Invalid Tmall ranking metrics: {result}")
    return {key: values[key] for key in METRICS}


def scalar_diagnostics(values):
    return {key: float(value.detach().cpu().item()) for key, value in values.items()}


def result_path(output_dir, method, seed):
    return output_dir / f"{method}_student_seed{seed}.json"


class PatienceReached(Exception):
    """The validation metric has failed to improve for the specified patience."""


def run_worker(args):
    protocol = read_json(args.output_dir / "protocol.json")
    project = Path(protocol["project_root"])
    sys.path.insert(0, str(project))
    os.chdir(project)

    import torch
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.trainer import Trainer
    from recbole.utils import init_logger, init_seed

    from dped_supplementary_exp3_model import Mamba4RecDPEDSupplementaryExp3

    method, seed = args.worker_method, args.worker_seed
    config = Config(
        model=Mamba4RecDPEDSupplementaryExp3,
        dataset=DATASET,
        config_file_list=[protocol["config_file"]],
        config_dict={
            **protocol["training_config"],
            **protocol["teacher_caches"],
            "data_path": str(Path(protocol["data_dir"]).parent),
            "seed": seed,
            "teacher_seed": protocol["teacher_seed"],
            "gpu_id": str(args.gpu_id),
            "use_gpu": not args.check_only,
            "exp3_method": method,
            "checkpoint_dir": str(args.output_dir / "checkpoints" / method / str(seed)),
        },
    )
    if not args.check_only and config["device"].type != "cuda":
        raise RuntimeError("Use the CUDA environment of the existing BC-Mamba4Rec project.")

    init_seed(seed, config["reproducibility"])
    init_logger(config)
    train_data, valid_data, test_data = data_preparation(config, create_dataset(config))
    split_counts = {}
    for phase, loader in zip(PHASES, (train_data, valid_data, test_data)):
        retain_recent_histories(loader.dataset, config, torch)
        split_counts[phase] = len(loader.dataset)

    training_seed = seed + config["local_rank"]
    init_seed(training_seed, config["reproducibility"])
    model = Mamba4RecDPEDSupplementaryExp3(config, train_data.dataset)
    teacher = validate_teacher_files(model, train_data.dataset, config, torch)
    if args.check_only:
        verify_training_keys(model, train_data.dataset, config, torch)
        report = {"teacher": teacher, "split_counts": split_counts, "all_training_keys_matched": True}
        save_json(args.output_dir / "check_report.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return
    model = model.to(config["device"])
    init_seed(training_seed, config["reproducibility"])
    trainer = Trainer(config, model)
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
        if stalled >= config["stopping_step"]:
            raise PatienceReached()

    try:
        trainer.fit(
            train_data, valid_data, saved=True, show_progress=False, callback_fn=record_validation
        )
    except PatienceReached:
        print(f"Early stopping at epoch {len(validation)}.", flush=True)

    test_result = normalize_metrics(
        trainer.evaluate(test_data, load_best_model=True, show_progress=False)
    )
    record = {
        "protocol_id": protocol["id"],
        "method": method,
        "student_seed": seed,
        "teacher": teacher,
        "split_counts": split_counts,
        "checkpoint": str(Path(trainer.saved_model_file).resolve()),
        "best_validation": normalize_metrics(trainer.best_valid_result),
        "validation_curve": validation,
        "final_test": test_result,
        "last_batch_prefix_diagnostics": scalar_diagnostics(model.last_direction_magnitude_diagnostics),
    }
    save_json(result_path(args.output_dir, method, seed), record)
    print(f"{method}, student seed {seed}, full-history test: {test_result}", flush=True)


def summarize(output_dir, records, seeds):
    teacher = records[METHODS[0], seeds[0]]["teacher"]
    split_counts = records[METHODS[0], seeds[0]]["split_counts"]
    if any(record["teacher"] != teacher or record["split_counts"] != split_counts for record in records.values()):
        raise ValueError("The paired runs use different teacher artifacts or benchmark split sizes.")
    per_seed = []
    summary = []
    paired = []
    for method in METHODS:
        for seed in seeds:
            per_seed.append({
                "method": method, "student_seed": seed, "n_test": split_counts["test"],
                **records[method, seed]["final_test"],
            })
        for metric in METRICS:
            values = [records[method, seed]["final_test"][metric] for seed in seeds]
            summary.append({
                "method": method, "metric": metric, "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else None,
                "n_student_seeds": len(values),
            })
    for seed in seeds:
        dped = records["dped_prefix_only", seed]["final_test"]
        rce = records["prefix_rce_kd", seed]["final_test"]
        paired.append({"student_seed": seed, **{f"delta_{key}": dped[key] - rce[key] for key in METRICS}})
    save_csv(output_dir / "per_seed.csv", per_seed)
    save_csv(output_dir / "summary.csv", summary)
    save_csv(output_dir / "paired_differences.csv", paired)
    print(f"Saved Experiment 3 results to {output_dir}", flush=True)


def launch(args, method, seed):
    command = [
        sys.executable, str(Path(__file__).resolve()),
        "--output_dir", str(args.output_dir),
        "--gpu_id", str(args.gpu_id),
        "--worker_method", method,
        "--worker_seed", str(seed),
    ]
    if args.check_only:
        command.append("--check_only")
    subprocess.run(command, check=True)


def main():
    args = parse_args()
    if args.worker_method is not None:
        run_worker(args)
        return

    import fcntl

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another Experiment 3 run is using {args.output_dir}.") from error
        protocol = make_protocol(args)
        path = args.output_dir / "protocol.json"
        if any(args.output_dir.glob("*_student_seed*.json")) and (
            not path.is_file() or read_json(path)["id"] != protocol["id"]
        ):
            raise ValueError("The input files or code differ from existing results. Use a new --output_dir.")
        save_json(path, protocol)
        if args.check_only:
            launch(args, METHODS[0], args.student_seeds[0])
            return

        records = {}
        for seed in args.student_seeds:
            for method in METHODS:
                result = result_path(args.output_dir, method, seed)
                if not result.is_file():
                    launch(args, method, seed)
                record = read_json(result)
                if (
                    record["protocol_id"] != protocol["id"]
                    or record["method"] != method
                    or record["student_seed"] != seed
                    or not Path(record["checkpoint"]).is_file()
                ):
                    raise ValueError(f"Stale or incomplete result: {result}. Use a new --output_dir.")
                records[method, seed] = record
        summarize(args.output_dir, records, args.student_seeds)


if __name__ == "__main__":
    main()
