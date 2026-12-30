"""Run the Tmall matched-budget historical/global DPED comparison.

Place this file and dped_supplementary_exp1_model.py in the project root,
alongside the existing SharedTeacher_Efficient implementation and YAML file.
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import platform
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


METHODS = ("global_union", "past_only")
METRICS = ("hit@10", "ndcg@10", "mrr@10")
DATASET = "mbht_taobao"
PHASES = ("train", "valid", "test")
BASE_CONFIG = "config_behavior_p3_state2_rce_dped.yaml"
MODEL_FILE = "dped_supplementary_exp1_model.py"
PAPER_CONFIG = {
    "MAX_ITEM_LIST_LENGTH": 199,
    "seq_len": None,
    "benchmark_filename": list(PHASES),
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
    "kd_weight": 0.0,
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
    "trajectory_weight": 1.0,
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
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data_dir", type=Path, help="Path to dataset/mbht_taobao.")
    parser.add_argument("--output_dir", type=Path, help="Default: PROJECT/dped_supplementary_exp1_results.")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--teacher_seed", type=int, default=2020)
    parser.add_argument("--student_seeds", type=int, nargs="+", default=[2020, 2021, 2022])
    parser.add_argument("--hash_seed", type=int, default=20260924)
    parser.add_argument("--dry_run", action="store_true", help="Print the paired jobs without opening caches.")
    parser.add_argument("--check_only", action="store_true", help="Validate the dataset and all five caches on CPU.")
    parser.add_argument("--mode", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.project_root = args.project_root.resolve()
    args.data_dir = (args.data_dir or args.project_root / "dataset" / DATASET).resolve()
    args.output_dir = (args.output_dir or args.project_root / "dped_supplementary_exp1_results").resolve()
    if args.data_dir.name != DATASET:
        parser.error(f"--data_dir must point to the {DATASET} directory.")
    if len(set(args.student_seeds)) != len(args.student_seeds):
        parser.error("Provide distinct student seeds.")
    if (args.mode is None) != (args.seed is None):
        parser.error("A worker needs both a mode and a student seed.")
    return args


def experiment_files(args):
    seed = args.teacher_seed
    root = args.project_root
    caches = {
        "teacher_topk_path": root / f"teacher_logits/MBHT_top100_tmall_beh_train_seed{seed}.pt",
        "teacher_trajectory_path": root / f"teacher_trajectories/MBHT_trajectory4_tmall_beh_train_seed{seed}.pt",
        "teacher_unified_prefix_topk_path": root / (
            "teacher_unified_prefix_logits/"
            f"MBHT_unified_prefix_top100_trajectory_tmall_beh_train_seed{seed}.pt"
        ),
        "teacher_item_embedding_path": root / f"teacher_embeddings/MBHT_item_embedding_tmall_beh_seed{seed}.pt",
        "teacher_prefix_topk_path": root / (
            f"teacher_prefix_logits/MBHT_prefix_top100_trajectory_tmall_beh_train_seed{seed}.pt"
        ),
    }
    splits = {phase: args.data_dir / f"{DATASET}.{phase}.inter" for phase in PHASES}
    return caches, splits


def protocol_signature(args, caches, splits):
    inputs = {}
    for name, path in {**caches, **splits}.items():
        status = path.stat()
        inputs[name] = {"path": str(path), "bytes": status.st_size, "mtime_ns": status.st_mtime_ns}
    code_paths = [
        Path(__file__).resolve(),
        args.project_root / MODEL_FILE,
        args.project_root / BASE_CONFIG,
        args.project_root / "mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient.py",
    ]
    return {
        "dataset": DATASET,
        "teacher_seed": args.teacher_seed,
        "hash_seed": args.hash_seed,
        "candidate_budget": 100,
        "paper_config": copy.deepcopy(PAPER_CONFIG),
        "inputs": inputs,
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in code_paths
        },
    }


def trim_histories(dataset, config, torch):
    """Keep the latest items and their aligned behaviors in each split."""
    features = dataset.inter_feat
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    item_field = config["ITEM_ID_FIELD"] + config["LIST_SUFFIX"]
    behavior_field = config["BEHAVIOR_SEQ_FIELD"]
    items = features[item_field]
    behaviors = features[behavior_field]
    lengths = features[length_field]
    limit = int(config["MAX_ITEM_LIST_LENGTH"])
    if items.shape != behaviors.shape or torch.any((lengths <= 0) | (lengths > items.size(1))):
        raise ValueError("The loaded Tmall histories or behavior sequences do not match their lengths.")
    truncated = int((lengths > limit).sum().item())
    if items.size(1) > limit:
        trimmed_items = items.new_empty((len(lengths), limit))
        trimmed_behaviors = behaviors.new_empty((len(lengths), limit))
        positions = torch.arange(limit, device=items.device).unsqueeze(0)
        for offset in range(0, len(lengths), 4096):
            chunk = slice(offset, offset + 4096)
            start = (lengths[chunk].long() - limit).clamp_min(0).unsqueeze(1)
            indices = start + positions
            trimmed_items[chunk] = items[chunk].gather(1, indices)
            trimmed_behaviors[chunk] = behaviors[chunk].gather(1, indices)
        features[item_field] = trimmed_items
        features[behavior_field] = trimmed_behaviors
        features[length_field] = lengths.clamp_max(limit)
    return {"max_history_length": int(features[length_field].max().item()), "truncated": truncated}


def save_json(path, payload):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent), delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()


def result_path(args, mode, seed):
    return args.output_dir / f"{mode}_student_seed{seed}.json"


def run_worker(args, caches, protocol):
    sys.path.insert(0, str(args.project_root))
    os.chdir(args.project_root)

    import recbole
    import torch
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.trainer import Trainer
    from recbole.utils import init_logger, init_seed
    from dped_supplementary_exp1_model import Mamba4RecDPEDSupplementaryExp1

    mode = args.mode or "global_union"
    seed = args.seed if args.seed is not None else args.student_seeds[0]
    config = Config(
        model=Mamba4RecDPEDSupplementaryExp1,
        dataset=DATASET,
        config_file_list=[str(args.project_root / BASE_CONFIG)],
        config_dict={
            **copy.deepcopy(PAPER_CONFIG),
            **{name: str(path) for name, path in caches.items()},
            "data_path": str(args.data_dir.parent),
            "gpu_id": str(args.gpu_id),
            "use_gpu": not args.check_only,
            "teacher_seed": args.teacher_seed,
            "seed": seed,
            "candidate_space_mode": mode,
            "equal_candidate_hash_seed": args.hash_seed,
            "checkpoint_dir": str(args.output_dir / "checkpoints" / mode / str(seed)),
        },
    )
    if not args.check_only and str(config["device"]).split(":")[0] != "cuda":
        raise RuntimeError("BC-Mamba4Rec training needs CUDA in the project environment.")

    init_seed(seed, config["reproducibility"])
    init_logger(config)
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    split_loaders = dict(zip(PHASES, (train_data, valid_data, test_data)))
    split_counts = {
        phase: len(loader.dataset) for phase, loader in split_loaders.items()
    }
    if min(split_counts.values()) <= 0:
        raise ValueError(f"Empty benchmark split: {split_counts}")
    history_audit = {
        phase: trim_histories(loader.dataset, config, torch)
        for phase, loader in split_loaders.items()
    }
    init_seed(seed + config["local_rank"], config["reproducibility"])
    setup_start = time.perf_counter()
    model = Mamba4RecDPEDSupplementaryExp1(config, train_data.dataset)
    setup_seconds = time.perf_counter() - setup_start
    environment = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "recbole": getattr(recbole, "__version__", "unrecorded"),
        "gpu": None if args.check_only else torch.cuda.get_device_name(config["device"]),
    }
    print(json.dumps({
        "teacher": model.teacher_identity,
        "split_counts": split_counts,
        "history_audit": history_audit,
        "environment": environment,
        "candidate_statistics": model.candidate_statistics,
        "offline_support_preparation_seconds": setup_seconds,
    }, indent=2), flush=True)
    if args.check_only:
        return

    trainer = Trainer(config, model.to(config["device"]))
    validation_curve = []
    best_score = -math.inf
    stalled = 0

    class PatienceReached(Exception):
        """Stop after the fifth consecutive non-improvement."""

    def record_validation(epoch, score):
        nonlocal best_score, stalled
        score = float(score)
        if not math.isfinite(score):
            raise ValueError(f"Non-finite validation NDCG@10 at epoch {epoch + 1}.")
        validation_curve.append({"epoch": epoch + 1, "ndcg@10": score})
        if score > best_score:
            best_score = score
            stalled = 0
        else:
            stalled += 1
        if stalled >= PAPER_CONFIG["stopping_step"]:
            raise PatienceReached

    # RecBole saves the current best checkpoint before calling this callback.
    # Count ties as non-improvements to implement the paper's stated patience.
    fit_start = time.perf_counter()
    try:
        trainer.fit(train_data, valid_data, saved=True, show_progress=False, callback_fn=record_validation)
    except PatienceReached:
        print(f"Early stop at epoch {len(validation_curve)}.", flush=True)
    fit_seconds = time.perf_counter() - fit_start
    test_result = trainer.evaluate(test_data, load_best_model=True, show_progress=False)
    metrics = {name.lower(): float(value) for name, value in test_result.items()}
    if not all(math.isfinite(metrics[name]) for name in METRICS):
        raise ValueError(f"Non-finite full-sort test metrics: {metrics}")

    record = {
        "mode": mode,
        "student_seed": seed,
        "protocol_signature": protocol,
        "effective_config": {key: config[key] for key in PAPER_CONFIG},
        "teacher": model.teacher_identity,
        "split_counts": split_counts,
        "history_audit": history_audit,
        "environment": environment,
        "candidate_statistics": model.candidate_statistics,
        "offline_support_preparation_seconds": setup_seconds,
        "fit_seconds": fit_seconds,
        "epochs_trained": len(validation_curve),
        "validation_curve": validation_curve,
        "best_valid_result": {name.lower(): float(value) for name, value in trainer.best_valid_result.items()},
        "test_result": metrics,
        "checkpoint": str(Path(trainer.saved_model_file).resolve()),
    }
    save_json(result_path(args, mode, seed), record)
    print(f"{mode}, student seed {seed}: {metrics}", flush=True)


def collect_result(path, protocol, mode, seed):
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        record.get("protocol_signature") != protocol
        or record.get("mode") != mode
        or record.get("student_seed") != seed
        or not all(math.isfinite(record["test_result"][name]) for name in METRICS)
    ):
        raise ValueError(f"Result {path} does not match this run. Choose a fresh --output_dir.")
    return record


def summarize(args, protocol):
    grid = {
        mode: [collect_result(result_path(args, mode, seed), protocol, mode, seed) for seed in args.student_seeds]
        for mode in METHODS
    }
    reference = grid["global_union"][0]
    for record in grid["global_union"] + grid["past_only"]:
        for key in ("teacher", "split_counts", "history_audit", "effective_config", "candidate_statistics"):
            if record[key] != reference[key]:
                raise RuntimeError(f"Runs disagree on {key}; do not combine their results.")

    methods = {}
    for mode, records in grid.items():
        methods[mode] = {}
        for name in METRICS:
            values = [record["test_result"][name] for record in records]
            methods[mode][name] = {
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else None,
            }

    paired = []
    for seed, global_run, past_run in zip(args.student_seeds, grid["global_union"], grid["past_only"]):
        row = {"student_seed": seed}
        for name in METRICS:
            global_score = global_run["test_result"][name]
            past_score = past_run["test_result"][name]
            row[f"global_{name}"] = global_score
            row[f"past_{name}"] = past_score
            row[f"global_minus_past_{name}"] = global_score - past_score
        paired.append(row)

    summary = {
        "protocol_signature": protocol,
        "student_seeds": args.student_seeds,
        "teacher": reference["teacher"],
        "split_counts": reference["split_counts"],
        "history_audit": reference["history_audit"],
        "effective_config": reference["effective_config"],
        "candidate_statistics": reference["candidate_statistics"],
        "methods": methods,
        "paired_results": paired,
    }
    save_json(args.output_dir / "summary.json", summary)
    with (args.output_dir / "paired_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "metric", "mean", "sample_std", "n_student_seeds"])
        for mode, results in methods.items():
            for name, values in results.items():
                writer.writerow([mode, name, values["mean"], values["sample_std"], len(args.student_seeds)])
    print(f"Summary: {args.output_dir / 'summary.csv'}", flush=True)


def main():
    args = parse_args()
    caches, splits = experiment_files(args)
    if args.check_only or args.mode is not None:
        protocol = protocol_signature(args, caches, splits)
        run_worker(args, caches, protocol)
        return

    if not args.dry_run:
        protocol = protocol_signature(args, caches, splits)
        args.output_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.student_seeds:
        for mode in METHODS:
            path = result_path(args, mode, seed)
            if not args.dry_run and path.is_file():
                collect_result(path, protocol, mode, seed)
                print(f"Reusing completed run: {path}", flush=True)
                continue
            command = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--project_root", str(args.project_root),
                "--data_dir", str(args.data_dir),
                "--output_dir", str(args.output_dir),
                "--gpu_id", str(args.gpu_id),
                "--teacher_seed", str(args.teacher_seed),
                "--hash_seed", str(args.hash_seed),
                "--mode", mode,
                "--seed", str(seed),
            ]
            print(f"RUN: {shlex.join(command)}", flush=True)
            if not args.dry_run:
                subprocess.run(command, cwd=args.project_root, check=True)
    if not args.dry_run:
        summarize(args, protocol)


if __name__ == "__main__":
    main()
