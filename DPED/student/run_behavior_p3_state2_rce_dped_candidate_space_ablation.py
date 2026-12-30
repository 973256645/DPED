import argparse
import json
from logging import getLogger
from pathlib import Path

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import get_environment, init_logger, init_seed, set_color

from mamba4rec_behavior_p3_state2_rce_dped_candidate_space_ablation import (
    Mamba4RecBehaviorP3State2RCEDPEDCandidateSpaceAblation,
)


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(
        "Expected a boolean value: true/false or 1/0."
    )


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument(
        "--teacher_seed",
        type=int,
        default=None,
        help="Teacher artifact seed; defaults to the student seed.",
    )
    parser.add_argument("--teacher_topk_path", type=str, default=None)
    parser.add_argument("--teacher_trajectory_path", type=str, default=None)
    parser.add_argument(
        "--teacher_unified_prefix_topk_path",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--teacher_item_embedding_path",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--candidate_space_mode",
        type=str,
        choices=("global_union", "adjacent_union", "final_topk"),
        default="global_union",
    )
    parser.add_argument(
        "--equal_candidate_count_enabled",
        type=parse_bool,
        default=False,
        help=(
            "Use the same per-sample, per-prefix candidate count for all "
            "three candidate-space strategies."
        ),
    )
    parser.add_argument(
        "--equal_candidate_target_count",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--equal_candidate_hash_seed",
        type=int,
        default=20260924,
        help="Fixed label-free priority seed shared by every run.",
    )
    parser.add_argument(
        "--result_json",
        type=str,
        default=None,
        help="Optional machine-readable output for multi-seed aggregation.",
    )

    parser.add_argument("--rce_kd_enabled", type=parse_bool, default=None)
    parser.add_argument("--rce_kd_weight", type=float, default=None)
    parser.add_argument("--rce_kd_teacher_topk", type=int, default=None)
    parser.add_argument("--rce_kd_student_topk", type=int, default=None)
    parser.add_argument(
        "--rce_kd_interesting_count",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--rce_kd_student_pool_size",
        type=int,
        default=None,
    )
    parser.add_argument("--rce_kd_temperature", type=float, default=None)
    parser.add_argument(
        "--rce_kd_sampling_temperature",
        type=float,
        default=None,
    )
    parser.add_argument("--rce_kd_beta", type=float, default=None)
    parser.add_argument(
        "--rce_kd_sample_rank",
        type=parse_bool,
        default=None,
    )
    parser.add_argument(
        "--rce_kd_max_teacher_count",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--rce_kd_exclude_history",
        type=parse_bool,
        default=None,
    )
    parser.add_argument(
        "--rce_kd_exclude_target",
        type=parse_bool,
        default=None,
    )
    parser.add_argument(
        "--rce_kd_validate_targets",
        type=parse_bool,
        default=None,
    )

    parser.add_argument("--trajectory_weight", type=float, default=None)
    parser.add_argument(
        "--prefix_distribution_temperature",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--prefix_distribution_weight",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--evolution_temperature",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--direction_trajectory_weight",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--magnitude_trajectory_weight",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--magnitude_smooth_l1_beta",
        type=float,
        default=None,
    )
    return parser.parse_args()


def build_config(args):
    teacher_seed = args.seed if args.teacher_seed is None else args.teacher_seed
    teacher_topk_path = args.teacher_topk_path
    if teacher_topk_path is None:
        teacher_topk_path = (
            "./teacher_logits/"
            f"MBHT_top100_tmall_beh_train_seed{teacher_seed}.pt"
        )

    teacher_trajectory_path = args.teacher_trajectory_path
    if teacher_trajectory_path is None:
        teacher_trajectory_path = (
            "./teacher_trajectories/"
            f"MBHT_trajectory4_tmall_beh_train_seed{teacher_seed}.pt"
        )

    teacher_unified_prefix_topk_path = (
        args.teacher_unified_prefix_topk_path
    )
    if teacher_unified_prefix_topk_path is None:
        teacher_unified_prefix_topk_path = (
            "./teacher_unified_prefix_logits/"
            "MBHT_unified_prefix_top100_trajectory_"
            f"tmall_beh_train_seed{teacher_seed}.pt"
        )

    teacher_item_embedding_path = args.teacher_item_embedding_path
    if teacher_item_embedding_path is None:
        teacher_item_embedding_path = (
            "./teacher_embeddings/"
            f"MBHT_item_embedding_tmall_beh_seed{teacher_seed}.pt"
        )

    overrides = {
        "gpu_id": str(args.gpu_id),
        "seed": args.seed,
        "teacher_seed": teacher_seed,
        "teacher_topk_path": teacher_topk_path,
        "teacher_trajectory_path": teacher_trajectory_path,
        "teacher_unified_prefix_topk_path": (
            teacher_unified_prefix_topk_path
        ),
        "teacher_item_embedding_path": teacher_item_embedding_path,
        "candidate_space_mode": args.candidate_space_mode,
        "equal_candidate_count_enabled": (
            args.equal_candidate_count_enabled
        ),
        "equal_candidate_target_count": (
            args.equal_candidate_target_count
        ),
        "equal_candidate_hash_seed": args.equal_candidate_hash_seed,
    }
    optional_names = (
        "rce_kd_enabled",
        "rce_kd_weight",
        "rce_kd_teacher_topk",
        "rce_kd_student_topk",
        "rce_kd_interesting_count",
        "rce_kd_student_pool_size",
        "rce_kd_temperature",
        "rce_kd_sampling_temperature",
        "rce_kd_beta",
        "rce_kd_sample_rank",
        "rce_kd_max_teacher_count",
        "rce_kd_exclude_history",
        "rce_kd_exclude_target",
        "rce_kd_validate_targets",
        "trajectory_weight",
        "prefix_distribution_temperature",
        "prefix_distribution_weight",
        "evolution_temperature",
        "direction_trajectory_weight",
        "magnitude_trajectory_weight",
        "magnitude_smooth_l1_beta",
    )
    for name in optional_names:
        value = getattr(args, name)
        if value is not None:
            overrides[name] = value

    return Config(
        model=Mamba4RecBehaviorP3State2RCEDPEDCandidateSpaceAblation,
        config_file_list=["config_behavior_p3_state2_rce_dped.yaml"],
        config_dict=overrides,
    )


def scalar_diagnostics(diagnostics):
    if diagnostics is None:
        return None
    result = {}
    for name, value in diagnostics.items():
        if hasattr(value, "detach"):
            result[name] = float(value.detach().cpu().item())
        else:
            result[name] = float(value)
    return result


def scalar_or_none(value):
    if value is None:
        return None
    return float(value.detach().cpu().item())


def json_scalars(mapping):
    result = {}
    for key, value in mapping.items():
        if hasattr(value, "item"):
            value = value.item()
        result[str(key)] = float(value)
    return result


def protocol_signature(config, model):
    """Fields that must remain identical across the nine control runs."""
    teacher_metadata = getattr(model.teacher_topk_store, "metadata", {})
    return {
        "dataset": str(config["dataset"]),
        "student_model": "P3-State2",
        "teacher_model": str(teacher_metadata.get("teacher", "MBHT")),
        "teacher_seed": int(config["teacher_seed"]),
        "teacher_checkpoint": str(
            teacher_metadata.get("checkpoint", "")
        ),
        "teacher_checkpoint_sha256": str(
            teacher_metadata.get("checkpoint_sha256", "")
        ),
        "teacher_topk_path": str(config["teacher_topk_path"]),
        "teacher_trajectory_path": str(config["teacher_trajectory_path"]),
        "teacher_unified_prefix_topk_path": str(
            config["teacher_unified_prefix_topk_path"]
        ),
        "teacher_item_embedding_path": str(
            config["teacher_item_embedding_path"]
        ),
        "benchmark_filename": list(config["benchmark_filename"]),
        "max_item_list_length": int(config["MAX_ITEM_LIST_LENGTH"]),
        "epochs": int(config["epochs"]),
        "train_batch_size": int(config["train_batch_size"]),
        "eval_batch_size": int(config["eval_batch_size"]),
        "learning_rate": float(config["learning_rate"]),
        "stopping_step": int(config["stopping_step"]),
        "valid_metric": str(config["valid_metric"]),
        "topk": list(config["topk"]),
        "rce_kd_weight": float(config["rce_kd_weight"]),
        "trajectory_weight": float(config["trajectory_weight"]),
        "prefix_distribution_weight": float(
            config["prefix_distribution_weight"]
        ),
        "prefix_distribution_temperature": float(
            config["prefix_distribution_temperature"]
        ),
        "direction_trajectory_weight": float(
            config["direction_trajectory_weight"]
        ),
        "magnitude_trajectory_weight": float(
            config["magnitude_trajectory_weight"]
        ),
        "equal_candidate_target_count": int(
            config["equal_candidate_target_count"]
        ),
        "equal_candidate_hash_seed": int(
            config["equal_candidate_hash_seed"]
        ),
        "selection_rule_uses_test_labels": False,
    }


if __name__ == "__main__":
    args = get_args()
    config = build_config(args)

    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()
    logger.info(config)

    dataset = create_dataset(config)
    logger.info(dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    init_seed(
        config["seed"] + config["local_rank"],
        config["reproducibility"],
    )
    model = Mamba4RecBehaviorP3State2RCEDPEDCandidateSpaceAblation(
        config,
        train_data.dataset,
    ).to(config["device"])
    logger.info(model)

    logger.info(
        "RCE-DPED candidate-space ablation setup: "
        f"candidate_space_mode={config['candidate_space_mode']}, "
        f"equal_candidate_count="
        f"{config['equal_candidate_count_enabled']}, "
        f"equal_candidate_target="
        f"{config['equal_candidate_target_count']}, "
        f"equal_candidate_hash_seed="
        f"{config['equal_candidate_hash_seed']}, "
        f"student_seed={config['seed']}, "
        f"teacher_seed={config['teacher_seed']}, "
        f"topk_path={config['teacher_topk_path']}, "
        f"trajectory_path={config['teacher_trajectory_path']}, "
        f"unified_prefix_path="
        f"{config['teacher_unified_prefix_topk_path']}, "
        f"item_embedding_path={config['teacher_item_embedding_path']}, "
        f"lambda_rce={config['rce_kd_weight']}, "
        f"lambda_state={config['trajectory_weight']}, "
        f"lambda_prefix={config['prefix_distribution_weight']}, "
        f"lambda_direction={config['direction_trajectory_weight']}, "
        f"lambda_magnitude={config['magnitude_trajectory_weight']}, "
        "prefix_extraction=single_causal_pass, "
        "teacher_trajectory_fetches_per_batch=1"
    )

    trainer = Trainer(config, model)
    best_valid_score, best_valid_result = trainer.fit(
        train_data,
        valid_data,
        show_progress=config["show_progress"],
    )
    test_result = trainer.evaluate(
        test_data,
        show_progress=config["show_progress"],
    )

    logger.info(
        "The running environment of this training is as follows:\n"
        + get_environment(config).draw()
    )
    logger.info(set_color("best valid ", "yellow") + f": {best_valid_result}")
    logger.info(set_color("test result", "yellow") + f": {test_result}")
    logger.info(f"delta scales: {model.get_state2_scales()}")
    logger.info(
        "transition scales: "
        f"{[layer.transition_scale.item() for layer in model.mamba_layers]}"
    )
    logger.info(
        "Last training-batch component losses: "
        f"rec={scalar_or_none(model.last_rec_loss)}, "
        f"rce_kd={scalar_or_none(model.last_rce_kd_loss)}, "
        f"state={scalar_or_none(model.last_trajectory_loss)}, "
        f"prefix={scalar_or_none(model.last_prefix_distribution_loss)}, "
        f"direction={scalar_or_none(model.last_direction_trajectory_loss)}, "
        f"magnitude={scalar_or_none(model.last_magnitude_trajectory_loss)}"
    )
    logger.info(
        "Last training-batch RCE-KD diagnostics: "
        f"{model.last_rce_kd_diagnostics}"
    )
    logger.info(
        "Last training-batch candidate-space diagnostics: "
        f"{scalar_diagnostics(model.last_direction_magnitude_diagnostics)}"
    )
    logger.info(
        "Last training-batch efficiency diagnostics: "
        f"{scalar_diagnostics(model.last_efficiency_diagnostics)}"
    )
    candidate_statistics = model.get_equal_candidate_statistics()
    logger.info(
        "Aggregate equal-candidate statistics: "
        f"{candidate_statistics}"
    )

    if args.result_json is not None:
        output = {
            "student_seed": int(config["seed"]),
            "candidate_space_mode": str(config["candidate_space_mode"]),
            "equal_candidate_count_enabled": bool(
                config["equal_candidate_count_enabled"]
            ),
            "protocol_signature": protocol_signature(config, model),
            "best_valid_score": float(best_valid_score),
            "best_valid_result": json_scalars(best_valid_result),
            "test_result": json_scalars(test_result),
            "candidate_statistics": candidate_statistics,
            "last_batch_candidate_diagnostics": scalar_diagnostics(
                model.last_direction_magnitude_diagnostics
            ),
        }
        result_path = Path(args.result_json)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(
            json.dumps(output, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        logger.info(f"Saved machine-readable result: {result_path}")
