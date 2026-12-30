import argparse
from logging import getLogger

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import get_environment, init_logger, init_seed, set_color

from mamba4rec_behavior_p3_state2_rce_kd_SharedTeacher import (
    Mamba4RecBehaviorP3State2RCEKDSharedTeacher,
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
        "--teacher_item_embedding_path",
        type=str,
        default=None,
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
    parser.add_argument(
        "--rce_kd_temperature",
        type=float,
        default=None,
    )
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
    return parser.parse_args()


def build_config(args):
    # Student randomness and teacher artifacts can use different seeds.
    teacher_seed = (
        args.seed if args.teacher_seed is None else args.teacher_seed
    )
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
        "teacher_item_embedding_path": teacher_item_embedding_path,
    }
    optional_overrides = {
        "rce_kd_enabled": args.rce_kd_enabled,
        "rce_kd_weight": args.rce_kd_weight,
        "rce_kd_teacher_topk": args.rce_kd_teacher_topk,
        "rce_kd_student_topk": args.rce_kd_student_topk,
        "rce_kd_interesting_count": args.rce_kd_interesting_count,
        "rce_kd_student_pool_size": args.rce_kd_student_pool_size,
        "rce_kd_temperature": args.rce_kd_temperature,
        "rce_kd_sampling_temperature": (
            args.rce_kd_sampling_temperature
        ),
        "rce_kd_beta": args.rce_kd_beta,
        "rce_kd_sample_rank": args.rce_kd_sample_rank,
        "rce_kd_max_teacher_count": args.rce_kd_max_teacher_count,
        "rce_kd_exclude_history": args.rce_kd_exclude_history,
        "rce_kd_exclude_target": args.rce_kd_exclude_target,
        "rce_kd_validate_targets": args.rce_kd_validate_targets,
    }
    for key, value in optional_overrides.items():
        if value is not None:
            overrides[key] = value

    return Config(
        model=Mamba4RecBehaviorP3State2RCEKDSharedTeacher,
        config_file_list=["config_behavior_p3_state2_rce_kd.yaml"],
        config_dict=overrides,
    )


def scalar_or_none(value):
    if value is None:
        return None
    return float(value.detach().cpu().item())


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
    model = Mamba4RecBehaviorP3State2RCEKDSharedTeacher(
        config,
        train_data.dataset,
    ).to(config["device"])
    logger.info(model)

    teacher_samples = (
        len(model.teacher_topk_store)
        if model.teacher_topk_store is not None
        else 0
    )
    teacher_dim = (
        model.teacher_trajectory_store.hidden_size
        if model.teacher_trajectory_store is not None
        else 0
    )
    logger.info(
        "RCE-KD SharedTeacher setup: "
        f"student_seed={config['seed']}, "
        f"teacher_seed={config['teacher_seed']}, "
        f"topk_path={config['teacher_topk_path']}, "
        f"trajectory_path={config['teacher_trajectory_path']}, "
        f"item_embedding_path={config['teacher_item_embedding_path']}, "
        f"teacher_samples={teacher_samples}, "
        f"teacher_dim={teacher_dim}, "
        f"lambda_rce={config['rce_kd_weight']}, "
        f"K={config['rce_kd_student_topk']}, "
        f"L={config['rce_kd_interesting_count']}, "
        f"mxK={config['rce_kd_student_pool_size']}, "
        f"tau={config['rce_kd_temperature']}, "
        f"sampling_T={config['rce_kd_sampling_temperature']}, "
        f"beta={config['rce_kd_beta']}, "
        f"sample_rank={config['rce_kd_sample_rank']}, "
        f"exclude_history={config['rce_kd_exclude_history']}, "
        f"exclude_target={config['rce_kd_exclude_target']}"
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
        f"rce_kd={scalar_or_none(model.last_rce_kd_loss)}"
    )
    logger.info(
        "Last training-batch RCE-KD diagnostics: "
        f"{model.last_rce_kd_diagnostics}"
    )
