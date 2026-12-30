import argparse
from logging import getLogger

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import get_environment, init_logger, init_seed, set_color

from mamba4rec_behavior_p3_state2_kd_trajectory import (
    Mamba4RecBehaviorP3State2KDTrajectory,
)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--teacher_topk_path", type=str, default=None)
    parser.add_argument("--teacher_trajectory_path", type=str, default=None)
    parser.add_argument("--kd_temperature", type=float, default=None)
    parser.add_argument("--kd_weight", type=float, default=None)
    parser.add_argument("--trajectory_weight", type=float, default=None)
    return parser.parse_args()


def build_config(args):
    topk_path = args.teacher_topk_path
    if topk_path is None:
        topk_path = (
            "./teacher_logits/"
            f"MBHT_top100_tmall_beh_train_seed{args.seed}.pt"
        )
    trajectory_path = args.teacher_trajectory_path
    if trajectory_path is None:
        trajectory_path = (
            "./teacher_trajectories/"
            f"MBHT_trajectory4_tmall_beh_train_seed{args.seed}.pt"
        )

    overrides = {
        "gpu_id": str(args.gpu_id),
        "seed": args.seed,
        "teacher_topk_path": topk_path,
        "teacher_trajectory_path": trajectory_path,
    }
    if args.kd_temperature is not None:
        overrides["kd_temperature"] = args.kd_temperature
    if args.kd_weight is not None:
        overrides["kd_weight"] = args.kd_weight
    if args.trajectory_weight is not None:
        overrides["trajectory_weight"] = args.trajectory_weight

    return Config(
        model=Mamba4RecBehaviorP3State2KDTrajectory,
        config_file_list=[
            "config_behavior_p3_state2_kd_trajectory.yaml"
        ],
        config_dict=overrides,
    )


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

    model = Mamba4RecBehaviorP3State2KDTrajectory(
        config, train_data.dataset
    ).to(config["device"])
    logger.info(model)
    logger.info(
        "Distillation data loaded: "
        f"Top-K={len(model.teacher_topk_store)} samples, "
        f"trajectory={len(model.teacher_trajectory_store)} samples, "
        f"prefixes={model.teacher_trajectory_store.num_prefixes}, "
        f"T={config['kd_temperature']}, "
        f"lambda_logit={config['kd_weight']}, "
        f"lambda_trajectory={config['trajectory_weight']}"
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
