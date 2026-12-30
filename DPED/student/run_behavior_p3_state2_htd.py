import argparse
from logging import getLogger

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import get_environment, init_logger, init_seed, set_color

from mamba4rec_behavior_p3_state2_htd import (
    Mamba4RecBehaviorP3State2HTD,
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
    parser.add_argument("--teacher_trajectory_path", type=str, default=None)
    parser.add_argument("--htd_enabled", type=parse_bool, default=None)
    parser.add_argument("--htd_weight", type=float, default=None)
    parser.add_argument("--htd_num_groups", type=int, default=None)
    parser.add_argument("--htd_gamma", type=float, default=None)
    parser.add_argument("--htd_group_topology", type=str, default=None)
    parser.add_argument(
        "--htd_initial_temperature",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--htd_final_temperature",
        type=float,
        default=None,
    )
    parser.add_argument("--htd_anneal_steps", type=int, default=None)
    parser.add_argument(
        "--htd_positive_entity_only",
        type=parse_bool,
        default=None,
    )
    parser.add_argument(
        "--htd_cross_group_only",
        type=parse_bool,
        default=None,
    )
    return parser.parse_args()


def build_config(args):
    # Paired-seed protocol: student seed S uses teacher states from seed S.
    trajectory_path = args.teacher_trajectory_path
    if trajectory_path is None:
        trajectory_path = (
            "./teacher_trajectories/"
            f"MBHT_trajectory4_tmall_beh_train_seed{args.seed}.pt"
        )

    overrides = {
        "gpu_id": str(args.gpu_id),
        "seed": args.seed,
        "teacher_trajectory_path": trajectory_path,
    }
    optional_overrides = {
        "htd_enabled": args.htd_enabled,
        "htd_weight": args.htd_weight,
        "htd_num_groups": args.htd_num_groups,
        "htd_gamma": args.htd_gamma,
        "htd_group_topology": args.htd_group_topology,
        "htd_initial_temperature": args.htd_initial_temperature,
        "htd_final_temperature": args.htd_final_temperature,
        "htd_anneal_steps": args.htd_anneal_steps,
        "htd_positive_entity_only": args.htd_positive_entity_only,
        "htd_cross_group_only": args.htd_cross_group_only,
    }
    for key, value in optional_overrides.items():
        if value is not None:
            overrides[key] = value

    return Config(
        model=Mamba4RecBehaviorP3State2HTD,
        config_file_list=["config_behavior_p3_state2_htd.yaml"],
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
    model = Mamba4RecBehaviorP3State2HTD(
        config,
        train_data.dataset,
    ).to(config["device"])
    logger.info(model)

    teacher_samples = (
        len(model.teacher_trajectory_store)
        if model.teacher_trajectory_store is not None
        else 0
    )
    teacher_dim = (
        model.teacher_trajectory_store.hidden_size
        if model.teacher_trajectory_store is not None
        else 0
    )
    logger.info(
        "HTD setup: "
        f"trajectory_path={config['teacher_trajectory_path']}, "
        f"teacher_samples={teacher_samples}, "
        f"teacher_dim={teacher_dim}, "
        f"lambda_htd={config['htd_weight']}, "
        f"groups={config['htd_num_groups']}, "
        f"gamma={config['htd_gamma']}, "
        f"group_topology={config['htd_group_topology']}, "
        f"initial_T={config['htd_initial_temperature']}, "
        f"final_T={config['htd_final_temperature']}, "
        f"anneal_steps={model.htd_anneal_steps}, "
        f"positive_entity_only={config['htd_positive_entity_only']}, "
        f"cross_group_only={config['htd_cross_group_only']}"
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
        f"htd={scalar_or_none(model.last_htd_loss)}"
    )
    logger.info(
        "Last training-batch HTD diagnostics: "
        f"{model.last_htd_diagnostics}"
    )
