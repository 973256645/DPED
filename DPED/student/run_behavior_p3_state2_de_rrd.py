import argparse
from logging import getLogger

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import get_environment, init_logger, init_seed, set_color

from mamba4rec_behavior_p3_state2_de_rrd import (
    Mamba4RecBehaviorP3State2DERRD,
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
    parser.add_argument("--teacher_topk_path", type=str, default=None)
    parser.add_argument("--teacher_trajectory_path", type=str, default=None)

    parser.add_argument("--rrd_enabled", type=parse_bool, default=None)
    parser.add_argument("--rrd_teacher_topk", type=int, default=None)
    parser.add_argument("--rrd_interesting_count", type=int, default=None)
    parser.add_argument("--rrd_uninteresting_count", type=int, default=None)
    parser.add_argument(
        "--rrd_sampling_temperature",
        type=float,
        default=None,
    )
    parser.add_argument("--rrd_weight", type=float, default=None)

    parser.add_argument("--de_enabled", type=parse_bool, default=None)
    parser.add_argument("--de_weight", type=float, default=None)
    parser.add_argument("--de_num_experts", type=int, default=None)
    parser.add_argument(
        "--de_initial_temperature",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--de_final_temperature",
        type=float,
        default=None,
    )
    parser.add_argument("--de_anneal_steps", type=int, default=None)
    parser.add_argument("--de_normalize", type=parse_bool, default=None)
    return parser.parse_args()


def build_config(args):
    # Paired-seed protocol: student seed S uses teacher files from seed S.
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
    optional_overrides = {
        "rrd_enabled": args.rrd_enabled,
        "rrd_teacher_topk": args.rrd_teacher_topk,
        "rrd_interesting_count": args.rrd_interesting_count,
        "rrd_uninteresting_count": args.rrd_uninteresting_count,
        "rrd_sampling_temperature": args.rrd_sampling_temperature,
        "rrd_weight": args.rrd_weight,
        "de_enabled": args.de_enabled,
        "de_weight": args.de_weight,
        "de_num_experts": args.de_num_experts,
        "de_initial_temperature": args.de_initial_temperature,
        "de_final_temperature": args.de_final_temperature,
        "de_anneal_steps": args.de_anneal_steps,
        "de_normalize": args.de_normalize,
    }
    for key, value in optional_overrides.items():
        if value is not None:
            overrides[key] = value

    return Config(
        model=Mamba4RecBehaviorP3State2DERRD,
        config_file_list=["config_behavior_p3_state2_de_rrd.yaml"],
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
    model = Mamba4RecBehaviorP3State2DERRD(
        config,
        train_data.dataset,
    ).to(config["device"])
    logger.info(model)

    rrd_samples = (
        len(model.teacher_topk_store)
        if model.teacher_topk_store is not None
        else 0
    )
    de_samples = (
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
        "DE-RRD setup: "
        f"topk_path={config['teacher_topk_path']}, "
        f"trajectory_path={config['teacher_trajectory_path']}, "
        f"rrd_samples={rrd_samples}, "
        f"de_samples={de_samples}, "
        f"teacher_dim={teacher_dim}, "
        f"lambda_rrd={config['rrd_weight']}, "
        f"lambda_de={config['de_weight']}, "
        f"experts={config['de_num_experts']}, "
        f"initial_T={config['de_initial_temperature']}, "
        f"final_T={config['de_final_temperature']}, "
        f"anneal_steps={model.de_anneal_steps}, "
        f"normalize={config['de_normalize']}"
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
        f"rrd={scalar_or_none(model.last_rrd_loss)}, "
        f"de={scalar_or_none(model.last_de_loss)}"
    )
    logger.info(
        "Last training-batch RRD diagnostics: "
        f"{model.last_rrd_diagnostics}"
    )
    logger.info(
        "Last training-batch DE diagnostics: "
        f"{model.last_de_diagnostics}"
    )
