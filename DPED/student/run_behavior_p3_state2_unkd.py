import argparse
from logging import getLogger

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import get_environment, init_logger, init_seed, set_color

from mamba4rec_behavior_p3_state2_unkd import (
    Mamba4RecBehaviorP3State2UnKD,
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
    parser.add_argument("--unkd_enabled", type=parse_bool, default=None)
    parser.add_argument("--unkd_weight", type=float, default=None)
    parser.add_argument("--unkd_teacher_topk", type=int, default=None)
    parser.add_argument("--unkd_num_groups", type=int, default=None)
    parser.add_argument("--unkd_sample_num", type=int, default=None)
    parser.add_argument(
        "--unkd_rank_temperature",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--unkd_group_weight_power",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--unkd_exclude_history",
        type=parse_bool,
        default=None,
    )
    parser.add_argument(
        "--unkd_exclude_target",
        type=parse_bool,
        default=None,
    )
    parser.add_argument(
        "--unkd_validate_targets",
        type=parse_bool,
        default=None,
    )
    parser.add_argument(
        "--unkd_max_resample_attempts",
        type=int,
        default=None,
    )
    return parser.parse_args()


def build_config(args):
    # Paired-seed protocol: student seed S uses teacher Top-K from seed S.
    teacher_topk_path = args.teacher_topk_path
    if teacher_topk_path is None:
        teacher_topk_path = (
            "./teacher_logits/"
            f"MBHT_top100_tmall_beh_train_seed{args.seed}.pt"
        )

    overrides = {
        "gpu_id": str(args.gpu_id),
        "seed": args.seed,
        "teacher_topk_path": teacher_topk_path,
    }
    optional_overrides = {
        "unkd_enabled": args.unkd_enabled,
        "unkd_weight": args.unkd_weight,
        "unkd_teacher_topk": args.unkd_teacher_topk,
        "unkd_num_groups": args.unkd_num_groups,
        "unkd_sample_num": args.unkd_sample_num,
        "unkd_rank_temperature": args.unkd_rank_temperature,
        "unkd_group_weight_power": args.unkd_group_weight_power,
        "unkd_exclude_history": args.unkd_exclude_history,
        "unkd_exclude_target": args.unkd_exclude_target,
        "unkd_validate_targets": args.unkd_validate_targets,
        "unkd_max_resample_attempts": args.unkd_max_resample_attempts,
    }
    for key, value in optional_overrides.items():
        if value is not None:
            overrides[key] = value

    return Config(
        model=Mamba4RecBehaviorP3State2UnKD,
        config_file_list=["config_behavior_p3_state2_unkd.yaml"],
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
    model = Mamba4RecBehaviorP3State2UnKD(
        config,
        train_data.dataset,
    ).to(config["device"])
    logger.info(model)

    teacher_samples = (
        len(model.teacher_topk_store)
        if model.teacher_topk_store is not None
        else 0
    )
    teacher_topk = (
        model.teacher_topk_store.topk
        if model.teacher_topk_store is not None
        else 0
    )
    logger.info(
        "UnKD setup: "
        f"teacher_path={config['teacher_topk_path']}, "
        f"teacher_samples={teacher_samples}, "
        f"teacher_topk={teacher_topk}, "
        f"lambda_unkd={config['unkd_weight']}, "
        f"groups={config['unkd_num_groups']}, "
        f"sample_num={config['unkd_sample_num']}, "
        f"rank_T={config['unkd_rank_temperature']}, "
        f"group_weight_power={config['unkd_group_weight_power']}, "
        f"exclude_history={config['unkd_exclude_history']}, "
        f"exclude_target={config['unkd_exclude_target']}"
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
        f"unkd={scalar_or_none(model.last_unkd_loss)}"
    )
    logger.info(
        "Last training-batch UnKD diagnostics: "
        f"{model.last_unkd_diagnostics}"
    )
