import argparse
from logging import getLogger

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import get_environment, init_logger, init_seed, set_color

from mamba4rec_behavior_p3_state2_kd import Mamba4RecBehaviorP3State2KD


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--teacher_topk_path", type=str, default=None)
    parser.add_argument("--kd_temperature", type=float, default=None)
    parser.add_argument("--kd_weight", type=float, default=None)
    return parser.parse_args()


def build_config(args):
    teacher_path = args.teacher_topk_path
    if teacher_path is None:
        teacher_path = (
            "./teacher_logits/"
            f"MBHT_top100_tmall_beh_train_seed{args.seed}.pt"
        )

    overrides = {
        "gpu_id": str(args.gpu_id),
        "seed": args.seed,
        "teacher_topk_path": teacher_path,
    }
    if args.kd_temperature is not None:
        overrides["kd_temperature"] = args.kd_temperature
    if args.kd_weight is not None:
        overrides["kd_weight"] = args.kd_weight

    return Config(
        model=Mamba4RecBehaviorP3State2KD,
        config_file_list=["config_behavior_p3_state2_kd.yaml"],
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
    model = Mamba4RecBehaviorP3State2KD(
        config,
        train_data.dataset,
    ).to(config["device"])
    logger.info(model)
    logger.info(
        "Loaded teacher Top-K data: "
        f"path={config['teacher_topk_path']}, "
        f"samples={len(model.teacher_topk_store)}, "
        f"K={model.teacher_topk_store.topk}, "
        f"T={config['kd_temperature']}, "
        f"lambda={config['kd_weight']}"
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

    environment_tb = get_environment(config)
    logger.info(
        "The running environment of this training is as follows:\n"
        + environment_tb.draw()
    )
    logger.info(set_color("best valid ", "yellow") + f": {best_valid_result}")
    logger.info(set_color("test result", "yellow") + f": {test_result}")
    logger.info(f"delta scales: {model.get_state2_scales()}")
    logger.info(
        "transition scales: "
        f"{[layer.transition_scale.item() for layer in model.mamba_layers]}"
    )
