import argparse
from logging import getLogger

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.trainer import Trainer
from recbole.utils import get_environment, init_logger, init_seed, set_color

from mamba4rec_behavior_p3_state2_rrd import (
    Mamba4RecBehaviorP3State2RRD,
)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--teacher_topk_path", type=str, default=None)
    parser.add_argument("--rrd_teacher_topk", type=int, default=None)
    parser.add_argument("--rrd_interesting_count", type=int, default=None)
    parser.add_argument("--rrd_uninteresting_count", type=int, default=None)
    parser.add_argument(
        "--rrd_sampling_temperature",
        type=float,
        default=None,
    )
    parser.add_argument("--rrd_weight", type=float, default=None)
    return parser.parse_args()


def build_config(args):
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
    for argument_name in (
        "rrd_teacher_topk",
        "rrd_interesting_count",
        "rrd_uninteresting_count",
        "rrd_sampling_temperature",
        "rrd_weight",
    ):
        value = getattr(args, argument_name)
        if value is not None:
            overrides[argument_name] = value

    return Config(
        model=Mamba4RecBehaviorP3State2RRD,
        config_file_list=["config_behavior_p3_state2_rrd.yaml"],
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
    model = Mamba4RecBehaviorP3State2RRD(
        config,
        train_data.dataset,
    ).to(config["device"])
    logger.info(model)
    logger.info(
        "Loaded RRD teacher ranking: "
        f"path={config['teacher_topk_path']}, "
        f"samples={len(model.teacher_topk_store)}, "
        f"teacher_topk={model.teacher_topk_store.topk}, "
        f"interesting={config['rrd_interesting_count']}, "
        f"uninteresting={config['rrd_uninteresting_count']}, "
        f"sampling_T={config['rrd_sampling_temperature']}, "
        f"lambda={config['rrd_weight']}"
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
        f"rrd={scalar_or_none(model.last_rrd_loss)}"
    )
    logger.info(
        "Last training-batch RRD diagnostics: "
        f"{model.last_rrd_diagnostics}"
    )
