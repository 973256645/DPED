import sys
from logging import getLogger
# from pathlib import Path

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.transform import construct_transform
from recbole.trainer import Trainer
from recbole.utils import (
    get_environment,
    get_flops,
    init_logger,
    init_seed,
    set_color,
)

from mamba4rec_behavior_p3_state2 import Mamba4RecBehaviorP3State2


# def check_behavior_column(config):
#     behavior_field = config["BEHAVIOR_ID_FIELD"]
#     dataset_name = config["dataset"]
#     try:
#         data_path = Path(config["data_path"])
#     except KeyError:
#         data_path = Path("dataset")
#
#     inter_file = data_path / dataset_name / f"{dataset_name}.inter"
#     if not inter_file.exists():
#         return
#
#     header = inter_file.read_text(encoding="utf-8").splitlines()[0].split("\t")
#     field_types = {}
#     for column in header:
#         parts = column.split(":", 1)
#         if len(parts) == 2:
#             field_types[parts[0]] = parts[1]
#
#     if behavior_field not in field_types:
#         raise ValueError(
#             "Mamba4RecBehavior requires a real behavior field in the interaction "
#             f"file. Missing '{behavior_field}:token' in {inter_file}. "
#             f"Current header: {header}."
#         )
#     if field_types[behavior_field] != "token":
#         raise ValueError(
#             "Mamba4RecBehavior requires the behavior field to be token typed. "
#             f"Expected '{behavior_field}:token' in {inter_file}, but found "
#             f"'{behavior_field}:{field_types[behavior_field]}'."
#         )


if __name__ == '__main__':

    config = Config(model=Mamba4RecBehaviorP3State2, config_file_list=['config_behavior_p3_state2.yaml'])
    init_seed(config['seed'], config['reproducibility'])

    # logger initialization
    init_logger(config)
    logger = getLogger()
    logger.info(sys.argv)
    logger.info(config)

    # check_behavior_column(config)

    # dataset filtering
    dataset = create_dataset(config)
    logger.info(dataset)

    # dataset splitting
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # model loading and initialization
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = Mamba4RecBehaviorP3State2(
        config,
        train_data.dataset
    ).to(config["device"])
    logger.info(model)

    transform = construct_transform(config)

    # flops = get_flops(model, dataset, config["device"], logger, transform)
    # logger.info(set_color("FLOPs", "blue") + f": {flops}")

    # trainer loading and initialization
    trainer = Trainer(config, model)

    # model training
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, show_progress=config["show_progress"]
    )

    # model evaluation
    test_result = trainer.evaluate(
        test_data, show_progress=config["show_progress"]
    )

    environment_tb = get_environment(config)
    logger.info(
        "The running environment of this training is as follows:\n"
        + environment_tb.draw()
    )

    logger.info(set_color("best valid ", "yellow") + f": {best_valid_result}")
    logger.info(set_color("test result", "yellow") + f": {test_result}")
    # logger.info(
    #     f"transition scales: {model.get_state2_scales()}"
    # )
    logger.info(
        f"delta scales: {model.get_state2_scales()}"
    )
    logger.info(
        f"transition scales: {[layer.transition_scale.item() for layer in model.mamba_layers]}"
    )
