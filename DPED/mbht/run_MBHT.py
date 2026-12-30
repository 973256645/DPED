import argparse
from filecmp import cmp as files_equal
from logging import getLogger
import os
from pathlib import Path
from shutil import copyfile
from recbole.config import Config
from recbole.data import create_dataset
from recbole.data.utils import get_dataloader
from recbole.data.dataloader import FullSortEvalDataLoader
from recbole.sampler import Sampler
from recbole.utils import init_logger, init_seed, get_model, get_trainer, set_color


TAOBAO_DATASET = "tmall_beh"
BENCHMARK_PHASES = ["train", "valid", "test"]
EXPECTED_HEADER = "session_id:token\titem_id_list:token_seq\titem_type_list:token_seq\titem_id:token"
EXPECTED_RESULT_KEYS = {"hit@10", "ndcg@10", "mrr@10"}


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2020)
    return parser.parse_args()


def ensure_taobao_benchmark_files(logger):
    data_dir = Path("dataset") / TAOBAO_DATASET
    missing_files = []

    for phase in BENCHMARK_PHASES:
        target = data_dir / f"{TAOBAO_DATASET}.{phase}.inter"
        p3_p8_source = data_dir / f"mbht_taobao.{phase}.inter"
        if not target.exists() and p3_p8_source.exists():
            copyfile(p3_p8_source, target)
            logger.info(f"Copied {p3_p8_source} to {target}")
        elif target.exists() and p3_p8_source.exists() and not files_equal(target, p3_p8_source, shallow=False):
            raise ValueError(
                f"{target} differs from {p3_p8_source}. Use the exact fixed P3/P8 {phase} file."
            )
        if not target.exists():
            missing_files.append(str(target))

    if missing_files:
        raise FileNotFoundError(
            "Missing Taobao benchmark files. Provide the fixed P3/P8 train/valid/test files without resplitting: "
            + ", ".join(missing_files)
        )

    for phase in BENCHMARK_PHASES:
        filename = data_dir / f"{TAOBAO_DATASET}.{phase}.inter"
        with filename.open("r", encoding="utf-8") as file:
            header = file.readline().rstrip("\r\n")
        if header != EXPECTED_HEADER:
            raise ValueError(
                f"Unexpected header in {filename}. Expected {EXPECTED_HEADER!r}, got {header!r}."
            )
    logger.info("Taobao benchmark files exist and share the expected header.")


def log_and_validate_final_config(config, logger):
    values = {
        "dataset": config["dataset"],
        "seed": config["seed"],
        "benchmark_filename": config["benchmark_filename"],
        "MAX_ITEM_LIST_LENGTH": config["MAX_ITEM_LIST_LENGTH"],
        "train_batch_size": config["train_batch_size"],
        "eval_batch_size": config["eval_batch_size"],
        "metrics": config["metrics"],
        "topk": config["topk"],
        "valid_metric": config["valid_metric"],
        "customized_eval": config["customized_eval"],
        "eval_args": config["eval_args"],
        "mask_ratio": config["mask_ratio"],
        "hyper_len": config["hyper_len"],
        "scales": config["scales"],
    }
    message = "Final effective configuration:\n" + "\n".join(
        f"{key} = {value}" for key, value in values.items()
    )
    print(message)
    logger.info(message)

    expected = {
        "dataset": TAOBAO_DATASET,
        "benchmark_filename": BENCHMARK_PHASES,
        "MAX_ITEM_LIST_LENGTH": 200,
        "metrics": ["Hit", "NDCG", "MRR"],
        "topk": [10],
        "valid_metric": "NDCG@10",
        "customized_eval": 0,
        "mask_ratio": 0.2,
        "hyper_len": 6,
        "scales": [10, 4, 20],
    }
    for key, expected_value in expected.items():
        if config[key] != expected_value:
            raise RuntimeError(f"Unexpected {key}: expected {expected_value}, got {config[key]}.")
    if config["train_batch_size"] <= 0 or config["eval_batch_size"] <= 0:
        raise RuntimeError(
            f"Batch sizes must be positive: train_batch_size={config['train_batch_size']}, "
            f"eval_batch_size={config['eval_batch_size']}."
        )
    if config["eval_args"]["mode"] != "full" or config["eval_args"]["order"] != "TO":
        raise RuntimeError(f"Unexpected eval_args: {config['eval_args']}.")
    if config["eval_neg_sample_args"]["strategy"] != "full":
        raise RuntimeError(f"Full-sort evaluation is not active: {config['eval_neg_sample_args']}.")


if __name__ == '__main__':
    args = get_args()

    # configurations initialization
    config = Config(
        model="MBHT",
        dataset=TAOBAO_DATASET,
        config_file_list=["MBHT.yaml"],
        config_dict={
            "gpu_id": args.gpu_id,
            "seed": args.seed
        }
    )
    # config['device']="cpu"
    init_seed(config['seed'], config['reproducibility'])

    # logger initialization
    init_logger(config, log_root="log")
    logger = getLogger()

    logger.info(f"PID: {os.getpid()}")
    logger.info(args)
    logger.info(config)
    ensure_taobao_benchmark_files(logger)

    # dataset filtering
    dataset = create_dataset(config)
    logger.info(dataset)

    # Load the predefined train/valid/test benchmark files.
    built_datasets = dataset.build()
    if len(built_datasets) != 3:
        raise RuntimeError(f"Expected train/valid/test datasets, got {len(built_datasets)} split(s).")
    train_dataset, valid_dataset, test_dataset = built_datasets

    # The sampler helper bundled with the official MBHT repository only
    # handles train/test. Build a three-phase sampler explicitly so that
    # validation excludes training positives and test excludes both training
    # and validation positives during full-sort evaluation.
    eval_sampler = Sampler(
        ['train', 'valid', 'test'],
        [train_dataset, valid_dataset, test_dataset],
        distribution=config['eval_neg_sample_args']['distribution']
    )
    valid_sampler = eval_sampler.set_phase('valid')
    test_sampler = eval_sampler.set_phase('test')

    train_data = get_dataloader(config, 'train')(
        config, train_dataset, None, shuffle=True
    )
    valid_data = get_dataloader(config, 'evaluation')(
        config, valid_dataset, valid_sampler, shuffle=False
    )
    test_data = get_dataloader(config, 'evaluation')(
        config, test_dataset, test_sampler, shuffle=False
    )
    if not isinstance(valid_data, FullSortEvalDataLoader) or not isinstance(test_data, FullSortEvalDataLoader):
        raise RuntimeError(
            "Paper protocol requires FullSortEvalDataLoader for both validation and test evaluation."
    )
    logger.info(f"valid/test evaluation dataloader: {valid_data.__class__.__name__}/{test_data.__class__.__name__}")
    logger.info(
        f"full-sort candidate item count: valid={valid_data.dataset.item_num}, test={test_data.dataset.item_num}"
    )
    if test_data.dataset.item_num == 101:
        raise RuntimeError("Test candidate count is 101, which indicates the official sampled protocol is active.")
    logger.info("Padding item 0 is excluded by Trainer._full_sort_batch_eval via scores[:, 0] = -inf.")

    # model loading and initialization
    model = get_model(config['model'])(config, train_data.dataset).to(config['device'])
    logger.info(model)
    log_and_validate_final_config(config, logger)

    # trainer loading and initialization
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)

    # Use validation data for early stopping and model selection.
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=True, show_progress=config['show_progress']
    )

    # Evaluate the selected best checkpoint only once on the test set.
    test_result = trainer.evaluate(
        test_data, load_best_model=True, show_progress=config['show_progress']
    )
    if set(best_valid_result.keys()) != EXPECTED_RESULT_KEYS or set(test_result.keys()) != EXPECTED_RESULT_KEYS:
        raise RuntimeError(
            f"Unexpected evaluation metrics. Expected only {sorted(EXPECTED_RESULT_KEYS)}, "
            f"got valid={list(best_valid_result.keys())}, test={list(test_result.keys())}."
        )

    logger.info(set_color('best valid result', 'yellow') + f': {best_valid_result}')
    logger.info(set_color('test result', 'yellow') + f': {test_result}')
