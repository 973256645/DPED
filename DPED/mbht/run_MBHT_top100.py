import argparse
from filecmp import cmp as files_equal
import hashlib
from logging import getLogger
import os
from pathlib import Path
from shutil import copyfile

import torch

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
    parser.add_argument('--topk', type=int, default=100)
    parser.add_argument(
        '--export_phases',
        nargs='+',
        choices=BENCHMARK_PHASES,
        default=BENCHMARK_PHASES
    )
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
                f"{target} differs from {p3_p8_source}. Use the exact fixed P3/P8 file."
            )

        if not target.exists():
            missing_files.append(str(target))

    if missing_files:
        raise FileNotFoundError(
            "Missing Taobao benchmark files: " + ", ".join(missing_files)
        )

    for phase in BENCHMARK_PHASES:
        filename = data_dir / f"{TAOBAO_DATASET}.{phase}.inter"
        with filename.open("r", encoding="utf-8") as file:
            header = file.readline().rstrip("\r\n")

        if header != EXPECTED_HEADER:
            raise ValueError(
                f"Unexpected header in {filename}: {header}"
            )

    logger.info("Taobao benchmark files are valid.")


def get_item_mapping_sha256(dataset, item_field):
    tokens = dataset.field2id_token[item_field]
    serialized = "\n".join(map(str, tokens)).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def export_teacher_topk_logits(
    model,
    data_loader,
    dataset,
    config,
    phase,
    topk,
    checkpoint_path,
    save_path
):
    """
    Export MBHT teacher Top-K logits for knowledge distillation.

    Saved format:
    {
        "sample_ids": Tensor[num_samples],
        "target_items": Tensor[num_samples],
        "sequence_lengths": Tensor[num_samples],
        "top_items": Tensor[num_samples, K],
        "top_scores": Tensor[num_samples, K],
        "metadata": {...}
    }
    """

    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}")

    model.eval()
    device = next(model.parameters()).device

    user_field = config['USER_ID_FIELD']
    item_field = config['ITEM_ID_FIELD']
    item_list_field = item_field + config['LIST_SUFFIX']
    length_field = config['ITEM_LIST_LENGTH_FIELD']
    item_num = dataset.item_num
    effective_k = min(topk, item_num - 1)

    all_sample_ids = []
    all_target_items = []
    all_sequence_lengths = []
    all_items = []
    all_scores = []

    with torch.no_grad():
        for batched_data in data_loader:
            history_index = None

            if isinstance(batched_data, (tuple, list)):
                if len(batched_data) != 4:
                    raise RuntimeError(
                        f"Unexpected evaluation batch size: {len(batched_data)}"
                    )
                interaction, history_index, positive_u, positive_i = batched_data

                batch_size = interaction.length
                target_items = torch.full(
                    (batch_size,),
                    -1,
                    dtype=positive_i.dtype,
                    device=positive_i.device
                )
                positive_counts = torch.bincount(
                    positive_u,
                    minlength=batch_size
                )
                if not torch.all(positive_counts == 1):
                    raise RuntimeError(
                        "Top-K export requires exactly one target item per sample."
                    )
                target_items[positive_u] = positive_i
            else:
                interaction = batched_data
                if item_field not in interaction.interaction:
                    raise RuntimeError(
                        f"Training interaction is missing target field: {item_field}"
                    )
                target_items = interaction[item_field]

            if user_field not in interaction.interaction:
                raise RuntimeError(f"Missing sample ID field: {user_field}")
            if item_list_field not in interaction.interaction:
                raise RuntimeError(f"Missing sequence field: {item_list_field}")

            sample_ids = interaction[user_field]
            if length_field in interaction.interaction:
                sequence_lengths = interaction[length_field]
            else:
                sequence_lengths = (interaction[item_list_field] != 0).sum(dim=-1)

            interaction = interaction.to(device)
            scores = model.full_sort_predict(interaction)
            scores = scores.view(-1, item_num)

            # Keep consistency with RecBole full-sort evaluation.
            scores[:, 0] = -float("inf")

            if history_index is not None:
                history_index = tuple(
                    index.to(device) for index in history_index
                )
                scores[history_index] = -float("inf")
            elif phase == 'train':
                history_items = interaction[item_list_field]
                row_index = torch.arange(
                    history_items.size(0),
                    device=device
                ).unsqueeze(1).expand_as(history_items)
                valid_history = history_items != 0
                scores[
                    row_index[valid_history],
                    history_items[valid_history]
                ] = -float("inf")

            top_scores, top_items = torch.topk(
                scores,
                k=effective_k,
                dim=-1
            )

            if not torch.isfinite(top_scores).all():
                raise RuntimeError(
                    f"Some samples have fewer than {effective_k} valid candidates."
                )

            all_sample_ids.append(sample_ids.cpu())
            all_target_items.append(target_items.cpu())
            all_sequence_lengths.append(sequence_lengths.cpu())
            all_items.append(top_items.cpu())
            all_scores.append(top_scores.float().cpu())

    if not all_items:
        raise RuntimeError(f"No samples were exported for phase={phase}")

    result = {
        "sample_ids": torch.cat(all_sample_ids, dim=0),
        "target_items": torch.cat(all_target_items, dim=0),
        "sequence_lengths": torch.cat(all_sequence_lengths, dim=0),
        "top_items": torch.cat(all_items, dim=0),
        "top_scores": torch.cat(all_scores, dim=0),
        "metadata": {
            "teacher": config['model'],
            "dataset": config['dataset'],
            "phase": phase,
            "seed": config['seed'],
            "topk": effective_k,
            "requested_topk": topk,
            "item_num": item_num,
            "checkpoint": str(checkpoint_path),
            "item_mapping_sha256": get_item_mapping_sha256(
                dataset,
                item_field
            ),
            "padding_item_masked": True,
            "history_items_masked": True,
            "score_type": "raw_logits_float32"
        }
    }

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, save_path)

    print(
        f"Saved teacher top{effective_k} logits: {save_path}\n"
        f"sample_ids shape: {result['sample_ids'].shape}\n"
        f"top_items shape: {result['top_items'].shape}\n"
        f"top_scores shape: {result['top_scores'].shape}"
    )


def log_and_validate_final_config(config, logger):
    logger.info(f"Final configuration:\n{config}")


if __name__ == '__main__':

    args = get_args()

    config = Config(
        model="MBHT",
        dataset=TAOBAO_DATASET,
        config_file_list=["MBHT.yaml"],
        config_dict={
            "gpu_id": args.gpu_id,
            "seed": args.seed
        }
    )

    init_seed(config['seed'], config['reproducibility'])

    init_logger(config, log_root="log")
    logger = getLogger()

    logger.info(f"PID: {os.getpid()}")
    logger.info(args)

    ensure_taobao_benchmark_files(logger)

    dataset = create_dataset(config)

    built_datasets = dataset.build()

    if len(built_datasets) != 3:
        raise RuntimeError(
            f"Expected train/valid/test datasets, got {len(built_datasets)}"
        )

    train_dataset, valid_dataset, test_dataset = built_datasets

    eval_sampler = Sampler(
        ['train', 'valid', 'test'],
        [train_dataset, valid_dataset, test_dataset],
        distribution=config['eval_neg_sample_args']['distribution']
    )

    valid_sampler = eval_sampler.set_phase('valid')
    test_sampler = eval_sampler.set_phase('test')

    train_data = get_dataloader(config, 'train')(
        config,
        train_dataset,
        None,
        shuffle=True
    )

    valid_data = get_dataloader(config, 'evaluation')(
        config,
        valid_dataset,
        valid_sampler,
        shuffle=False
    )

    test_data = get_dataloader(config, 'evaluation')(
        config,
        test_dataset,
        test_sampler,
        shuffle=False
    )

    if not isinstance(valid_data, FullSortEvalDataLoader):
        raise RuntimeError("Validation loader is not FullSortEvalDataLoader.")

    if not isinstance(test_data, FullSortEvalDataLoader):
        raise RuntimeError("Test loader is not FullSortEvalDataLoader.")

    model = get_model(config['model'])(
        config,
        train_data.dataset
    ).to(config['device'])

    log_and_validate_final_config(config, logger)

    trainer = get_trainer(
        config['MODEL_TYPE'],
        config['model']
    )(
        config,
        model
    )

    trainer.fit(
        train_data,
        valid_data,
        saved=True,
        show_progress=config['show_progress']
    )

    # Evaluate once with load_best_model=True to load the best checkpoint.
    test_result = trainer.evaluate(
        test_data,
        load_best_model=True,
        show_progress=config['show_progress']
    )

    if set(test_result.keys()) != EXPECTED_RESULT_KEYS:
        raise RuntimeError(
            f"Unexpected metrics: {test_result.keys()}"
        )

    logger.info(
        set_color('test result', 'yellow')
        + f': {test_result}'
    )

    export_loaders = {
        "train": get_dataloader(config, 'train')(
            config,
            train_dataset,
            None,
            shuffle=False
        ),
        "valid": valid_data,
        "test": test_data
    }

    for phase in args.export_phases:
        export_teacher_topk_logits(
            trainer.model,
            export_loaders[phase],
            built_datasets[BENCHMARK_PHASES.index(phase)],
            config,
            phase,
            args.topk,
            trainer.saved_model_file,
            Path("teacher_logits") /
            f"MBHT_top{args.topk}_{TAOBAO_DATASET}_{phase}_seed{args.seed}.pt"
        )
