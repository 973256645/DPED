"""Evaluate teacher--student consistency of adjacent-prefix ranking changes.

This is an evaluation-only script for the paper's MBHT -> P3-State2 setting.
It requires explicit RCE-KD and DPED checkpoints and never starts training.

For every adjacent pair among 25%, 50%, 75%, and 100% prefixes, teacher and
student scores are compared on exactly the same candidate items.  The common
support is the exported global union after removing padding and every item
already observed at either endpoint.  Endpoint scores are standardized on
that common support before score-change cosine similarity is computed.  A
second, scale-free diagnostic computes the cosine similarity between centered
teacher and student per-item rank-shift vectors.
"""

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import torch

from recbole.data import create_dataset, data_preparation
from recbole.utils import init_logger, init_seed

import run_mbht_tmall_rce_dped_prefix_evaluation as legacy
from run_mbht_tmall_true_next_prefix_evaluation import full_target_by_row
from teacher_unified_prefix_topk_loader_SharedTeacher import (
    TeacherUnifiedPrefixTopKStoreSharedTeacher,
)


TRANSITIONS = ("25-50", "50-75", "75-100")


def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected true/false or 1/0.")


def get_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate adjacent-prefix teacher/student ranking-change "
            "consistency without training."
        )
    )
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--teacher_seed", type=int, default=2022)
    parser.add_argument("--rce_checkpoint", type=str, required=True)
    parser.add_argument("--dped_checkpoint", type=str, required=True)

    parser.add_argument(
        "--analysis_teacher_unified_prefix_path",
        type=str,
        required=True,
        help=(
            "Unified four-prefix teacher cache for the evaluated split. "
            "For the default test analysis its metadata.phase must be test."
        ),
    )
    parser.add_argument(
        "--analysis_phase",
        choices=("valid", "test"),
        default="test",
    )

    # Training-split artifacts are needed only to reconstruct the checkpoint
    # model classes.  They are never used as analysis targets.
    parser.add_argument("--teacher_topk_path", type=str, default=None)
    parser.add_argument("--teacher_trajectory_path", type=str, default=None)
    parser.add_argument(
        "--teacher_unified_prefix_topk_path", type=str, default=None
    )
    parser.add_argument("--teacher_item_embedding_path", type=str, default=None)

    parser.add_argument("--rce_kd_weight", type=float, default=5.0)
    parser.add_argument("--trajectory_weight", type=float, default=1.0)
    parser.add_argument(
        "--prefix_distribution_temperature", type=float, default=1.0
    )
    parser.add_argument(
        "--prefix_distribution_weight", type=float, default=0.5
    )
    parser.add_argument("--evolution_temperature", type=float, default=1.0)
    parser.add_argument(
        "--direction_trajectory_weight", type=float, default=0.0
    )
    parser.add_argument(
        "--magnitude_trajectory_weight", type=float, default=0.0
    )
    parser.add_argument(
        "--magnitude_smooth_l1_beta", type=float, default=1.0
    )

    parser.add_argument("--min_common_candidates", type=int, default=2)
    parser.add_argument("--score_epsilon", type=float, default=1e-8)
    parser.add_argument("--show_progress", type=parse_bool, default=False)
    parser.add_argument(
        "--generated_checkpoint_dir",
        type=str,
        default="./saved_prefix_evaluation",
        help="Compatibility setting only; this script never writes checkpoints.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="./adjacent_prefix_consistency_results/seed_result.json",
    )
    parser.add_argument("--output_csv", type=str, default=None)
    return parser.parse_args()


def _new_moment():
    return {"count": 0, "sum": 0.0, "square_sum": 0.0}


def _update_moment(moment, values, valid_mask):
    selected = values[valid_mask].detach().to(torch.float64).cpu()
    if selected.numel() == 0:
        return
    moment["count"] += int(selected.numel())
    moment["sum"] += float(selected.sum().item())
    moment["square_sum"] += float(selected.square().sum().item())


def _finish_moment(moment):
    count = int(moment["count"])
    if count == 0:
        return {"count": 0, "mean": None, "sample_std": None}
    mean = moment["sum"] / count
    if count == 1:
        sample_std = 0.0
    else:
        variance = (
            moment["square_sum"] - count * mean * mean
        ) / (count - 1)
        sample_std = math.sqrt(max(variance, 0.0))
    return {"count": count, "mean": mean, "sample_std": sample_std}


def _empty_transition_accumulator():
    return {
        "transition_sample_count": 0,
        "insufficient_candidate_count": 0,
        "common_candidate_count": _new_moment(),
        "score_change_cosine": _new_moment(),
        "rank_shift_cosine": _new_moment(),
        "teacher_change_rms": _new_moment(),
        "student_change_rms": _new_moment(),
    }


def _masked_standardize(values, mask, eps):
    mask_float = mask.to(values.dtype)
    count = mask_float.sum(dim=-1).clamp_min(1.0)
    mean = (values * mask_float).sum(dim=-1) / count
    centered = (values - mean.unsqueeze(-1)).masked_fill(~mask, 0.0)
    variance = centered.square().sum(dim=-1) / count
    nonconstant = variance > eps * eps
    scale = torch.sqrt(variance.clamp_min(0.0) + eps * eps)
    normalized = (centered / scale.unsqueeze(-1)).masked_fill(~mask, 0.0)
    return normalized, nonconstant


def _masked_center(values, mask):
    mask_float = mask.to(values.dtype)
    count = mask_float.sum(dim=-1).clamp_min(1.0)
    mean = (values * mask_float).sum(dim=-1) / count
    return (values - mean.unsqueeze(-1)).masked_fill(~mask, 0.0)


def _cosine(left, right, eps):
    left_norm = torch.linalg.vector_norm(left, dim=-1)
    right_norm = torch.linalg.vector_norm(right, dim=-1)
    cosine = (left * right).sum(dim=-1) / (
        left_norm * right_norm
    ).clamp_min(eps)
    return cosine.clamp(-1.0, 1.0), left_norm, right_norm


def _masked_descending_ranks(scores, mask):
    """Return zero-based ranks; values outside mask are ignored downstream."""
    masked_scores = scores.masked_fill(~mask, -float("inf"))
    order = torch.argsort(masked_scores, dim=-1, descending=True, stable=True)
    ranks = torch.empty_like(order, dtype=torch.float32)
    rank_values = torch.arange(
        scores.size(-1), device=scores.device, dtype=torch.float32
    ).unsqueeze(0).expand_as(ranks)
    ranks.scatter_(dim=-1, index=order, src=rank_values)
    return ranks.masked_fill(~mask, 0.0)


def prefix_candidate_availability(
    item_sequence,
    prefix_lengths,
    candidate_items,
    candidate_mask,
    item_num,
):
    """Mask candidates observed before each endpoint, matching DPED logic."""
    searchable = candidate_items.masked_fill(~candidate_mask, item_num)
    insertion = torch.searchsorted(searchable, item_sequence.contiguous())
    safe_positions = insertion.clamp_max(candidate_items.size(1) - 1)
    located_items = candidate_items.gather(1, safe_positions)
    located_valid = candidate_mask.gather(1, safe_positions)
    history_in_union = (
        (item_sequence != 0)
        & located_valid
        & (located_items == item_sequence)
        & (insertion < candidate_items.size(1))
    )

    positions = torch.arange(
        item_sequence.size(1), device=item_sequence.device
    ).unsqueeze(0)
    availability = []
    for prefix_index in range(prefix_lengths.size(1)):
        included = history_in_union & (
            positions < prefix_lengths[:, prefix_index].unsqueeze(1)
        )
        seen_counts = torch.zeros_like(candidate_items, dtype=torch.int32)
        seen_counts.scatter_add_(
            dim=1,
            index=safe_positions,
            src=included.to(torch.int32),
        )
        availability.append(candidate_mask & (seen_counts == 0))
    return torch.stack(availability, dim=1)


def student_prefix_logits(
    model,
    interaction,
    prefix_lengths,
    candidate_items,
    config,
):
    device = config["device"]
    item_field = config["ITEM_ID_FIELD"]
    item_sequence_field = item_field + config["LIST_SUFFIX"]
    behavior_sequence_field = config["BEHAVIOR_SEQ_FIELD"]
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    item_num = int(model.n_items)
    all_prefix_logits = []
    for prefix_index in range(prefix_lengths.size(1)):
        current_lengths = prefix_lengths[:, prefix_index]
        prefix_interaction = legacy.build_prefix_interaction(
            interaction=interaction,
            item_sequence_field=item_sequence_field,
            behavior_sequence_field=behavior_sequence_field,
            length_field=length_field,
            prefix_lengths=current_lengths,
        )
        scores = model.full_sort_predict(prefix_interaction.to(device))
        scores = scores.view(-1, item_num)
        gathered = scores.gather(1, candidate_items)
        all_prefix_logits.append(gathered.to(torch.float32))
    return torch.stack(all_prefix_logits, dim=1)


def update_transition(
    accumulator,
    teacher_current,
    teacher_next,
    student_current,
    student_next,
    common_mask,
    transition_active,
    min_common_candidates,
    eps,
):
    common_count = common_mask.sum(dim=-1)
    candidate_valid = common_count >= min_common_candidates
    active = transition_active & candidate_valid
    accumulator["transition_sample_count"] += int(
        transition_active.sum().item()
    )
    accumulator["insufficient_candidate_count"] += int(
        (transition_active & ~candidate_valid).sum().item()
    )
    _update_moment(
        accumulator["common_candidate_count"],
        common_count.to(torch.float32),
        active,
    )

    teacher_current_z, teacher_current_valid = _masked_standardize(
        teacher_current, common_mask, eps
    )
    teacher_next_z, teacher_next_valid = _masked_standardize(
        teacher_next, common_mask, eps
    )
    student_current_z, student_current_valid = _masked_standardize(
        student_current, common_mask, eps
    )
    student_next_z, student_next_valid = _masked_standardize(
        student_next, common_mask, eps
    )
    teacher_change = (teacher_next_z - teacher_current_z).masked_fill(
        ~common_mask, 0.0
    )
    student_change = (student_next_z - student_current_z).masked_fill(
        ~common_mask, 0.0
    )
    score_cosine, teacher_l2, student_l2 = _cosine(
        teacher_change, student_change, eps
    )
    teacher_score_valid = (
        active
        & teacher_current_valid
        & teacher_next_valid
        & (teacher_l2 > eps)
    )
    student_score_valid = (
        active
        & student_current_valid
        & student_next_valid
        & (student_l2 > eps)
    )
    score_valid = teacher_score_valid & student_score_valid
    _update_moment(
        accumulator["score_change_cosine"], score_cosine, score_valid
    )
    teacher_rms = teacher_l2 / common_count.to(torch.float32).sqrt().clamp_min(1.0)
    student_rms = student_l2 / common_count.to(torch.float32).sqrt().clamp_min(1.0)
    _update_moment(
        accumulator["teacher_change_rms"], teacher_rms, teacher_score_valid
    )
    _update_moment(
        accumulator["student_change_rms"], student_rms, student_score_valid
    )

    teacher_rank_change = _masked_descending_ranks(
        teacher_next, common_mask
    ) - _masked_descending_ranks(teacher_current, common_mask)
    student_rank_change = _masked_descending_ranks(
        student_next, common_mask
    ) - _masked_descending_ranks(student_current, common_mask)
    teacher_rank_change = _masked_center(teacher_rank_change, common_mask)
    student_rank_change = _masked_center(student_rank_change, common_mask)
    rank_cosine, teacher_rank_l2, student_rank_l2 = _cosine(
        teacher_rank_change, student_rank_change, eps
    )
    rank_valid = (
        active & (teacher_rank_l2 > eps) & (student_rank_l2 > eps)
    )
    _update_moment(
        accumulator["rank_shift_cosine"], rank_cosine, rank_valid
    )


def finalize_accumulators(accumulators):
    result = {}
    for transition, accumulator in accumulators.items():
        result[transition] = {
            "transition_sample_count": int(
                accumulator["transition_sample_count"]
            ),
            "insufficient_candidate_count": int(
                accumulator["insufficient_candidate_count"]
            ),
            "common_candidate_count": _finish_moment(
                accumulator["common_candidate_count"]
            ),
            "score_change_cosine": _finish_moment(
                accumulator["score_change_cosine"]
            ),
            "rank_shift_cosine": _finish_moment(
                accumulator["rank_shift_cosine"]
            ),
            "teacher_change_rms": _finish_moment(
                accumulator["teacher_change_rms"]
            ),
            "student_change_rms": _finish_moment(
                accumulator["student_change_rms"]
            ),
        }
    return result


@torch.no_grad()
def evaluate_method(
    model,
    method_name,
    eval_data,
    analysis_store,
    config,
    args,
):
    model.eval()
    device = config["device"]
    item_field = config["ITEM_ID_FIELD"]
    item_sequence_field = item_field + config["LIST_SUFFIX"]
    length_field = config["ITEM_LIST_LENGTH_FIELD"]
    sample_id_field = config["USER_ID_FIELD"]
    item_num = int(eval_data.dataset.item_num)
    accumulators = {
        transition: _empty_transition_accumulator()
        for transition in TRANSITIONS
    }
    audit = {
        "processed_samples": 0,
        "sample_id_sum": 0,
        "sample_id_square_sum": 0,
        "target_id_sum": 0,
        "target_id_square_sum": 0,
        "candidate_id_sum": 0,
        "candidate_id_square_sum": 0,
        "future_item_visible_count": 0,
        "common_support_mismatch_count": 0,
    }

    for batched_data in eval_data:
        if not isinstance(batched_data, (tuple, list)) or len(batched_data) != 4:
            raise TypeError("Expected FullSortEvalDataLoader four-part batches.")
        interaction, _, positive_u, positive_i = batched_data
        item_sequence = interaction[item_sequence_field]
        sequence_lengths = interaction[length_field].to(torch.long)
        sample_ids = interaction[sample_id_field].to(torch.long)
        targets = full_target_by_row(
            batch_size=item_sequence.size(0),
            positive_u=positive_u,
            positive_i=positive_i,
        )
        if item_field in interaction and not torch.equal(
            interaction[item_field].cpu().to(torch.long), targets
        ):
            raise ValueError("Interaction targets disagree with evaluator targets.")

        (
            prefix_lengths,
            prefix_mask,
            transition_mask,
            candidate_items,
            candidate_mask,
            teacher_logits,
        ) = analysis_store.get_batch(
            sample_ids=sample_ids,
            sequence_lengths=sequence_lengths,
            target_items=targets,
            device=device,
        )
        expected_prefix_lengths = legacy.four_prefix_lengths(
            sequence_lengths
        ).to(device)
        if not torch.equal(prefix_lengths, expected_prefix_lengths):
            raise ValueError("Teacher cache and evaluator use different prefixes.")
        expected_prefix_mask = torch.ones_like(prefix_lengths, dtype=torch.bool)
        expected_prefix_mask[:, 1:] = (
            prefix_lengths[:, 1:] != prefix_lengths[:, :-1]
        )
        if not torch.equal(prefix_mask, expected_prefix_mask):
            raise ValueError("Teacher prefix de-duplication mask is inconsistent.")
        if not torch.equal(
            transition_mask,
            prefix_lengths[:, 1:] > prefix_lengths[:, :-1],
        ):
            raise ValueError("Teacher transition mask is inconsistent.")

        sequence_device = item_sequence.to(device)
        availability = prefix_candidate_availability(
            item_sequence=sequence_device,
            prefix_lengths=prefix_lengths,
            candidate_items=candidate_items,
            candidate_mask=candidate_mask,
            item_num=item_num,
        )
        student_logits = student_prefix_logits(
            model=model,
            interaction=interaction,
            prefix_lengths=prefix_lengths.cpu(),
            candidate_items=candidate_items,
            config=config,
        )
        if student_logits.shape != teacher_logits.shape:
            raise ValueError("Teacher and student prefix-logit shapes differ.")
        active_student_logits = student_logits[
            candidate_mask.unsqueeze(1).expand_as(student_logits)
        ]
        if not torch.isfinite(active_student_logits).all():
            raise ValueError("Active student logits contain NaN or Inf.")

        for transition_index, transition in enumerate(TRANSITIONS):
            # One coordinate system for both endpoints and both models.
            common_mask = (
                candidate_mask
                & availability[:, transition_index]
                & availability[:, transition_index + 1]
            )
            if torch.any(common_mask & ~candidate_mask):
                audit["common_support_mismatch_count"] += int(
                    (common_mask & ~candidate_mask).sum().item()
                )
            later_prefix_length = prefix_lengths[:, transition_index + 1]
            positions = torch.arange(
                item_sequence.size(1), device=device
            ).unsqueeze(0)
            later_history = sequence_device.masked_fill(
                positions >= later_prefix_length.unsqueeze(1), 0
            )
            visible_future = (
                candidate_items.unsqueeze(2) == later_history.unsqueeze(1)
            ).any(dim=2) & common_mask
            audit["future_item_visible_count"] += int(
                visible_future.sum().item()
            )
            update_transition(
                accumulator=accumulators[transition],
                teacher_current=teacher_logits[:, transition_index],
                teacher_next=teacher_logits[:, transition_index + 1],
                student_current=student_logits[:, transition_index],
                student_next=student_logits[:, transition_index + 1],
                common_mask=common_mask,
                transition_active=transition_mask[:, transition_index],
                min_common_candidates=args.min_common_candidates,
                eps=args.score_epsilon,
            )

        sample_ids_64 = sample_ids.cpu().to(torch.int64)
        targets_64 = targets.cpu().to(torch.int64)
        active_candidates_64 = candidate_items[candidate_mask].to(torch.int64)
        audit["processed_samples"] += int(sample_ids.numel())
        audit["sample_id_sum"] += int(sample_ids_64.sum().item())
        audit["sample_id_square_sum"] += int(sample_ids_64.square().sum().item())
        audit["target_id_sum"] += int(targets_64.sum().item())
        audit["target_id_square_sum"] += int(targets_64.square().sum().item())
        audit["candidate_id_sum"] += int(active_candidates_64.sum().item())
        audit["candidate_id_square_sum"] += int(
            active_candidates_64.square().sum().item()
        )

    if audit["processed_samples"] != len(analysis_store):
        raise RuntimeError(
            "Evaluated sample count does not match the analysis teacher cache: "
            f"{audit['processed_samples']} vs {len(analysis_store)}."
        )
    if audit["future_item_visible_count"] != 0:
        raise RuntimeError("A history item remained in a common candidate set.")
    if audit["common_support_mismatch_count"] != 0:
        raise RuntimeError("Teacher/student common candidate support diverged.")
    return {
        "method": method_name,
        "student_seed": int(args.seed),
        "transitions": finalize_accumulators(accumulators),
        "audit": audit,
    }


def teacher_checkpoint_name(metadata):
    checkpoint = str(metadata.get("checkpoint", ""))
    return Path(checkpoint).name if checkpoint else ""


def validate_analysis_teacher_identity(analysis_store, model, args):
    metadata = analysis_store.metadata
    if int(metadata.get("seed", -1)) != int(args.teacher_seed):
        raise ValueError("Analysis cache uses a different teacher seed.")
    analysis_checkpoint = teacher_checkpoint_name(metadata)
    if not analysis_checkpoint:
        raise ValueError("Analysis cache lacks teacher checkpoint metadata.")
    source_stores = [
        getattr(model, "teacher_topk_store", None),
        getattr(model, "teacher_trajectory_store", None),
    ]
    model_checkpoints = {
        teacher_checkpoint_name(store.metadata)
        for store in source_stores
        if store is not None and isinstance(getattr(store, "metadata", None), dict)
    }
    if not model_checkpoints or analysis_checkpoint not in model_checkpoints:
        raise ValueError(
            "Analysis logits and checkpoint model artifacts do not come from "
            f"the same teacher checkpoint: analysis={analysis_checkpoint}, "
            f"model_sources={sorted(model_checkpoints)}."
        )
    return analysis_checkpoint


def build_models_and_data(args):
    specifications = legacy.method_specifications()
    teacher_paths = legacy.resolve_teacher_paths(args)
    for method_name in specifications:
        legacy.validate_required_files(method_name, teacher_paths)

    configs = {
        method_name: legacy.build_config(
            args=args,
            method_name=method_name,
            specification=specification,
            teacher_paths=teacher_paths,
        )
        for method_name, specification in specifications.items()
    }
    reference_config = configs["dped"]
    init_seed(reference_config["seed"], reference_config["reproducibility"])
    init_logger(reference_config)
    dataset = create_dataset(reference_config)
    train_data, valid_data, test_data = data_preparation(reference_config, dataset)
    eval_data = valid_data if args.analysis_phase == "valid" else test_data
    analysis_store = TeacherUnifiedPrefixTopKStoreSharedTeacher(
        file_path=args.analysis_teacher_unified_prefix_path,
        dataset=eval_data.dataset,
        config=reference_config,
        expected_phase=args.analysis_phase,
        expected_topk=100,
    )
    return specifications, configs, train_data, eval_data, analysis_store


def run(args):
    if args.min_common_candidates < 2:
        raise ValueError("min_common_candidates must be at least two.")
    if args.score_epsilon <= 0:
        raise ValueError("score_epsilon must be positive.")
    for checkpoint_path in (args.rce_checkpoint, args.dped_checkpoint):
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(
                f"Required student checkpoint does not exist: {checkpoint_path}"
            )
    if not Path(args.analysis_teacher_unified_prefix_path).is_file():
        raise FileNotFoundError(
            "Analysis teacher cache does not exist: "
            f"{args.analysis_teacher_unified_prefix_path}"
        )

    (
        specifications,
        configs,
        train_data,
        eval_data,
        analysis_store,
    ) = build_models_and_data(args)
    method_results = {}
    teacher_checkpoint = None

    for method_name in ("rce_kd", "dped"):
        config = configs[method_name]
        init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
        model = specifications[method_name]["model_class"](
            config, train_data.dataset
        ).to(config["device"])
        checkpoint = legacy.load_checkpoint(
            model=model,
            checkpoint_path=(
                args.rce_checkpoint
                if method_name == "rce_kd"
                else args.dped_checkpoint
            ),
            args=args,
            method_name=method_name,
        )
        current_teacher_checkpoint = validate_analysis_teacher_identity(
            analysis_store, model, args
        )
        if teacher_checkpoint is None:
            teacher_checkpoint = current_teacher_checkpoint
        elif teacher_checkpoint != current_teacher_checkpoint:
            raise ValueError("Methods use different teacher checkpoints.")
        result = evaluate_method(
            model=model,
            method_name=method_name,
            eval_data=eval_data,
            analysis_store=analysis_store,
            config=config,
            args=args,
        )
        result["checkpoint"] = checkpoint
        method_results[method_name] = result
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rce_audit = method_results["rce_kd"]["audit"]
    dped_audit = method_results["dped"]["audit"]
    if rce_audit != dped_audit:
        raise RuntimeError(
            "RCE-KD and DPED were not evaluated on identical samples and "
            "candidate coordinates."
        )
    for transition in TRANSITIONS:
        rce_transition = method_results["rce_kd"]["transitions"][transition]
        dped_transition = method_results["dped"]["transitions"][transition]
        for key in (
            "transition_sample_count",
            "insufficient_candidate_count",
            "common_candidate_count",
            "teacher_change_rms",
        ):
            if rce_transition[key] != dped_transition[key]:
                raise RuntimeError(
                    f"Protocol mismatch at {transition} for {key}."
                )

    output = {
        "protocol": {
            "analysis_phase": args.analysis_phase,
            "prefix_ratios": [0.25, 0.50, 0.75, 1.00],
            "transitions": list(TRANSITIONS),
            "candidate_support": (
                "same global-union items available at both endpoints"
            ),
            "history_mask": (
                "exclude every item observed by either endpoint; the later "
                "prefix therefore determines the effective common mask"
            ),
            "score_scaling": (
                "per-sample, per-endpoint z-score over the common support"
            ),
            "primary_consistency": "cosine of standardized score changes",
            "rank_consistency": (
                "cosine similarity of centered per-item rank-shift vectors"
            ),
            "teacher_seed": int(args.teacher_seed),
            "teacher_checkpoint": teacher_checkpoint,
            "analysis_teacher_cache": str(
                Path(args.analysis_teacher_unified_prefix_path).resolve()
            ),
            "training_started": False,
        },
        "methods": method_results,
    }
    return output


def write_outputs(output, args):
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(output, indent=2, sort_keys=True), encoding="utf-8"
    )
    output_csv = (
        Path(args.output_csv)
        if args.output_csv
        else output_json.with_suffix(".csv")
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "student_seed",
        "transition",
        "sample_count",
        "insufficient_candidate_count",
        "common_candidates_mean",
        "score_change_cosine_mean",
        "score_change_cosine_sample_std",
        "rank_shift_cosine_mean",
        "rank_shift_cosine_sample_std",
        "teacher_change_rms_mean",
        "student_change_rms_mean",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for method_name, method_result in output["methods"].items():
            for transition, metrics in method_result["transitions"].items():
                writer.writerow(
                    {
                        "method": method_name,
                        "student_seed": method_result["student_seed"],
                        "transition": transition,
                        "sample_count": metrics["transition_sample_count"],
                        "insufficient_candidate_count": metrics[
                            "insufficient_candidate_count"
                        ],
                        "common_candidates_mean": metrics[
                            "common_candidate_count"
                        ]["mean"],
                        "score_change_cosine_mean": metrics[
                            "score_change_cosine"
                        ]["mean"],
                        "score_change_cosine_sample_std": metrics[
                            "score_change_cosine"
                        ]["sample_std"],
                        "rank_shift_cosine_mean": metrics[
                            "rank_shift_cosine"
                        ]["mean"],
                        "rank_shift_cosine_sample_std": metrics[
                            "rank_shift_cosine"
                        ]["sample_std"],
                        "teacher_change_rms_mean": metrics[
                            "teacher_change_rms"
                        ]["mean"],
                        "student_change_rms_mean": metrics[
                            "student_change_rms"
                        ]["mean"],
                    }
                )
    return output_json, output_csv


def main():
    args = get_args()
    output = run(args)
    output_json, output_csv = write_outputs(output, args)
    print("Adjacent-prefix change consistency evaluation completed.")
    print(f"JSON: {output_json.resolve()}")
    print(f"CSV:  {output_csv.resolve()}")
    for method_name, method_result in output["methods"].items():
        for transition, metrics in method_result["transitions"].items():
            print(
                method_name,
                transition,
                "n=",
                metrics["transition_sample_count"],
                "score_cos=",
                metrics["score_change_cosine"]["mean"],
                "rank_shift_cos=",
                metrics["rank_shift_cosine"]["mean"],
            )


if __name__ == "__main__":
    main()
