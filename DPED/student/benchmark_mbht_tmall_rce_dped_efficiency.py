"""Benchmark P3-State2, RCE-KD, and DPED efficiency on Tmall.

This script deliberately measures efficiency without running model selection:

1. The student and both distillation methods use the same dataset, student
   seed, optimizer, batch size, warm-up length, and number of measured
   batches. Both distilled variants use the same fixed MBHT teacher.
2. Training measurements include data-loader iteration, host-to-device copy,
   teacher-artifact lookup, forward, backward, and optimizer update.
3. Deployment inference is measured with the plain P3-State2 student because
   all teacher stores and distillation objectives are training-only. RCE-KD
   and DPED therefore share the same deployment parameter count and latency.

The default is a quick benchmark. For the final paper use
``--train_measure_batches 0`` to measure a complete loader pass per repeat.
"""

import argparse
import gc
import json
import platform
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from recbole.data import create_dataset, data_preparation
from recbole.utils import init_seed

from mamba4rec_behavior_p3_state2 import Mamba4RecBehaviorP3State2
from mamba4rec_behavior_p3_state2_rce_dped_SharedTeacher_Efficient import (
    Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
)
from mamba4rec_behavior_p3_state2_rce_kd_SharedTeacher import (
    Mamba4RecBehaviorP3State2RCEKDSharedTeacher,
)
from run_behavior_p3_state2_rce_dped_SharedTeacher_Efficient import (
    build_config as build_dped_config,
)
from run_behavior_p3_state2_rce_kd_SharedTeacher import (
    build_config as build_rce_config,
)


MIB = 1024.0 * 1024.0


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Efficiency benchmark for MBHT->P3-State2 RCE-KD and DPED."
        )
    )
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--teacher_seed", type=int, default=2022)

    parser.add_argument("--teacher_topk_path", type=str, default=None)
    parser.add_argument("--teacher_trajectory_path", type=str, default=None)
    parser.add_argument(
        "--teacher_unified_prefix_topk_path", type=str, default=None
    )
    parser.add_argument(
        "--teacher_item_embedding_path", type=str, default=None
    )

    parser.add_argument("--rce_kd_weight", type=float, default=5.0)
    parser.add_argument("--trajectory_weight", type=float, default=1.0)
    parser.add_argument(
        "--prefix_distribution_weight", type=float, default=0.5
    )
    parser.add_argument(
        "--prefix_distribution_temperature", type=float, default=1.0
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

    parser.add_argument("--warmup_batches", type=int, default=5)
    parser.add_argument(
        "--train_measure_batches",
        type=int,
        default=30,
        help="Batches per repeat; 0 means one complete train-loader pass.",
    )
    parser.add_argument("--train_repeats", type=int, default=3)
    parser.add_argument("--inference_warmup_batches", type=int, default=5)
    parser.add_argument(
        "--inference_measure_batches",
        type=int,
        default=30,
        help="Batches per repeat; 0 means one complete test-loader pass.",
    )
    parser.add_argument("--inference_repeats", type=int, default=3)
    parser.add_argument(
        "--output_json",
        type=str,
        default="./efficiency_results/mbht_tmall_rce_dped_efficiency.json",
    )
    return parser.parse_args()


def validate_args(args):
    integer_names = (
        "warmup_batches",
        "train_measure_batches",
        "train_repeats",
        "inference_warmup_batches",
        "inference_measure_batches",
        "inference_repeats",
    )
    for name in integer_names:
        value = getattr(args, name)
        if value < 0:
            raise ValueError("{} cannot be negative.".format(name))
    if args.train_repeats < 1 or args.inference_repeats < 1:
        raise ValueError("Repeat counts must be positive.")
    if args.rce_kd_weight < 0:
        raise ValueError("rce_kd_weight cannot be negative.")
    if args.trajectory_weight < 0 or args.prefix_distribution_weight < 0:
        raise ValueError("DPED loss weights cannot be negative.")


def make_run_args(args, method):
    common = dict(
        gpu_id=args.gpu_id,
        seed=args.seed,
        teacher_seed=args.teacher_seed,
        teacher_topk_path=args.teacher_topk_path,
        teacher_trajectory_path=args.teacher_trajectory_path,
        teacher_item_embedding_path=args.teacher_item_embedding_path,
        rce_kd_enabled=True,
        rce_kd_weight=args.rce_kd_weight,
        rce_kd_teacher_topk=100,
        rce_kd_student_topk=100,
        rce_kd_interesting_count=100,
        rce_kd_student_pool_size=200,
        rce_kd_temperature=1.0,
        rce_kd_sampling_temperature=10.0,
        rce_kd_beta=5.0,
        rce_kd_sample_rank=False,
        rce_kd_max_teacher_count=50.0,
        rce_kd_exclude_history=True,
        rce_kd_exclude_target=True,
        rce_kd_validate_targets=True,
    )
    if method == "dped":
        common.update(
            teacher_unified_prefix_topk_path=(
                args.teacher_unified_prefix_topk_path
            ),
            trajectory_weight=args.trajectory_weight,
            prefix_distribution_temperature=(
                args.prefix_distribution_temperature
            ),
            prefix_distribution_weight=args.prefix_distribution_weight,
            evolution_temperature=args.evolution_temperature,
            direction_trajectory_weight=args.direction_trajectory_weight,
            magnitude_trajectory_weight=args.magnitude_trajectory_weight,
            magnitude_smooth_l1_beta=args.magnitude_smooth_l1_beta,
        )
    return SimpleNamespace(**common)


def build_configs(args):
    rce_config = build_rce_config(make_run_args(args, "rce"))
    dped_config = build_dped_config(make_run_args(args, "dped"))
    invariant_names = (
        "dataset",
        "data_path",
        "seed",
        "train_batch_size",
        "eval_batch_size",
        "learning_rate",
        "learner",
        "weight_decay",
        "MAX_ITEM_LIST_LENGTH",
        "valid_metric",
    )
    mismatches = []
    for name in invariant_names:
        if rce_config[name] != dped_config[name]:
            mismatches.append(
                "{}: {!r} != {!r}".format(
                    name, rce_config[name], dped_config[name]
                )
            )
    if mismatches:
        raise ValueError(
            "RCE-KD and DPED benchmark configurations differ:\n"
            + "\n".join(mismatches)
        )
    return rce_config, dped_config


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def clear_cuda(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        synchronize(device)


def reset_peak_memory(device):
    if device.type == "cuda":
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def memory_snapshot(device):
    if device.type != "cuda":
        return {
            "allocated_mib": None,
            "reserved_mib": None,
            "peak_allocated_mib": None,
            "peak_reserved_mib": None,
        }
    synchronize(device)
    return {
        "allocated_mib": torch.cuda.memory_allocated(device) / MIB,
        "reserved_mib": torch.cuda.memory_reserved(device) / MIB,
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated(device) / MIB
        ),
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
    }


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )
    buffer_bytes = sum(
        buffer.numel() * buffer.element_size()
        for buffer in model.buffers()
    )
    return {
        "total_parameters": int(total),
        "trainable_parameters": int(trainable),
        "parameter_size_mib": parameter_bytes / MIB,
        "registered_buffer_size_mib": buffer_bytes / MIB,
    }


def artifact_size(path_value):
    if path_value is None:
        return None
    path = Path(str(path_value))
    if not path.is_file():
        return None
    return path.stat().st_size / MIB


class RepeatingLoader(object):
    def __init__(self, loader):
        self.loader = loader
        self.iterator = iter(loader)

    def next(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)


def extract_interaction(batch):
    if hasattr(batch, "interaction"):
        return batch
    if isinstance(batch, (tuple, list)) and batch:
        interaction = batch[0]
        if hasattr(interaction, "interaction"):
            return interaction
    raise TypeError(
        "Could not extract a RecBole Interaction from the loader batch."
    )


def interaction_size(interaction):
    length = getattr(interaction, "length", None)
    if length is not None:
        return int(length)
    values = getattr(interaction, "interaction", {})
    for value in values.values():
        if torch.is_tensor(value) and value.dim() > 0:
            return int(value.size(0))
    raise ValueError("Could not infer interaction batch size.")


def sum_losses(losses):
    if isinstance(losses, (tuple, list)):
        if not losses:
            raise ValueError("The model returned an empty loss collection.")
        return sum(losses)
    return losses


def make_optimizer(config, model):
    learner = str(config["learner"]).lower()
    if learner != "adam":
        raise ValueError(
            "This benchmark currently expects learner='adam', got {!r}."
            .format(config["learner"])
        )
    return torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )


def training_step(model, optimizer, interaction, device):
    interaction = interaction.to(device)
    optimizer.zero_grad()
    loss = sum_losses(model.calculate_loss(interaction))
    if not torch.isfinite(loss):
        raise FloatingPointError("A non-finite training loss was observed.")
    loss.backward()
    optimizer.step()
    return interaction_size(interaction), float(loss.detach().cpu().item())


def benchmark_training(
    model,
    config,
    train_data,
    device,
    warmup_batches,
    measure_batches,
    repeats,
):
    model.train()
    optimizer = make_optimizer(config, model)
    loader = RepeatingLoader(train_data)

    for _ in range(warmup_batches):
        interaction = extract_interaction(loader.next())
        training_step(model, optimizer, interaction, device)
    synchronize(device)

    measured_per_repeat = (
        len(train_data) if measure_batches == 0 else measure_batches
    )
    if measured_per_repeat <= 0:
        raise ValueError("The training loader contains no batches.")

    reset_peak_memory(device)
    baseline_memory = memory_snapshot(device)
    repeat_seconds = []
    repeat_samples = []
    last_loss = None
    for _ in range(repeats):
        if measure_batches == 0:
            # Start every full-epoch timing repeat at a loader boundary.
            loader = RepeatingLoader(train_data)
        synchronize(device)
        start = time.perf_counter()
        sample_count = 0
        for _ in range(measured_per_repeat):
            interaction = extract_interaction(loader.next())
            batch_samples, last_loss = training_step(
                model, optimizer, interaction, device
            )
            sample_count += batch_samples
        synchronize(device)
        repeat_seconds.append(time.perf_counter() - start)
        repeat_samples.append(sample_count)

    final_memory = memory_snapshot(device)
    seconds_per_batch = [
        value / measured_per_repeat for value in repeat_seconds
    ]
    samples_per_second = [
        samples / seconds
        for samples, seconds in zip(repeat_samples, repeat_seconds)
    ]
    mean_seconds_per_batch = statistics.mean(seconds_per_batch)
    result = {
        "warmup_batches": warmup_batches,
        "measured_batches_per_repeat": measured_per_repeat,
        "full_epoch_per_repeat": measure_batches == 0,
        "repeats": repeats,
        "repeat_seconds": repeat_seconds,
        "seconds_per_batch_mean": mean_seconds_per_batch,
        "seconds_per_batch_std": (
            statistics.pstdev(seconds_per_batch)
            if len(seconds_per_batch) > 1
            else 0.0
        ),
        "samples_per_second_mean": statistics.mean(samples_per_second),
        "samples_per_second_std": (
            statistics.pstdev(samples_per_second)
            if len(samples_per_second) > 1
            else 0.0
        ),
        "estimated_epoch_seconds": mean_seconds_per_batch * len(train_data),
        "train_loader_batches": len(train_data),
        "last_total_loss": last_loss,
        "baseline_gpu_memory": baseline_memory,
        "measured_gpu_memory": final_memory,
        "incremental_peak_allocated_mib": (
            None
            if final_memory["peak_allocated_mib"] is None
            else final_memory["peak_allocated_mib"]
            - baseline_memory["allocated_mib"]
        ),
    }
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    return result


@torch.no_grad()
def inference_step(model, interaction, device):
    interaction = interaction.to(device)
    scores = model.full_sort_predict(interaction)
    batch_size = interaction_size(interaction)
    # Force scores to remain live until the CUDA work is enqueued.
    if scores.dim() != 2 or scores.size(0) != batch_size:
        raise RuntimeError("Unexpected full-sort score shape.")
    del scores
    return batch_size


def benchmark_deployment_inference(
    config,
    dataset,
    test_data,
    device,
    warmup_batches,
    measure_batches,
    repeats,
):
    init_seed(config["seed"], config["reproducibility"])
    start = time.perf_counter()
    model = Mamba4RecBehaviorP3State2(config, dataset).to(device)
    synchronize(device)
    initialization_seconds = time.perf_counter() - start
    model.eval()
    loader = RepeatingLoader(test_data)

    for _ in range(warmup_batches):
        interaction = extract_interaction(loader.next())
        inference_step(model, interaction, device)
    synchronize(device)

    measured_per_repeat = (
        len(test_data) if measure_batches == 0 else measure_batches
    )
    if measured_per_repeat <= 0:
        raise ValueError("The test loader contains no batches.")

    reset_peak_memory(device)
    baseline_memory = memory_snapshot(device)
    repeat_seconds = []
    repeat_samples = []
    for _ in range(repeats):
        if measure_batches == 0:
            loader = RepeatingLoader(test_data)
        synchronize(device)
        start = time.perf_counter()
        sample_count = 0
        for _ in range(measured_per_repeat):
            interaction = extract_interaction(loader.next())
            sample_count += inference_step(model, interaction, device)
        synchronize(device)
        repeat_seconds.append(time.perf_counter() - start)
        repeat_samples.append(sample_count)

    final_memory = memory_snapshot(device)
    seconds_per_batch = [
        value / measured_per_repeat for value in repeat_seconds
    ]
    samples_per_second = [
        samples / seconds
        for samples, seconds in zip(repeat_samples, repeat_seconds)
    ]
    result = {
        "shared_by_rce_kd_and_dped": True,
        "explanation": (
            "Teacher stores and distillation losses are removed at deployment; "
            "both methods deploy the same P3-State2 student."
        ),
        "initialization_seconds": initialization_seconds,
        "parameters": count_parameters(model),
        "warmup_batches": warmup_batches,
        "measured_batches_per_repeat": measured_per_repeat,
        "full_test_loader_per_repeat": measure_batches == 0,
        "repeats": repeats,
        "repeat_seconds": repeat_seconds,
        "seconds_per_batch_mean": statistics.mean(seconds_per_batch),
        "seconds_per_batch_std": (
            statistics.pstdev(seconds_per_batch)
            if len(seconds_per_batch) > 1
            else 0.0
        ),
        "samples_per_second_mean": statistics.mean(samples_per_second),
        "samples_per_second_std": (
            statistics.pstdev(samples_per_second)
            if len(samples_per_second) > 1
            else 0.0
        ),
        "baseline_gpu_memory": baseline_memory,
        "measured_gpu_memory": final_memory,
        "incremental_peak_allocated_mib": (
            None
            if final_memory["peak_allocated_mib"] is None
            else final_memory["peak_allocated_mib"]
            - baseline_memory["allocated_mib"]
        ),
    }
    del model
    clear_cuda(device)
    return result


def benchmark_method(name, model_class, config, train_data, args):
    device = torch.device(config["device"])
    clear_cuda(device)
    init_seed(config["seed"], config["reproducibility"])
    reset_peak_memory(device)

    start = time.perf_counter()
    model = model_class(config, train_data.dataset).to(device)
    synchronize(device)
    initialization_seconds = time.perf_counter() - start
    initialization_memory = memory_snapshot(device)

    result = {
        "method": name,
        "initialization_seconds": initialization_seconds,
        "parameters": count_parameters(model),
        "initialization_gpu_memory": initialization_memory,
        "teacher_artifact_size_mib": (
            {
                "topk": artifact_size(config["teacher_topk_path"]),
                "trajectory": artifact_size(
                    config["teacher_trajectory_path"]
                ),
                "item_embedding": artifact_size(
                    config["teacher_item_embedding_path"]
                ),
                "unified_prefix": (
                    artifact_size(
                        config["teacher_unified_prefix_topk_path"]
                    )
                    if name == "DPED"
                    else None
                ),
            }
            if name != "P3-State2"
            else {
                "topk": None,
                "trajectory": None,
                "item_embedding": None,
                "unified_prefix": None,
            }
        ),
    }
    result["training"] = benchmark_training(
        model=model,
        config=config,
        train_data=train_data,
        device=device,
        warmup_batches=args.warmup_batches,
        measure_batches=args.train_measure_batches,
        repeats=args.train_repeats,
    )

    del model
    clear_cuda(device)
    return result


def relative_overhead(base_result, rce_result, dped_result):
    base_training = base_result["training"]
    rce_training = rce_result["training"]
    dped_training = dped_result["training"]

    def percent(dped_value, rce_value):
        if rce_value == 0:
            return None
        return (dped_value / rce_value - 1.0) * 100.0

    return {
        "rce_training_time_over_student_percent": percent(
            rce_training["seconds_per_batch_mean"],
            base_training["seconds_per_batch_mean"],
        ),
        "dped_training_time_over_student_percent": percent(
            dped_training["seconds_per_batch_mean"],
            base_training["seconds_per_batch_mean"],
        ),
        "dped_training_time_over_rce_percent": percent(
            dped_training["seconds_per_batch_mean"],
            rce_training["seconds_per_batch_mean"],
        ),
        "rce_peak_allocated_over_student_percent": percent(
            rce_training["measured_gpu_memory"]["peak_allocated_mib"],
            base_training["measured_gpu_memory"]["peak_allocated_mib"],
        ),
        "dped_peak_allocated_over_student_percent": percent(
            dped_training["measured_gpu_memory"]["peak_allocated_mib"],
            base_training["measured_gpu_memory"]["peak_allocated_mib"],
        ),
        "dped_peak_allocated_over_rce_percent": percent(
            dped_training["measured_gpu_memory"]["peak_allocated_mib"],
            rce_training["measured_gpu_memory"]["peak_allocated_mib"],
        ),
        "dped_trainable_parameters_over_rce_percent": percent(
            dped_result["parameters"]["trainable_parameters"],
            rce_result["parameters"]["trainable_parameters"],
        ),
        "deployment_inference_overhead_percent": 0.0,
    }


def hardware_metadata(device):
    metadata = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
    }
    if device.type == "cuda":
        metadata.update(
            gpu_name=torch.cuda.get_device_name(device),
            cuda_runtime=torch.version.cuda,
            cudnn_version=torch.backends.cudnn.version(),
        )
    return metadata


def print_summary(result):
    print("\n=== MBHT -> P3-State2 / Tmall efficiency ===")
    for key in ("p3_state2", "rce_kd", "dped"):
        method = result[key]
        training = method["training"]
        memory = training["measured_gpu_memory"]
        print(
            "{:<7s} train={:.4f} +/- {:.4f} s/batch, "
            "throughput={:.1f} samples/s, estimated_epoch={:.1f} s, "
            "peak_allocated={:.1f} MiB, trainable_params={:,}".format(
                method["method"],
                training["seconds_per_batch_mean"],
                training["seconds_per_batch_std"],
                training["samples_per_second_mean"],
                training["estimated_epoch_seconds"],
                memory["peak_allocated_mib"],
                method["parameters"]["trainable_parameters"],
            )
        )
    deployment = result["deployment_student"]
    print(
        "Deploy  inference={:.4f} +/- {:.4f} s/batch, "
        "throughput={:.1f} samples/s, peak_allocated={:.1f} MiB, "
        "params={:,} (shared by both methods)".format(
            deployment["seconds_per_batch_mean"],
            deployment["seconds_per_batch_std"],
            deployment["samples_per_second_mean"],
            deployment["measured_gpu_memory"]["peak_allocated_mib"],
            deployment["parameters"]["trainable_parameters"],
        )
    )
    overhead = result["relative_overhead"]
    print(
        "RCE-KD vs student: training time {:+.2f}%, peak memory {:+.2f}%."
        .format(
            overhead["rce_training_time_over_student_percent"],
            overhead["rce_peak_allocated_over_student_percent"],
        )
    )
    print(
        "DPED vs student: training time {:+.2f}%, peak memory {:+.2f}%."
        .format(
            overhead["dped_training_time_over_student_percent"],
            overhead["dped_peak_allocated_over_student_percent"],
        )
    )
    print(
        "DPED vs RCE-KD: training time {:+.2f}%, peak memory {:+.2f}%, "
        "trainable params {:+.2f}%; deployment inference +0.00%.".format(
            overhead["dped_training_time_over_rce_percent"],
            overhead["dped_peak_allocated_over_rce_percent"],
            overhead["dped_trainable_parameters_over_rce_percent"],
        )
    )


def main():
    args = parse_args()
    validate_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for the GPU time and peak-memory benchmark."
        )

    rce_config, dped_config = build_configs(args)
    device = torch.device(rce_config["device"])
    if device.type != "cuda":
        raise RuntimeError("The resolved RecBole device is not CUDA.")

    init_seed(rce_config["seed"], rce_config["reproducibility"])
    data_start = time.perf_counter()
    dataset = create_dataset(rce_config)
    train_data, _, test_data = data_preparation(rce_config, dataset)
    data_preparation_seconds = time.perf_counter() - data_start

    base_result = benchmark_method(
        name="P3-State2",
        model_class=Mamba4RecBehaviorP3State2,
        config=rce_config,
        train_data=train_data,
        args=args,
    )
    rce_result = benchmark_method(
        name="RCE-KD",
        model_class=Mamba4RecBehaviorP3State2RCEKDSharedTeacher,
        config=rce_config,
        train_data=train_data,
        args=args,
    )
    dped_result = benchmark_method(
        name="DPED",
        model_class=Mamba4RecBehaviorP3State2RCEDPEDSharedTeacherEfficient,
        config=dped_config,
        train_data=train_data,
        args=args,
    )

    clear_cuda(device)
    deployment_result = benchmark_deployment_inference(
        config=rce_config,
        dataset=train_data.dataset,
        test_data=test_data,
        device=device,
        warmup_batches=args.inference_warmup_batches,
        measure_batches=args.inference_measure_batches,
        repeats=args.inference_repeats,
    )

    result = {
        "schema_version": 1,
        "benchmark": "MBHT_teacher_P3_State2_student_Tmall",
        "student_seed": args.seed,
        "teacher_seed": args.teacher_seed,
        "hardware": hardware_metadata(device),
        "data_preparation_seconds": data_preparation_seconds,
        "train_batch_size": int(rce_config["train_batch_size"]),
        "eval_batch_size": int(rce_config["eval_batch_size"]),
        "final_method_parameters": {
            "rce_kd_weight": args.rce_kd_weight,
            "trajectory_weight": args.trajectory_weight,
            "prefix_distribution_weight": (
                args.prefix_distribution_weight
            ),
            "prefix_distribution_temperature": (
                args.prefix_distribution_temperature
            ),
            "evolution_temperature": args.evolution_temperature,
            "direction_trajectory_weight": (
                args.direction_trajectory_weight
            ),
            "magnitude_trajectory_weight": (
                args.magnitude_trajectory_weight
            ),
        },
        "p3_state2": base_result,
        "rce_kd": rce_result,
        "dped": dped_result,
        "deployment_student": deployment_result,
        "relative_overhead": relative_overhead(
            base_result, rce_result, dped_result
        ),
    }

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(result, output_file, ensure_ascii=False, indent=2)
    print_summary(result)
    print("Saved JSON: {}".format(output_path.resolve()))


if __name__ == "__main__":
    main()
