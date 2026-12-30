"""Companion to benchmark_mbht_tmall_rce_dped_efficiency.py, for R2.4.

python benchmark_mbht_tmall_cache.py --check-only
python benchmark_mbht_tmall_cache.py --measure --gpu_id 0 --repeats 1

Use the original MBHT environment for --measure, with trusted project files
and a trusted local MBHT checkpoint. No student weights or training needed.
Only new, temporary output paths are passed to the four export functions.
The result JSON records setup separately from the four cache export times.
"""
import argparse
import gc
import hashlib
import inspect
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
MBHT = BASE / "mbht"
STUDENT = BASE / "student"
# Found in the seed-2022 candidate-pool and prefix analyses, not in timing JSON.
HINT_2022 = "saved/MBHT-tmall_beh-Sep-03-2026_20-47-56.pth"
MIB = 1024 ** 2
EXPORTERS = ("run_MBHT_top100", "run_MBHT_trajectory4",
             "export_MBHT_item_embedding", "run_MBHT_unified_prefix_top100_trajectory")


def arguments():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    m = p.add_mutually_exclusive_group()
    m.add_argument("--check-only", "--check_only", action="store_true",
                   help="Inspect existing files only (default).")
    m.add_argument("--measure", action="store_true",
                   help="Time fresh exports, without retraining the teacher.")
    p.add_argument("--teacher-seed", "--teacher_seed", type=int, default=2022)
    p.add_argument("--gpu-id", "--gpu_id", type=int, default=0)
    p.add_argument("--mbht-root", type=Path, default=MBHT)
    p.add_argument("--student-root", type=Path, default=STUDENT)
    p.add_argument("--checkpoint", type=Path,
                   help="Explicit trusted .pth file. Relative paths start at the MBHT root.")
    p.add_argument("--out-dir", type=Path, default=Path("efficiency_results"))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--keep-exports", action="store_true",
                   help="Keep the new caches instead of deleting temporary copies.")
    a = p.parse_args()
    if a.repeats < 1 or a.gpu_id < 0:
        p.error("repeats must be positive and gpu_id nonnegative")
    for attr in ("mbht_root", "student_root", "out_dir"):
        setattr(a, attr, getattr(a, attr).expanduser().resolve())
    return a


def files(seed):
    return {
        "topk": Path(f"teacher_logits/MBHT_top100_tmall_beh_train_seed{seed}.pt"),
        "trajectory": Path(f"teacher_trajectories/MBHT_trajectory4_tmall_beh_train_seed{seed}.pt"),
        "item_embedding": Path(f"teacher_embeddings/MBHT_item_embedding_tmall_beh_seed{seed}.pt"),
        "unified_prefix": Path("teacher_unified_prefix_logits") /
            f"MBHT_unified_prefix_top100_trajectory_tmall_beh_train_seed{seed}.pt",
    }


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def read_cache(path):
    # PyTorch 2.2 supports lazy CPU mapping. Never unpickle arbitrary classes
    # from caches. The legacy .pt format may require one CPU allocation.
    import torch
    kw = {"map_location": "cpu", "weights_only": True}
    if "mmap" in inspect.signature(torch.load).parameters:
        kw["mmap"] = True
    try:
        obj = torch.load(str(path), **kw)
    except RuntimeError as e:
        if "mmap" not in str(e).lower() or "mmap" not in kw:
            raise
        kw.pop("mmap")
        obj = torch.load(str(path), **kw)
    meta = obj["metadata"]
    keys = ("teacher", "dataset", "phase", "seed", "checkpoint", "checkpoint_sha256",
            "item_mapping_sha256", "topk", "topk_per_prefix", "state_dtype", "score_dtype")
    result = {k: meta[k] for k in keys if k in meta}
    result["path"] = str(path)
    result["size_mib"] = path.stat().st_size / MIB
    if "sample_ids" in obj:
        result["rows"] = int(obj["sample_ids"].shape[0])
    return result


def inspect_files(a):
    parts, problems, paths, hashes, mappings = {}, [], set(), set(), set()
    for key, rel in files(a.teacher_seed).items():
        path = next((root / rel for root in (a.student_root, a.mbht_root)
                     if (root / rel).is_file()), None)
        if not path:
            print(f"[{key}] no old cache found: {rel}")
            continue
        try:
            info = read_cache(path)
        except Exception as e:
            problems.append(f"Could not check {path}: {e}")
            continue
        parts[key] = info
        print(f"[{key}] {path} ({info['size_mib']:.2f} MiB)")
        print("    seed:", info.get("seed"), "checkpoint:", info.get("checkpoint"))
        if info.get("seed") is not None and str(info["seed"]) != str(a.teacher_seed):
            problems.append(f"{key}: unexpected teacher seed")
        if (info.get("teacher", "MBHT") != "MBHT" or info.get("dataset", "tmall_beh") != "tmall_beh"
                or info.get("phase", "train") != "train"):
            problems.append(f"{key}: unexpected teacher, dataset or phase")
        if info.get("checkpoint"):
            paths.add(str(info["checkpoint"]))
        if info.get("checkpoint_sha256"):
            hashes.add(info["checkpoint_sha256"].lower())
        if info.get("item_mapping_sha256"):
            mappings.add(info["item_mapping_sha256"])
    if len({Path(x).name for x in paths}) > 1 or len(hashes) > 1 or len(mappings) > 1:
        problems.append("The existing cache files disagree on checkpoint or item mapping.")
    selected = None
    candidates = []
    if a.checkpoint:
        candidates = [(a.mbht_root / a.checkpoint.expanduser()).resolve()]
    else:
        for raw in sorted(paths):
            path = Path(raw)
            candidates.extend([(a.mbht_root / path).resolve(),
                               (a.mbht_root / "saved" / path.name).resolve(),
                               (a.student_root / "saved" / path.name).resolve()])
        if not paths and a.teacher_seed == 2022:
            candidates.append((a.mbht_root / HINT_2022).resolve())
            print("No cache path metadata. Using the related seed-2022 run as a hint only.")
    candidates = list(dict.fromkeys(candidates))
    for c in candidates:
        if c.is_file() and c.suffix.lower() == ".pth":
            if hashes and digest(c) not in hashes:
                print("Different SHA-256, skipping", c)
                continue
            selected = c
            break
    actual_hash = digest(selected) if selected else None
    if selected:
        if paths and selected.name not in {Path(x).name for x in paths} and not hashes:
            problems.append("Checkpoint filename differs from existing cache metadata.")
        print("Teacher checkpoint:", selected)
        print("SHA-256:", actual_hash, "(verified against cache)" if hashes else "(no stored hash)")
    else:
        print("No matching .pth found. Checked:", *candidates, sep="\n  ")
        print("Specify --checkpoint /absolute/path/to/teacher.pth if it was moved.")
    requirements = ["MBHT.yaml"] + [x + ".py" for x in EXPORTERS]
    requirements += [f"dataset/tmall_beh/tmall_beh.{phase}.inter"
                     for phase in ("train", "valid", "test")]
    missing = [s for s in requirements if not (a.mbht_root / s).is_file()]
    for s in missing:
        print("Missing for --measure:", a.mbht_root / s)
    for msg in problems:
        print("CHECK:", msg)
    return selected, {"existing_caches": parts, "checkpoint": str(selected) if selected else None,
                       "checkpoint_sha256": actual_hash, "matched_stored_hash": bool(hashes and selected),
                       "metadata_issues": problems, "missing_measurement_files": missing}


def hardware(torch, dev):
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(i)
    return {"platform": platform.platform(), "python": platform.python_version(),
            "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(), "gpu_name": props.name,
            "gpu_memory_mib": props.total_memory / MIB, "logical_cuda_index": i,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_uuid_if_exposed": str(getattr(props, "uuid", "")) or None}


def measure(a, ckpt, report):
    # Load the MBHT fork of RecBole, not the student fork. Hide CLI options
    # from RecBole's command-line config parser.
    os.chdir(str(a.mbht_root))
    sys.path.insert(0, str(a.mbht_root))
    sys.argv = sys.argv[:1]
    import torch
    import run_MBHT_top100 as top
    import run_MBHT_trajectory4 as traj
    import export_MBHT_item_embedding as emb
    import run_MBHT_unified_prefix_top100_trajectory as unified
    from recbole.config import Config
    from recbole.data import create_dataset
    from recbole.data.utils import get_dataloader
    from recbole.utils import init_seed, get_model

    start = time.perf_counter()
    cfg = Config(model="MBHT", dataset="tmall_beh", config_file_list=["MBHT.yaml"],
                 config_dict={"gpu_id": a.gpu_id, "seed": a.teacher_seed, "train_batch_size": 128})
    dev = torch.device(cfg["device"])
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for --measure.")
    if int(cfg["seed"]) != a.teacher_seed:
        raise ValueError("MBHT configuration changed the requested seed.")
    init_seed(cfg["seed"], cfg["reproducibility"])
    report["hardware"] = hardware(torch, dev)
    print("Actual hardware:", report["hardware"])
    ds = create_dataset(cfg)
    train, _, _ = ds.build()
    n = len(train)
    if n != 462945:
        raise ValueError(f"Expected the original Tmall training partition (462945 rows), got {n}.")
    report.update(train_rows=n, teacher_batch_size=int(cfg["train_batch_size"]),
                  topk=100, trajectory_dtype="float16", unified_score_dtype="float16",
                  data_path=str(cfg["data_path"]), teacher_config=str(a.mbht_root / "MBHT.yaml"))
    loader = get_dataloader(cfg, "train")(cfg, train, None, shuffle=False)
    model = get_model(cfg["model"])(cfg, train)
    # RecBole checkpoints contain a Config object. Only use your own trusted .pth.
    kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    payload = torch.load(str(ckpt), **kwargs)
    if not isinstance(payload, dict) or "top_items" in payload:
        raise ValueError("Expected MBHT weights, not a prediction cache.")
    saved = payload.get("config")
    stored_seed = None
    if saved is not None:
        try:
            stored_seed = saved["seed"]
        except (TypeError, KeyError, AttributeError):
            pass
    report["stored_seed"] = None if stored_seed is None else int(stored_seed)
    if stored_seed is not None and int(stored_seed) != a.teacher_seed:
        raise ValueError(f"Teacher seed {stored_seed} != {a.teacher_seed}")
    if stored_seed is None and not report["matched_stored_hash"]:
        print("WARNING: teacher identity can only be checked by file name and cache metadata.")
    state = payload.get("state_dict", payload.get("model_state_dict", payload))
    model.load_state_dict(state, strict=True)
    model.to(dev).eval()
    mapping = emb.item_mapping_sha256(train, cfg["ITEM_ID_FIELD"])
    for key, old in report["existing_caches"].items():
        if old.get("item_mapping_sha256") and old["item_mapping_sha256"] != mapping:
            raise ValueError(f"{key}: dataset item mapping does not match the existing cache.")
    torch.cuda.synchronize(dev)
    report["setup_seconds"] = time.perf_counter() - start

    def write_embedding(path):
        source, tensor, rows, trimmed = emb.find_item_embedding(state, int(train.item_num))
        # Reuse the digest already computed during checkpoint verification.
        meta = {"format_version": 1, "teacher": "MBHT", "dataset": "tmall_beh",
                "seed": a.teacher_seed, "item_num": int(tensor.size(0)),
                "hidden_size": int(tensor.size(1)), "dtype": "float32", "padding_idx": 0,
                "source_key": source, "source_row_count": rows, "mask_token_row_removed": trimmed,
                "checkpoint": str(ckpt), "checkpoint_sha256": report["checkpoint_sha256"],
                "item_mapping_sha256": mapping, "teacher_score_rule": "state_dot_item_embedding"}
        torch.save({"item_embedding": tensor, "metadata": meta}, str(path))

    exports = {
        "topk": lambda path: top.export_teacher_topk_logits(
            model, loader, train, cfg, "train", 100, ckpt, path),
        "trajectory": lambda path: traj.export_teacher_trajectories(
            model, loader, train, cfg, ckpt, path, "float16"),
        "item_embedding": write_embedding,
        "unified_prefix": lambda path: unified.export_unified_prefix_logits(
            model, loader, train, cfg, ckpt, path, 100, "float16"),
    }
    result_dir = Path(tempfile.mkdtemp(prefix="mbht_cache_", dir=str(a.out_dir)))
    out = result_dir / "cache_timing.json"
    print("New result:", out, flush=True)
    report["timing_scope"] = (
        "Sum of serial per-artifact wall times for train only, including export, "
        "CUDA synchronization, serialization and file fsync. One teacher/loader. "
        "Setup, previous-cache inspection, integrity checks and cleanup excluded. "
        "RCE-KD uses the three shared artifacts in the original efficiency table. "
        "DPED adds the unified prefix artifact. No teacher training or student runs.")
    report["runs"] = []
    for rep in range(a.repeats):
        row = {"repeat": rep + 1, "seconds": {}, "size_mib": {}}
        report["runs"].append(row)
        for name, export in exports.items():
            gc.collect()
            path = result_dir / f"repeat_{rep+1}_{name}.pt"
            torch.cuda.synchronize(dev)
            t = time.perf_counter()
            export(path)
            torch.cuda.synchronize(dev)
            with path.open("rb") as f:
                os.fsync(f.fileno())
            elapsed = time.perf_counter() - t
            row["seconds"][name] = elapsed
            row["size_mib"][name] = path.stat().st_size / MIB
            print(f"{name}: {elapsed:.3f} s, {row['size_mib'][name]:.2f} MiB", flush=True)
            check = read_cache(path)
            if name != "item_embedding" and check.get("rows") != n:
                raise ValueError(f"{name}: exported row count differs from training size")
            if check.get("item_mapping_sha256") and check["item_mapping_sha256"] != mapping:
                raise ValueError(f"{name}: exported item mapping differs")
            old = report["existing_caches"].get(name)
            if old and abs(old["size_mib"] - row["size_mib"][name]) > 0.1:
                row.setdefault("size_warnings", []).append(name)
                print("WARNING: size differs from original cache; verify export configuration.")
            if not a.keep_exports:
                path.unlink()
        row["rce_seconds"] = sum(row["seconds"][k] for k in ("topk","trajectory","item_embedding"))
        row["dped_extra_seconds"] = row["seconds"]["unified_prefix"]
        row["dped_seconds"] = row["rce_seconds"] + row["dped_extra_seconds"]
        report["mean_seconds"] = {k: statistics.mean(r[k] for r in report["runs"])
                                  for k in ("rce_seconds","dped_extra_seconds","dped_seconds")}
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("Mean seconds:", report["mean_seconds"])
    print("Saved:", out)


def main():
    a = arguments()
    ckpt, report = inspect_files(a)
    report.update(teacher_seed=a.teacher_seed, mbht_root=str(a.mbht_root),
                  student_root=str(a.student_root), requested_gpu_id=a.gpu_id)
    if not a.measure:
        try:
            import torch
            print("Visible GPUs now (logical indices, not the historical GPU ID):",
                  {i: torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())})
        except (ImportError, RuntimeError) as e:
            print("Current GPU inspection unavailable:", e)
        if not report["existing_caches"]:
            print("No old cache metadata verified. A suggested path alone cannot prove provenance.")
        if ckpt and not report["metadata_issues"] and not report["missing_measurement_files"]:
            print("Required paths found. The model and CUDA runtime are tested only in --measure.")
        print("Inspection only. No export, training or file changes.")
        return int(not ckpt or bool(report["metadata_issues"]) or bool(report["missing_measurement_files"]))
    if not ckpt or report["metadata_issues"] or report["missing_measurement_files"]:
        raise SystemExit("Resolve the checkpoint, file or cache issues above before measurement.")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    needed = (3200 * a.repeats if a.keep_exports else 2400) * MIB
    if shutil.disk_usage(a.out_dir).free < needed:
        raise SystemExit("Insufficient space for temporary exports. Choose another --out-dir.")
    measure(a, ckpt, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
