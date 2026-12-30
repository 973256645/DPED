# DPED

**Distilling Preference Evolution Dynamics for Sequential Recommendation**

DPED trains a compact sequential recommender with final-state RCE-KD, prefix-state alignment and prefix ranking distillation over a shared candidate pool. The trained student scores items without the teacher at inference.

This research package contains recovered experiment sources and new reproduction utilities. [Implementation notes](docs/PROVENANCE.md) distinguish the retained code from the two compatibility implementations and the reconstructed launch settings. The checks performed so far cover data preparation, analysis and command construction. Full model training still requires validation on the target GPU environment.

| Directory | Purpose |
| --- | --- |
| [data_prep](data_prep) | Fixed Tmall, IJCAI and MovieLens-1M splits |
| [student](student) | Student training, RecBole teacher exports, ablations, diagnostics and timing |
| [mbht](mbht) | Overlay for the MBHT teacher project, including the experimental model file |
| [analysis](analysis) | Paired statistical comparisons and sensitivity to overlapping targets |

## 1. Environment

Use Linux and Bash. The study used a Tesla V100 with 32 GB memory, Python 3.8.18, PyTorch 2.2.1, CUDA 11.8 and RecBole 1.2.1 for student training. Start in the repository root. These examples assume the matching CUDA toolkit, PyTorch build and compiler are installed.

```bash
python -m pip install -r requirements.txt
# Only the Mamba student needs the compiled Mamba and causal convolution extensions.
python -m pip install --no-build-isolation 'causal-conv1d>=1.2,<2' 'mamba-ssm>=1.2,<2'
python -c 'import torch, recbole; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

The extension ranges are installation guidance. Use wheels matching the local Python, PyTorch and CUDA ABI. The statistical utilities need only SciPy and Python's standard library. Use trusted local checkpoints and caches throughout.

**MBHT setup.** Obtain [MBHT-KDD22](https://github.com/yuh-yang/MBHT-KDD22) in a separate working directory and install its dependencies. Use its bundled RecBole implementation for the teacher. The example below creates a fresh working copy. Keep the original dataset directory separate from the derived partitions. The MBHT overlay uses its own local RecBole package in this working copy.

```bash
ROOT="$PWD"
# Set MBHT_SRC to the upstream folder containing recbole/ and run_MBHT.py.
: "${MBHT_SRC:?Set MBHT_SRC to the upstream project root}"
test -f "$MBHT_SRC/recbole/model/layers.py" || exit 1
mkdir -p work/teacher
cp -R "$MBHT_SRC/recbole" work/teacher/
cp -R mbht/. work/teacher/
(cd work/teacher && python -c 'from recbole.model.layers import HGNN')
```

The student process runs from `student/`. The MBHT process runs from `work/teacher/`. Do not set a global PYTHONPATH pointing at either RecBole installation.

## 2. Fixed partitions

Download Tmall and IJCAI from the MBHT distribution. Obtain the original GroupLens MovieLens-1M files for the movie experiment. Run each command only for the dataset in use. The environment variables below name the source folders containing the released files.

```bash
python data_prep/prepare_mbht_taobao.py --input "$TMALL_RAW" --output student/dataset/mbht_taobao
python data_prep/prepare_mbht_ijcai.py --input "$IJCAI_RAW" --output student/dataset/ijcai_beh --output-prefix ijcai_beh
python data_prep/prepare_ml1m_inter.py --input_dir "$ML1M_RAW" --output_dir student/dataset/ml-1m --dataset_name ml-1m --max_seq_length 200 --min_user_interactions 4
```

For Tmall the student and teacher projects use different dataset names. Reuse the same split files under both naming conventions. These commands assume the clean working copy created above.

```bash
mkdir -p student/dataset/tmall_beh work/teacher/dataset/tmall_beh
for part in train valid test; do
    src="student/dataset/mbht_taobao/mbht_taobao.$part.inter"
    cp "$src" "student/dataset/tmall_beh/tmall_beh.$part.inter"
    cp "$src" "work/teacher/dataset/tmall_beh/tmall_beh.$part.inter"
done
```

Tmall should contain **462,945 / 4,991 / 5,008** training, validation and test records, excluding headers. Keep the original row order. Changing the split, vocabulary, teacher or preprocessing invalidates dependent caches. The fixed Tmall split assigns sessions by the parity of the MD5 digest. IJCAI uses deterministic stratification. MovieLens-1M uses chronological leave-two-out evaluation.

## 3. LightSANs and CORE

Use the following combinations for Tables 2, 3, 17 and 18. Prepare teacher caches once per dataset and fixed teacher checkpoint. The seed numbers below demonstrate syntax. Record the actual teacher and student seeds for every run.

| Teacher | Student | Dataset argument | Teacher configuration |
| --- | --- | --- | --- |
| LightSANs | SASRec | `tmall_beh`, `ijcai_beh` | `LightSANs_teacher_multidataset.yaml` |
| LightSANs | SASRec | `ml-1m` | `LightSANs_teacher_ml1m.yaml` |
| CORE | SASRec, GRU4Rec | `tmall_beh` | `CORE_teacher_multidataset.yaml` |

```bash
cd "$ROOT/student"
T=2020
BASE=(--teacher_model LightSANs --dataset tmall_beh --config LightSANs_teacher_multidataset.yaml --seed "$T" --gpu_id 0)
python run_RecBole_top100_multidataset.py "${BASE[@]}" --split train --train_if_missing true
# Set CKPT to the single selected validation-best teacher checkpoint.
: "${CKPT:?Set CKPT to the matching teacher checkpoint}"
python run_RecBole_trajectory4_multidataset.py "${BASE[@]}" --split train --checkpoint "$CKPT"
python run_RecBole_unified_prefix_top100_trajectory_multidataset.py "${BASE[@]}" --split train --checkpoint "$CKPT"
python export_RecBole_item_embedding.py "${BASE[@]}" --checkpoint "$CKPT"
```

The first command can train a missing teacher. If several checkpoints match, supply the same explicit `--checkpoint` to all four commands. CORE item embeddings incorporate its scoring temperature in the export.

```bash
# A dry run checks the planned paths and overrides without requiring PyTorch.
python run_distillation.py --dataset tmall_beh --teacher LightSANs --student SASRec --method dped --teacher-seed 2020 --seed 2021 --dry-run

# Replace the example seed with each matched student seed.
for method in student rce dped; do
    python run_distillation.py --dataset tmall_beh --teacher LightSANs --student SASRec \
        --method "$method" --teacher-seed 2020 --seed 2021
done
```

For Table 17, cross `--hidden` in 8, 16, 32 with `--prefix-temperature` in 0.5, 1, 2. For Table 18, begin at `--rce-weight 5 --rce-temperature 1 --beta 5 --sampling-temperature 10`. Change one option at a time to 2.5/10, 0.5/2, 2.5/10 and 5/20 respectively. Select on validation NDCG@10. Keep the model selection protocol identical.

## 4. MBHT and BC-Mamba4Rec

In the MBHT environment, train the teacher, select its best checkpoint and save the Top-100 cache. Use one checkpoint for all remaining exports. The rolling-prefix supplement expects the seed-2020 teacher.

```bash
cd "$ROOT/work/teacher"
T=2020
python run_MBHT_top100.py --seed "$T" --gpu_id 0 --export_phases train
# Set MBHT_CKPT to the newly selected MBHT .pth file, using an absolute path.
: "${MBHT_CKPT:?Set MBHT_CKPT to the teacher weights}"
for script in run_MBHT_trajectory4.py export_MBHT_item_embedding.py \
    run_MBHT_unified_prefix_top100_trajectory.py run_MBHT_prefix_top100_trajectory.py \
    run_MBHT_unified_prefix_top100_trajectory_test.py; do
    python "$script" --seed "$T" --gpu_id 0 --checkpoint "$MBHT_CKPT" || exit 1
done
for folder in teacher_logits teacher_embeddings teacher_trajectories teacher_unified_prefix_logits teacher_prefix_logits; do
    mkdir -p "$ROOT/student/$folder"
    cp "$folder/"*seed"$T".pt "$ROOT/student/$folder/"
done
```

The test-only unified cache is used for prediction-change diagnostics. It is never a training input. Check the checkpoint identity and item mapping in the training caches before launching student runs.

```bash
cd "$ROOT/student"
T=2020
S=2021
python run_behavior_p3_state2.py --seed="$S"
python run_behavior_p3_state2_rce_kd_SharedTeacher.py --teacher_seed "$T" --seed "$S"
python run_behavior_p3_state2_rce_dped_SharedTeacher_Efficient.py --teacher_seed "$T" --seed "$S"
```

Use a fixed teacher and the same five student seeds for the main comparisons. For ablations, set the teacher and student list explicitly. Record the resolved configuration, checkpoint names and full evaluation logs. Do not pair runs by metric rank.

## 5. Supplementary experiments

All commands here run from `student/`. Use `--check_only` first, then remove that flag to start training. The second script requires the MBHT data folder and checkpoint used for its training caches.

```bash
python run_dped_supplementary_exp1.py --teacher_seed 2020 --check_only
python run_dped_supplementary_exp2.py --teacher_data_dir ../work/teacher/dataset/tmall_beh --teacher_checkpoint "$MBHT_CKPT" --check_only
python run_dped_supplementary_exp3.py --teacher_seed 2020 --check_only
```

| Results | Entry points and controls |
| --- | --- |
| Table 4 | `run_behavior_p3_state2_kd.py`, `run_behavior_p3_state2_rrd.py`, `run_behavior_p3_state2_de_rrd.py`, `run_behavior_p3_state2_htd.py`, `run_behavior_p3_state2_unkd.py`. See the trajectory baseline note in [implementation notes](docs/PROVENANCE.md). |
| Table 5 | Set `--prefix_distribution_weight 0` for state only or `--trajectory_weight 0` for prefix only in the efficient DPED command. Use `run_behavior_p3_state2_rce_dped_LocalPrefix_Efficient.py` for local candidates and supplement 3 for prefix-wise RCE-KD. |
| Tables 6–7 | `run_behavior_p3_state2_rce_dped_candidate_space_ablation.py --candidate_space_mode` with `final_topk`, `adjacent_union` or `global_union`. Use `run_equal_candidate_control.py --target_count 100` for matched budgets and supplement 1 for past-only. Set distinct output directories for hash seeds. |
| Tables 8–10 | `run_behavior_p3_state2_rce_dped_prefix_count_ablation.py --prefix_subset_mode` with `final_only`, `early_2`, `middle_2`, `late_2`, `late_3` or `all_4`. Repeat with the matching caches for each teacher seed. |
| Table 11 and prefix plot | `run_mbht_tmall_rce_dped_prefix_evaluation.py` and `plot_mbht_tmall_prefix_performance.py` |
| Table 12 | Supplement 2 evaluates the next item at each eligible intermediate position and trains the matched Prefix-CE control. |
| Tables 13–14 | `run_sequence_length_group_evaluation.py` and `run_adjacent_prefix_change_consistency.py`. Both take `--seed`, `--teacher_seed`, `--rce_checkpoint` and `--dped_checkpoint`. The second also requires `--analysis_teacher_unified_prefix_path` pointing to the test-only cache. |
| Tables 15–16 | `benchmark_mbht_tmall_rce_dped_efficiency.py` for student training and deployment. Measure teacher export separately as shown below. |
| Table 19 | `evaluate_r53_tmall.py` produces popularity diagnostics, teacher-error summaries and the per-instance ranks. |
| Tables 20–21 | `analysis/paired.py`, with separate families for the main and longest-history comparisons. |

## 6. Independent checks

**Cache generation.** Run the benchmark in the MBHT environment. This benchmark checks existing caches, then writes fresh exports to a temporary location. The paper's timing check used teacher seed 2022. Prepare matching files first or pass a different seed for a new benchmark.

```bash
cd "$ROOT/student"
python benchmark_mbht_tmall_cache.py --mbht-root ../work/teacher --teacher-seed 2022 --check-only
python benchmark_mbht_tmall_cache.py --mbht-root ../work/teacher --teacher-seed 2022 --measure --repeats 3
```

**Target overlap.** In the student environment, use matched RCE-KD and DPED checkpoints. Set `MBHT_PYTHON` to the interpreter for the teacher. Use a new output path for each run.

```bash
python evaluate_r53_tmall.py --rce-checkpoint "$RCE_CKPT" --dped-checkpoint "$DPED_CKPT" --check-only
python evaluate_r53_tmall.py --rce-checkpoint "$RCE_CKPT" --dped-checkpoint "$DPED_CKPT" \
    --mbht-checkpoint "$MBHT_CKPT" --mbht-config ../work/teacher/MBHT.yaml \
    --mbht-root ../work/teacher --mbht-python "$MBHT_PYTHON" --out r53_results/recheck
python ../analysis/overlap.py dataset/mbht_taobao r53_results/recheck/per_instance.csv
```

The overlap check validates row ordering, internal session and target IDs, and the available recommendation lists. It excludes a test instance only when its target appears in a training history with the same session identifier.

**Paired analysis.** Export a CSV with this header. Keep the precision of the evaluator output.

```csv
dataset,teacher,student,pair_id,method,hr10,ndcg10,mrr10
```

Use dataset labels `Tmall`, `IJCAI` and `ML-1M`. Supply both `RCE-KD` and `DPED` for each matched pair. Use architecture names exactly as shown above, including `MBHT` and `BC-Mamba4Rec`. The main file has 60 rows across six configurations. Include the shared Tmall LightSANs–SASRec comparison once. The separate long-history file has six rows with dataset label `Tmall-101-200`, teacher `MBHT` and student `BC-Mamba4Rec`.

```bash
cd "$ROOT"
python analysis/paired.py main_runs.csv --family main > table20.csv
python analysis/paired.py long_runs.csv --family long > table21.csv
```

The script reports mean paired differences, sample SDs, pointwise 95% intervals, two-sided paired t-tests and Holm correction over 18 or 3 tests. Significance decisions use unrounded computed p-values. Input scores, predictions, datasets and weights are supplied by the experimenter.
