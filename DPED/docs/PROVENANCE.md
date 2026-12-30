# Implementation and verification notes

## What this package contains

The supplied student project contributed the P3-State2 training and evaluation entry points, SharedTeacher models, baselines, ablations and analysis code. The recovered files include the student backbone, cache readers, data conversion scripts, teacher exporters, SASRec distillation models, GRU4Rec RCE-KD, MBHT overlay and the three supplementary experiments. The original project directories were reorganized for distribution. Personal machine paths have been removed. Keep imports and filenames case-sensitive.

The examples in the README show how to select a seed and a teacher. Exact historical run identities require the original logs. Each model should use the checkpoint selected by validation NDCG@10. Never select a checkpoint by its test accuracy.

## Release-specific code

- `student/run_distillation.py` is a new launcher. It resolves the teacher artifact paths for the selected dataset and seed. The original SASRec DPED objective is exposed through a shared mixin. Local imports avoid modifying the installed RecBole package.
- `student/direction_magnitude_trajectory_loss.py` is a compatibility implementation. It uses the retained SASRec temperature-scaled, masked prefix KL formula and averages over valid auxiliary prefix pairs. The caller rejects nonzero direction or magnitude loss weights. The original exploratory transition module was unavailable. Reported agreement between adjacent predictions has its own evaluation script.
- `student/gru4recrcedped.py` is a new adapter combining RecBole GRU4Rec's projected position states with the retained DPED objective. It is unverified against the historical GRU4Rec implementation.
- `analysis/overlap.py` and `analysis/paired.py` are newly packaged verification tools. They require explicit inputs. They never infer additional score precision or replace inconsistent records.
- The retained `run_behavior_p3_state2_kd_trajectory.py` combines final Top-K KD and prefix state matching. The exact entry point and loss configuration for Table 4's Four-Prefix Trajectory KD baseline remain unconfirmed. Do not infer equivalence from its filename.

## Configuration changes

Student presets follow the manuscript's common settings. Earlier YAML snapshots also contained development defaults. Actual historical overrides for every run are unavailable. These are runnable starting points for new experiments, not exports of all historical configurations.

| Student option | Earlier DPED preset | Release preset |
| --- | ---: | ---: |
| Maximum epochs | 140 | 100 |
| Validation patience | 10 | 5 |
| Evaluation batch size | 4096 | 1024 |
| Tmall history limit | 200 | 199 |
| State loss weight | 0.5 | 1.0 |
| Prefix ranking weight | 0.25 | 0.5 |
| Direction loss weight | 0.05 | 0 |
| RCE history and target exclusion switches | off | on |

The release presets also use a gradient norm cap of 5.0 and request 12 metric decimal places for new student runs. Reporting precision can affect checkpoint selection in near-ties. Record the effective settings, evaluator version and raw target ranks when available. The original benchmark and shortened-history driver had explicit exclusion switches set to false. The release versions align them with the training presets. Historical timings and predictions must be evaluated with their original configuration and checkpoints.

The MBHT training configuration comes from the teacher project. Its training batch size is 64. The cache benchmark uses 128 during export to match the timing protocol, which excludes teacher and loader setup. Three serial repetitions measure runtime variability at a fixed teacher. The four timed files are the final Top-100 predictions, four-prefix states, item embeddings and unified prefix predictions. The separate single-prefix and test-set exports serve diagnostics. Do not include them in the four-file benchmark.

## Validation scope

- On the released Tmall files, the splitter produced 462,945 training, 4,991 validation and 5,008 test instances. The overlap tool identified four cases. The retained diagnostic pair had 276 RCE-KD hits and 279 DPED hits at cutoff 10 both before and after filtering. This evaluation used a single checkpoint pair.
- The analysis script was checked on six sets of five paired runs and a separate set of three paired long-history runs. Source records are separate from this code distribution. These checks establish the computation performed on the supplied scores. They do not authenticate the original score precision, pairing or seed identity.
- The IJCAI and MovieLens converters were exercised on small synthetic fixtures. The CLI resolved 15 combinations of dataset, architecture and method for the non-Mamba launch path.
- The release was checked for Python syntax, local import names, YAML parsing and selected command plans. GPU training, checkpoints and numerical equivalence of the adapters still need end-to-end verification.
- Dataset copies, prediction files, historical checkpoints and trained parameter caches are not distributed here. Keep each seed's exported cache files together. A matching filename alone does not establish identical teacher weights or vocabulary order.

## Upstream components

The BC-Mamba4Rec student builds on Mamba4Rec by Chengkai Liu and collaborators. MBHT uses the MBHT-KDD22 project by Yuhao Yang and collaborators. The original notices are included in [LICENSE-Mamba4Rec.txt](LICENSE-Mamba4Rec.txt) and [LICENSE-MBHT.txt](LICENSE-MBHT.txt). RecBole, Mamba and datasets are separate dependencies governed by their upstream terms.
