"""Release launcher for the LightSANs and CORE experiments. Run in student/."""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = ("tmall_beh", "ijcai_beh", "ml-1m")


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--teacher", required=True, choices=("CORE", "LightSANs"))
    p.add_argument("--student", required=True, choices=("SASRec", "GRU4Rec"))
    p.add_argument("--method", required=True, choices=("student", "rce", "dped"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--teacher-seed", type=int, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--prefix-temperature", type=float, default=1.)
    p.add_argument("--rce-weight", type=float, default=5.)
    p.add_argument("--rce-temperature", type=float, default=1.)
    p.add_argument("--sampling-temperature", type=float, default=10.)
    p.add_argument("--beta", type=float, default=5.)
    p.add_argument("--dry-run", action="store_true", help="Show settings without loading data or PyTorch.")
    a = p.parse_args()
    if a.teacher == "CORE" and a.dataset != "tmall_beh":
        p.error("CORE is used on Tmall in this study.")
    if a.student == "GRU4Rec" and a.teacher != "CORE":
        p.error("GRU4Rec uses the CORE teacher.")
    if min(a.hidden, a.prefix_temperature, a.rce_temperature, a.sampling_temperature) <= 0:
        p.error("Width and temperatures must be positive.")
    return a


def plan(a):
    files = ["SASRec_tmall_beh.yaml"]
    opts = dict(seed=a.seed, teacher_seed=a.teacher_seed, gpu_id=str(a.gpu),
                MAX_ITEM_LIST_LENGTH=200 if a.dataset == "ml-1m" else 199,
                hidden_size=a.hidden, metric_decimal_place=12, dataset=a.dataset,
                checkpoint_dir="saved", log_wandb=False, data_path="./dataset/")
    if a.student == "SASRec":
        opts["inner_size"] = a.hidden * 4
    else:
        opts.update(embedding_size=64, num_layers=1, dropout_prob=0.3)
    caches = {}
    if a.method != "student":
        files.append("SASRecRCEDPED.yaml" if a.method == "dped" else "SASRecRCEKD.yaml")
        if a.student == "GRU4Rec":
            files.append("GRU4RecRCEKD.yaml")
        opts.update(rce_kd_exclude_history=True, rce_kd_exclude_target=True,
                    rce_kd_weight=a.rce_weight, rce_kd_temperature=a.rce_temperature,
                    rce_kd_sampling_temperature=a.sampling_temperature, rce_kd_beta=a.beta)
        suffix = f"{a.dataset}_train_seed{a.teacher_seed}.pt"
        caches.update(teacher_topk_path=f"teacher_logits/{a.teacher}_top100_{suffix}",
                      teacher_trajectory_path=f"teacher_trajectories/{a.teacher}_trajectory4_{suffix}",
                      teacher_item_embedding_path=f"teacher_embeddings/{a.teacher}_item_embedding_{a.dataset}_seed{a.teacher_seed}.pt")
        if a.method == "dped":
            opts["prefix_distribution_temperature"] = a.prefix_temperature
            caches["teacher_unified_prefix_topk_path"] = (
                f"teacher_unified_prefix_logits/{a.teacher}_unified_prefix_top100_trajectory_{suffix}")
    opts.update(caches)
    paths = [f"dataset/{a.dataset}/{a.dataset}.{part}.inter" for part in ("train", "valid", "test")]
    return files, opts, paths + list(caches.values())


def main():
    a = parse()
    os.chdir(HERE)
    files, opts, inputs = plan(a)
    missing = [p for p in files + inputs if not Path(p).is_file()]
    print(json.dumps(dict(arguments=vars(a), configs=files, overrides=opts, missing=missing), indent=2))
    if a.dry_run:
        return
    if missing:
        raise SystemExit("Missing files listed above.")
    # Avoid a second, conflicting parse of this launcher's command line.
    sys.argv = sys.argv[:1]
    from recbole.config import Config
    from recbole.utils import init_seed, init_logger
    from recbole.data import create_dataset, data_preparation
    from recbole.trainer import Trainer
    from recbole.model.sequential_recommender.sasrec import SASRec
    from recbole.model.sequential_recommender.gru4rec import GRU4Rec
    from sasrecrcekd import SASRecRCEKD
    from sasrecrcedped import SASRecRCEDPED
    from gru4recrcekd import GRU4RecRCEKD
    from gru4recrcedped import GRU4RecRCEDPED
    classes = {"SASRec": dict(student=SASRec, rce=SASRecRCEKD, dped=SASRecRCEDPED),
               "GRU4Rec": dict(student=GRU4Rec, rce=GRU4RecRCEKD, dped=GRU4RecRCEDPED)}
    cls = classes[a.student][a.method]
    cfg = Config(model=cls, dataset=a.dataset, config_file_list=files, config_dict=opts)
    init_seed(cfg["seed"], cfg["reproducibility"])
    init_logger(cfg)
    print(cfg)
    dataset = create_dataset(cfg)
    train, valid, test = data_preparation(cfg, dataset)
    model = cls(cfg, train.dataset).to(cfg["device"])
    trainer = Trainer(cfg, model)
    _, best = trainer.fit(train, valid, saved=True, show_progress=cfg["show_progress"])
    result = trainer.evaluate(test, load_best_model=True, show_progress=cfg["show_progress"])
    print(json.dumps({"settings": vars(a), "best_valid": best, "test": result}, default=float))


if __name__ == "__main__":
    main()
