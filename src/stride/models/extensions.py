"""Experiment: two extensions of the additive head (see stride.models.head).

  current        shape functions for the current-term summary features (in the `recent` part)
  interactions   10 two-feature interaction terms, chosen on the training rows of each fold
  both

Each variant is trained like its base run; models go to artifacts/stride_extensions/, and the
base without either extension to artifacts/stride_before_extensions/. Outcome: `current` was
adopted (configs/stride.yaml: head.current_features). Reported
per variant, for all checkpoints and for the semester-1 exam: AUROC, AUPRC and recall with the
top 10% flagged, and the paired difference to the base model with a 95% bootstrap interval over
students. The comparison models are listed for reference.

    python -m stride.models.extensions train | evaluate | all

Output: results/head_extensions.csv
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR, ROOT
from stride.data.checkpoints import MAIN_CHECKPOINT
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.models import baselines as B
from stride.models import train as T

log = logging.getLogger(__name__)
MODELS = ROOT / "artifacts" / "stride_extensions"
BASE_MODELS = ROOT / "artifacts" / "stride_before_extensions"       # the model without either extension
METRICS = ["auroc", "auprc", "recall_top10"]


def load_config(path=CONFIGS_DIR / "extensions.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def variant_run(base: dict, variant: dict) -> dict:
    return {**base, "name": f"{base['name']}__{variant['name']}", **{k: v for k, v in variant.items() if k != "name"}}


def train(cfg: dict) -> None:
    stride_cfg = T.load_config()
    ws = T.Workspace()
    for base_name in cfg["bases"]:
        base = next(r for r in stride_cfg["runs"] if r["name"] == base_name)
        T.cross_validate(ws, {**base, "current_features": False}, stride_cfg, out_dir=BASE_MODELS / base_name)
        for variant in cfg["variants"]:
            run = variant_run(base, variant)
            T.cross_validate(ws, run, stride_cfg, out_dir=MODELS / run["name"])


def scores(y, p, group, capacity) -> np.ndarray:
    return np.array([M.auroc(y, p), M.auprc(y, p), M.recall_at_capacity(y, p, group, capacity)])


def evaluate(cfg: dict) -> pd.DataFrame:
    stride_cfg, boot = T.load_config(), cfg["bootstrap"]
    sem, ck = MAIN_CHECKPOINT
    rows = []
    for base_name in cfg["bases"]:
        base = next(r for r in stride_cfg["runs"] if r["name"] == base_name)
        label = base.get("label", T.MAIN_LABEL)
        frame = T.collect_run(base_name, base["layer"], out_dir=BASE_MODELS / base_name, label=label)[A.ID + ["y", "p"]].rename(
            columns={"p": "base"})
        names = ["base"]
        for variant in cfg["variants"]:
            name = variant_run(base, variant)["name"]
            p = T.collect_run(name, base["layer"], out_dir=MODELS / name, label=label)[A.ID + ["p"]]
            frame = frame.merge(p.rename(columns={"p": variant["name"]}), on=A.ID, validate="one_to_one")
            names.append(variant["name"])
        reference = pd.read_csv(RESULTS_DIR / "baseline_cv_predictions.csv")
        reference = reference[reference["run"] == B.run_name(base["layer"], base["fee_flags"], A.MAIN_LABEL if label == T.MAIN_LABEL else label)]
        frame = frame.merge(reference[A.ID + [f"p_{m}" for m in B.MODEL_NAMES]], on=A.ID, validate="one_to_one")
        names += [f"p_{m}" for m in B.MODEL_NAMES]
        group = (frame["sem_in_programme"] * 10 + frame["checkpoint"].map(A.CHECKPOINTS.index)).to_numpy()
        y = frame["y"].to_numpy()
        student, students = pd.factorize(frame["student_id"])
        order = np.argsort(student, kind="stable")
        start = np.searchsorted(student[order], np.arange(len(students) + 1))
        for scope, keep in (("all", np.ones(len(y), dtype=bool)),
                            (f"sem{sem}_{ck}", ((frame["sem_in_programme"] == sem) & (frame["checkpoint"] == ck)).to_numpy())):
            stat = lambda r: np.array([scores(y[r], frame[n].to_numpy()[r], group[r], cfg["capacity"]) for n in names])
            point = stat(np.flatnonzero(keep))
            rng = np.random.default_rng(boot["seed"])
            draws = []
            for _ in range(boot["n"]):
                sample = np.concatenate([order[start[s]:start[s + 1]] for s in rng.integers(0, len(students), len(students))])
                draws.append(stat(sample[keep[sample]]))
            draws = np.array(draws)
            for i, n in enumerate(names):
                row = dict(base=base_name, scope=scope, model=n.replace("p_", ""), n=int(keep.sum()), events=int(y[keep].sum()))
                for j, m in enumerate(METRICS):
                    lo, hi = np.nanpercentile(draws[:, i, j] - draws[:, 0, j], [2.5, 97.5])
                    row.update({m: point[i, j], f"d_{m}": point[i, j] - point[0, j], f"d_{m}_lo": lo, f"d_{m}_hi": hi})
                rows.append(row)
    return pd.DataFrame(rows).round(4)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "evaluate", "all"])
    step = parser.parse_args().step
    cfg = load_config()
    if step in ("train", "all"):
        train(cfg)
    if step in ("evaluate", "all"):
        table = evaluate(cfg)
        table.to_csv(RESULTS_DIR / "head_extensions.csv", index=False)
        pd.set_option("display.width", 250)
        log.info("\n%s", table.to_string(index=False))


if __name__ == "__main__":
    main()
