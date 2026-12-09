"""Refinement: the value of the earlier semesters, semester by semester ("progression").

The thesis argues that the patterns behind dropout establish over several semesters. This asks it
of the data directly: how much worse is a prediction in semester k when the model knows nothing
of the student's academic record before semester k?

  full                 the final STRIDE.
  no academic history  the same model retrained without the feature families that describe
                       earlier semesters (cumulative record, pass-mark persistence, recovery
                       history, momentum, own-baseline deviation) and with those entries of the
                       cumulative-state token set to zero. It still sees the entry profile, the
                       current semester's marks and events, and the non-academic features.
Same folds, seeds and settings. Reported per semester: AUROC and AUPRC of both and the paired
difference (no history minus full) with a 95% bootstrap interval over students. In semester 1
there is no history, so the two models should agree there (a check). Semesters 1-2 are the real
layer; semesters 3-6 are simulated and a method demonstration.

    python -m stride.models.progression train | evaluate | all

Output: results/progression_value.csv, results/figures/progression_value_{real,semi}.png
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR, ROOT
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.features.tokens import STATE_NAMES
from stride.models import train as T
from stride.models.encoder_value import paired_difference

log = logging.getLogger(__name__)
MODELS = ROOT / "artifacts" / "stride_progression"


def load_config(path=CONFIGS_DIR / "progression.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def without_history(base: dict, cfg: dict) -> dict:
    """The run settings of the model that knows nothing of earlier semesters' academic record."""
    current = set(cfg["keep_state"]) | {f"{n}_missing" for n in cfg["keep_state"]}
    return {**base, "name": f"{base['name']}__no_academic_history", "exclude_families": list(cfg["exclude_families"]),
            "drop_state": [n for n in STATE_NAMES if n not in current]}


def train(cfg: dict) -> None:
    stride_cfg = T.load_config()
    ws = T.Workspace()
    for name in cfg["runs"]:
        base = next(r for r in stride_cfg["runs"] if r["name"] == name)
        run = without_history(base, cfg)
        T.cross_validate(ws, run, stride_cfg, out_dir=MODELS / run["name"])


def evaluate(cfg: dict) -> pd.DataFrame:
    stride_cfg, rows = T.load_config(), []
    for name in cfg["runs"]:
        base = next(r for r in stride_cfg["runs"] if r["name"] == name)
        label = base.get("label", T.MAIN_LABEL)
        order = lambda t: t.sort_values(A.ID).reset_index(drop=True)
        full = order(T.collect_run(name, base["layer"], label=label))
        less = order(T.collect_run(f"{name}__no_academic_history", base["layer"], out_dir=MODELS / f"{name}__no_academic_history", label=label))
        assert (full[A.ID].to_numpy() == less[A.ID].to_numpy()).all() and (full["y"] == less["y"]).all()
        y, students = full["y"].to_numpy(), full["student_id"].to_numpy()
        for sem in sorted(full["sem_in_programme"].unique()):
            keep = (full["sem_in_programme"] == sem).to_numpy()
            if len(set(y[keep])) < 2:
                continue
            p_full, p_less = full["p"].to_numpy()[keep], less["p"].to_numpy()[keep]
            rows.append(dict(run=name, layer=base["layer"], label=A.MAIN_LABEL if label == T.MAIN_LABEL else label,
                             sem_in_programme=int(sem), n=int(keep.sum()), events=int(y[keep].sum()),
                             auroc_full=M.auroc(y[keep], p_full), auroc_no_history=M.auroc(y[keep], p_less),
                             auprc_full=M.auprc(y[keep], p_full), auprc_no_history=M.auprc(y[keep], p_less),
                             **paired_difference(students[keep], y[keep], p_full, p_less, cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])))
    return pd.DataFrame(rows).round(4)


def figure(table: pd.DataFrame, layer: str) -> None:
    """AUPRC per semester with and without the academic history (main label)."""
    from stride.eval.thesis import FIGURES, BLUE, ORANGE, canvas, finish, label_axes
    from stride.eval.accuracy import INK, SURFACE
    t = table[(table["layer"] == layer) & (table["label"] == A.MAIN_LABEL)].sort_values("sem_in_programme")
    if t.empty:
        return
    fig, (ax,) = canvas()
    for column, color, marker, name in (("auprc_full", BLUE, "o", "Full model"), ("auprc_no_history", ORANGE, "s", "Without the earlier semesters' record")):
        ax.plot(t["sem_in_programme"], t[column], color=color, marker=marker, lw=2, ms=6.5, mec=SURFACE, mew=1, label=name, zorder=3)
        for x, v in zip(t["sem_in_programme"], t[column]):
            ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 9 if column == "auprc_full" else -14), textcoords="offset points", ha="center",
                        color=INK, fontsize=8.5)
    ax.set_xticks(t["sem_in_programme"])
    ax.set_ylim(0, 1.05)
    ax.margins(x=0.15)
    label_axes(ax, "Semester", "AUPRC, dropout this semester")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower left")
    finish(fig, "What the earlier semesters add to the prediction", layer,
           "STRIDE, cross-validated, all checkpoints of the semester. Semester 1 has no earlier record: the two models agree there.",
           FIGURES / f"progression_value_{layer}.png")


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
        table.to_csv(RESULTS_DIR / "progression_value.csv", index=False)
        for layer in ("real", "semi"):
            figure(table, layer)
        pd.set_option("display.width", 250)
        log.info("\n%s", table.to_string(index=False))


if __name__ == "__main__":
    main()
