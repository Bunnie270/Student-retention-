"""Refinement: the value of the earlier semesters, semester by semester ("progression").

The thesis argues that the patterns behind dropout establish over several semesters. This asks it
of the data directly: how much worse is a prediction in semester k when the model knows nothing
of the student's academic record before semester k?

For each semester k >= 2 two models are trained on the rows of THAT semester only:
  full        every feature of the final STRIDE;
  no history  without the feature families that describe earlier semesters (cumulative record,
              pass-mark persistence, recovery history, momentum, own-baseline deviation) and with
              those entries of the cumulative-state token set to zero. It still sees the entry
              profile, the current semester's marks and events and the non-academic features. The
              change from Seq1 to Seq2 within the current semester is present information and stays.
Same folds, seeds and settings. Reported per semester and checkpoint: AUROC and AUPRC of both and
the paired difference (no history minus full) with a 95% bootstrap interval over students. After
Seq1 the least is known of the current semester, so the earlier record should count most there.

Why one model per semester. A first design removed the history from the single model fitted
across semesters. It failed its own check: in semester 1, where every removed feature is constant
or missing, the reduced model was still worse (AUPRC -0.07). Removing features changes how a
shared model fits the remaining ones in every semester, so that design mixes information with
model flexibility. Per-semester models share nothing across semesters.
Semesters 1-2 are the real layer (so semester 2 is the only real test); semesters 3-6 are
simulated and a method demonstration.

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
            "keep_features": list(cfg["keep_features"]), "drop_state": [n for n in STATE_NAMES if n not in current]}


def semester_runs(base: dict, sem: int, cfg: dict) -> dict[str, dict]:
    """The two models of one semester: trained on that semester's rows only, with and without the earlier record."""
    only = {"exclude_students": f"not_sem{sem}"}                       # Workspace keeps rows where this column is 0
    return {"full": {**base, **only, "name": f"{base['name']}__sem{sem}_full"},
            "no_history": {**without_history(base, cfg), **only, "name": f"{base['name']}__sem{sem}_no_history"}}


def semesters(ws_table: pd.DataFrame, layer: str) -> list[int]:
    return [int(s) for s in sorted(ws_table.loc[ws_table["layer"] == layer, "sem_in_programme"].unique()) if s > 1]


def workspace() -> T.Workspace:
    ws = T.Workspace()
    for sem in sorted(ws.table["sem_in_programme"].unique()):
        ws.table[f"not_sem{sem}"] = (ws.table["sem_in_programme"] != sem).astype(int)
    return ws


def train(cfg: dict) -> None:
    stride_cfg, ws = T.load_config(), workspace()
    for name in cfg["runs"]:
        base = next(r for r in stride_cfg["runs"] if r["name"] == name)
        for sem in semesters(ws.table, base["layer"]):
            for run in semester_runs(base, sem, cfg).values():
                T.cross_validate(ws, run, stride_cfg, out_dir=MODELS / run["name"])


def evaluate(cfg: dict) -> pd.DataFrame:
    stride_cfg, rows = T.load_config(), []
    table = pd.read_csv(RESULTS_DIR / "stride_cv_predictions.csv", usecols=["layer", "sem_in_programme"]).drop_duplicates()
    for name in cfg["runs"]:
        base = next(r for r in stride_cfg["runs"] if r["name"] == name)
        label = base.get("label", T.MAIN_LABEL)
        order = lambda t: t.sort_values(A.ID).reset_index(drop=True)
        for sem in semesters(table, base["layer"]):
            runs = semester_runs(base, sem, cfg)
            full, less = (order(T.collect_run(runs[k]["name"], base["layer"], out_dir=MODELS / runs[k]["name"], label=label))
                          for k in ("full", "no_history"))
            assert (full[A.ID].to_numpy() == less[A.ID].to_numpy()).all() and (full["y"] == less["y"]).all()
            assert set(full["sem_in_programme"]) == {sem}
            y, students = full["y"].to_numpy(), full["student_id"].to_numpy()
            for checkpoint in ["all"] + A.CHECKPOINTS:
                keep = ((full["checkpoint"] == checkpoint) | (checkpoint == "all")).to_numpy()
                if len(set(y[keep])) < 2:
                    continue
                p_full, p_less = full["p"].to_numpy()[keep], less["p"].to_numpy()[keep]
                rows.append(dict(run=name, layer=base["layer"], label=A.MAIN_LABEL if label == T.MAIN_LABEL else label,
                                 sem_in_programme=sem, checkpoint=checkpoint, n=int(keep.sum()), events=int(y[keep].sum()),
                                 auroc_full=M.auroc(y[keep], p_full), auroc_no_history=M.auroc(y[keep], p_less),
                                 auprc_full=M.auprc(y[keep], p_full), auprc_no_history=M.auprc(y[keep], p_less),
                                 **paired_difference(students[keep], y[keep], p_full, p_less, cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])))
    return pd.DataFrame(rows).round(4)


def figure(table: pd.DataFrame, layer: str) -> None:
    """AUPRC per semester with and without the academic history (main label)."""
    from stride.eval.thesis import FIGURES, BLUE, ORANGE, canvas, finish, label_axes
    from stride.eval.accuracy import INK, SURFACE
    t = table[(table["layer"] == layer) & (table["label"] == A.MAIN_LABEL) & (table["checkpoint"] == "seq1")].sort_values("sem_in_programme")
    if t["sem_in_programme"].nunique() < 2:                              # one semester is a number, not a chart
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
    label_axes(ax, "Semester", "AUPRC after Seq1, dropout this semester")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower left")
    finish(fig, "What the earlier semesters add to the prediction", layer,
           "STRIDE trained per semester, cross-validated; first checkpoint of each semester (after Seq1), when least is known of it.",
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
