"""T3 checkpoint index and student-level splits.

One row per (student, semester k, checkpoint in {seq1, seq2, exam}) while the student is still
enrolled: the risk set of semester k is every student with exit_sem >= k.

Main label (discrete-time, horizon = end of this semester)
    event      what happens at the end of semester k:
               none | dropout | dropout_academic | dropout_admin | graduation
               ("dropout" is the single cause used in the real layer, semesters 1-2)
    event_code 0 none, 1 dropout (real layer), 2 dropout_academic, 3 dropout_admin, 4 graduation
    y_dropout  1 for any dropout cause, else 0
Secondary label (exit by the end of semester k + horizon, default 2)
    event_h / y_dropout_h, and observed_h = 0 when the window runs past the last observed
    semester with no exit seen (censored: the label is unknown, y_dropout_h is NaN).
Censoring: students with status "censored" have event "none" in every semester and leave the
data after their last observed semester (6).

Run as a script to write results/checkpoint_index.csv, results/splits.csv and
results/checkpoint_risk_sets.csv:
    python -m stride.data.checkpoints
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split

from stride import CONFIGS_DIR, RESULTS_DIR
from stride.data.loaders import (EXAM_DAY, LAST_SEMESTER, REAL_SEMESTERS, SEQ1_DAY, SEQ2_DAY,
                                 Dataset, load_dataset)

log = logging.getLogger(__name__)

CHECKPOINT_DAYS = {"seq1": SEQ1_DAY, "seq2": SEQ2_DAY, "exam": EXAM_DAY}
EVENT_CODES = {"none": 0, "dropout": 1, "dropout_academic": 2, "dropout_admin": 3, "graduation": 4}
DROPOUT_EVENTS = ["dropout", "dropout_academic", "dropout_admin"]
# The headline test checkpoint (hard rule 3): after semester 1.
MAIN_CHECKPOINT = (1, "exam")
HOLDOUT_FOLD = -1


def load_config(path=CONFIGS_DIR / "data.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def student_table(ds: Dataset) -> pd.DataFrame:
    """One row per student: timed outcome plus the sensitivity flags."""
    return ds.outcomes.drop(columns="layer").merge(
        ds.students[["student_id", "curricular_missing"]], on="student_id", validate="one_to_one")


def build_checkpoint_index(ds: Dataset, horizon: int = 2) -> pd.DataFrame:
    grid = pd.DataFrame(
        [(k, name, day, 3 * (k - 1) + i)
         for k in range(1, LAST_SEMESTER + 1) for i, (name, day) in enumerate(CHECKPOINT_DAYS.items())],
        columns=["sem_in_programme", "checkpoint", "day", "checkpoint_idx"])
    idx = student_table(ds).merge(grid, how="cross")
    idx = idx[idx["sem_in_programme"] <= idx["exit_sem"]].copy()          # risk set
    k, exit_sem = idx["sem_in_programme"], idx["exit_sem"]
    exit_event = idx["exit_reason"].where(idx["status"] != "censored", "none")

    idx["layer"] = np.where(k.isin(REAL_SEMESTERS), "real", "semi")
    idx["event"] = exit_event.where(exit_sem == k, "none")
    idx["event_h"] = exit_event.where(exit_sem <= k + horizon, "none")
    # unknown when nothing was seen and the window runs past the last observed semester
    idx["observed_h"] = ((idx["event_h"] != "none") | (k + horizon <= LAST_SEMESTER)).astype("int8")
    idx["event_code"] = idx["event"].map(EVENT_CODES).astype("int8")
    idx["y_dropout"] = idx["event"].isin(DROPOUT_EVENTS).astype("int8")
    idx["y_dropout_h"] = idx["event_h"].isin(DROPOUT_EVENTS).astype("float").where(idx["observed_h"] == 1)
    idx = idx.astype({"sem_in_programme": "int8", "day": "int16", "checkpoint_idx": "int8"})
    cols = ["student_id", "sem_in_programme", "checkpoint", "day", "checkpoint_idx", "layer",
            "event", "event_code", "y_dropout", "event_h", "y_dropout_h", "observed_h",
            "status", "exit_sem", "forced", "curricular_missing"]
    return idx[cols].sort_values(["student_id", "checkpoint_idx"]).reset_index(drop=True)


def make_splits(students: pd.DataFrame, seed: int, holdout_fraction: float, n_folds: int) -> pd.DataFrame:
    """One row per student: fold = -1 for the final holdout, else 0..n_folds-1.

    Stratified on the timed outcome: status, and for dropouts the exit semester.
    """
    s = students.sort_values("student_id").reset_index(drop=True)
    strata = s["status"].where(s["status"] != "dropout", "dropout_sem" + s["exit_sem"].astype(str))
    dev, _ = train_test_split(s.index, test_size=holdout_fraction, random_state=seed, stratify=strata)
    fold = pd.Series(HOLDOUT_FOLD, index=s.index, dtype="int8")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, val) in enumerate(skf.split(dev, strata.loc[dev])):
        fold.loc[dev[val]] = f
    return pd.DataFrame({"student_id": s["student_id"], "fold": fold,
                         "is_holdout": (fold == HOLDOUT_FOLD).astype("int8")})


def risk_set_table(index: pd.DataFrame) -> pd.DataFrame:
    """Per checkpoint: students at risk and the events at the end of that semester."""
    keys = ["layer", "sem_in_programme", "checkpoint", "day", "checkpoint_idx"]
    t = index.groupby(keys, sort=False).agg(
        n_at_risk=("student_id", "size"), n_dropout=("y_dropout", "sum"),
        n_dropout_h=("y_dropout_h", "sum"), n_observed_h=("observed_h", "sum")).reset_index()
    events = pd.crosstab(index["checkpoint_idx"], index["event"]).reindex(
        columns=list(EVENT_CODES), fill_value=0).add_prefix("n_event_")
    t = t.merge(events, left_on="checkpoint_idx", right_index=True)
    t["dropout_rate"] = (t["n_dropout"] / t["n_at_risk"]).round(4)
    t["n_dropout_h"] = t["n_dropout_h"].astype(int)
    return t.sort_values("checkpoint_idx").reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pd.set_option("display.width", 250)
    cfg = load_config()
    ds = load_dataset()
    index = build_checkpoint_index(ds, cfg["horizon_semesters"])
    splits = make_splits(student_table(ds), cfg["seed"], cfg["holdout_fraction"], cfg["n_folds"])
    risk = risk_set_table(index)
    RESULTS_DIR.mkdir(exist_ok=True)
    index.to_csv(RESULTS_DIR / "checkpoint_index.csv", index=False)
    splits.to_csv(RESULTS_DIR / "splits.csv", index=False)
    risk.to_csv(RESULTS_DIR / "checkpoint_risk_sets.csv", index=False)
    per_sem = risk[risk["checkpoint"] == "exam"].drop(columns=["checkpoint", "day", "checkpoint_idx"])
    log.info("Risk set and events per semester (same at all three checkpoints):\n%s",
             per_sem.to_string(index=False))
    by_fold = splits.merge(student_table(ds)).assign(dropout=lambda d: d["status"] == "dropout")
    log.info("Students per fold (-1 = holdout):\n%s", by_fold.groupby("fold")["dropout"].agg(
        n="size", n_dropout="sum", rate="mean").round(4).to_string())


if __name__ == "__main__":
    main()
