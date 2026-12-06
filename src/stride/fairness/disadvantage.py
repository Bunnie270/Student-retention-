"""T15 cumulative disadvantage test.

Question: at equal current-term performance, does one group get a higher predicted risk than
the reference group, and does that gap widen over the semesters?

At each checkpoint the students are put in strata, and the gap is the average over strata of
(mean of the group - mean of the reference group), weighted by the students in the stratum:

  none                      one stratum: the plain gap
  current_term              bands of the mean mark so far this semester (`cur_avg`); students
                            with no mark yet form their own band
  current_term_and_history  bands of `cur_avg` crossed with bands of the past average (`cum_cgpa`)

The same gap is computed for the predicted risk of every model and for the observed dropout
rate ("observed"). "<model>_minus_observed" is their difference: a positive value means the
model raises the group's risk by more than the group's dropout rate differs.

Per semester the gaps of the three checkpoints are averaged (weighted by students). The trend
is the least-squares slope of the semester gaps over the semesters of a layer (hard rule 3:
real = semesters 1-2, semi = semesters 3-6, method demonstration). A positive trend for a
positive gap means the gap widens. 95% bootstrap intervals over students; the strata are fixed.

Note: the students still enrolled change from semester to semester, so a trend mixes what the
model does with who is left.

    python -m stride.fairness.disadvantage

Outputs: results/cumulative_disadvantage_{real,semi}.csv
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from stride import RESULTS_DIR
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.fairness.groups import load_config, student_groups
from stride.models import baselines as B

log = logging.getLogger(__name__)
ADJUSTMENTS = ["none", "current_term", "current_term_and_history"]


def bands(values: pd.Series, by: pd.Series, n: int) -> np.ndarray:
    """Quantile band of each value within its checkpoint, 1..n; 0 for a missing value."""
    rank = values.groupby(by).rank(method="first")
    count = values.groupby(by).transform("count")
    return np.where(values.isna(), 0, np.ceil(rank * n / count.clip(lower=1))).astype(int)


def strata(frame: pd.DataFrame, cfg: dict) -> dict[str, np.ndarray]:
    """Stratum number of each row, per adjustment. Rows of different checkpoints never share one."""
    ck = frame["sem_in_programme"] * 10 + frame["checkpoint"].map(A.CHECKPOINTS.index)
    d = cfg["disadvantage"]
    current = bands(frame["cur_avg"], ck, d["current_bins"])
    joint = bands(frame["cur_avg"], ck, d["joint_bins"]) * (d["joint_bins"] + 1) + bands(frame["cum_cgpa"], ck, d["joint_bins"])
    return {"none": np.zeros(len(frame), dtype=int), "current_term": current, "current_term_and_history": joint}


def stratified_gap(value: np.ndarray, weight: np.ndarray, cell: np.ndarray, in_group: np.ndarray,
                   n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Per cell: weighted (group mean - reference mean) and the weight of the cell (0 if a group is absent).

    cell: index of each row's (unit, stratum); in_group: 1 = group, 0 = reference.
    """
    index = cell * 2 + in_group
    w = np.bincount(index, weights=weight, minlength=2 * n_cells).reshape(n_cells, 2)
    s = np.bincount(index, weights=weight * value, minlength=2 * n_cells).reshape(n_cells, 2)
    both = (w > 0).all(axis=1)
    mean = np.divide(s, w, out=np.zeros_like(s), where=w > 0)
    return np.where(both, mean[:, 1] - mean[:, 0], 0.0), np.where(both, w.sum(axis=1), 0.0)


class Run:
    """One run (layer, fee flags, label) and one attribute level against its reference."""

    def __init__(self, frame: pd.DataFrame, in_group: np.ndarray, cfg: dict):
        keep = in_group >= 0
        self.frame, self.in_group = frame[keep].reset_index(drop=True), in_group[keep]
        self.student, students = pd.factorize(self.frame["student_id"])
        self.n_students = len(students)
        self.semesters = np.sort(self.frame["sem_in_programme"].unique())
        self.sem_index = np.searchsorted(self.semesters, self.frame["sem_in_programme"].to_numpy())
        self.values = {m: self.frame[f"p_{m}"].to_numpy() for m in cfg["models"]}
        self.values["observed"] = self.frame["y"].to_numpy(dtype=float)
        self.cells = {}
        for name, stratum in strata(self.frame, cfg).items():
            ck = self.frame["checkpoint"].map(A.CHECKPOINTS.index).to_numpy()
            key = (self.sem_index * 3 + ck) * (stratum.max() + 1) + stratum
            code, uniques = pd.factorize(key)
            self.cells[name] = (code, len(uniques), pd.Series(self.sem_index).groupby(code).first().to_numpy())

    def stat(self, student_weight: np.ndarray) -> np.ndarray:
        """[adjustment, source, semesters + 1]: the gap per semester and the trend (last entry)."""
        w = student_weight[self.student]
        out = np.full((len(ADJUSTMENTS), len(self.values), len(self.semesters) + 1), np.nan)
        for a, name in enumerate(ADJUSTMENTS):
            cell, n_cells, cell_sem = self.cells[name]
            for v, value in enumerate(self.values.values()):
                gap, weight = stratified_gap(value, w, cell, self.in_group, n_cells)
                total = np.bincount(cell_sem, weights=weight, minlength=len(self.semesters))
                per_sem = np.divide(np.bincount(cell_sem, weights=weight * gap, minlength=len(self.semesters)), total,
                                    out=np.full(len(self.semesters), np.nan), where=total > 0)
                out[a, v, :-1] = per_sem
                if np.isfinite(per_sem).all() and len(per_sem) > 1:
                    out[a, v, -1] = np.polyfit(self.semesters, per_sem, 1)[0]
        return out


def evaluate(frame: pd.DataFrame, group: pd.Series, levels: list[str], cfg: dict, seed) -> list[dict]:
    """Rows of the output table for one run and one attribute."""
    rows = []
    codes = pd.Categorical(group.reindex(frame["student_id"]).to_numpy(), categories=levels).codes
    for i, name in enumerate(levels[1:], start=1):
        in_group = np.where(codes == i, 1, np.where(codes == 0, 0, -1))
        run = Run(frame, in_group, cfg)
        point = run.stat(np.ones(run.n_students))
        rng = np.random.default_rng(seed)
        draws = np.array([run.stat(np.bincount(rng.integers(0, run.n_students, run.n_students), minlength=run.n_students)
                                   .astype(float)) for _ in range(cfg["bootstrap"]["n"])])
        sources = list(run.values)
        observed = sources.index("observed")
        per_student = pd.Series(run.in_group).groupby(run.student).first()
        counts = dict(students=int((per_student == 1).sum()), reference_students=int((per_student == 0).sum()))
        counts["enough_students"] = int(min(counts["students"], counts["reference_students"]) >= cfg["disadvantage"]["min_students"])
        for a, adjustment in enumerate(ADJUSTMENTS):
            for v, source in enumerate(sources):
                series = [(source, point[a, v], draws[:, a, v])]
                if source != "observed":
                    series.append((f"{source}_minus_observed", point[a, v] - point[a, observed], draws[:, a, v] - draws[:, a, observed]))
                for label, p, d in series:
                    for j in range(len(run.semesters) + 1):
                        trend = j == len(run.semesters)
                        ok = np.isfinite(d[:, j])
                        lo, hi = np.percentile(d[ok, j], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
                        rows.append(dict(group=name, reference=levels[0], **counts, adjustment=adjustment, source=label,
                                         measure="trend_per_semester" if trend else "gap",
                                         sem_in_programme=0 if trend else int(run.semesters[j]),
                                         value=p[j], ci_lo=lo, ci_hi=hi))
    return rows


def run_all(pred: pd.DataFrame, groups: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    groups = groups.set_index("student_id")
    out = []
    seeds = iter(np.random.SeedSequence(cfg["bootstrap"]["seed"]).spawn(1000))
    for key, frame in pred.groupby(A.KEYS, sort=False):
        for attribute in cfg["attributes"]:
            rows = evaluate(frame.reset_index(drop=True), groups[attribute["name"]], attribute["levels"], cfg, next(seeds))
            out += [{**dict(zip(A.KEYS, key)), "attribute": attribute["name"], **row} for row in rows]
        log.info("%s done", key)
    return pd.DataFrame(out).round(5)


def predictions_with_marks() -> pd.DataFrame:
    """Default out-of-fold predictions joined with the two stratification features."""
    table = B.modelling_table()[A.ID + ["cur_avg", "cum_cgpa"]]
    pred = A.default_predictions().merge(table, on=A.ID, how="left", validate="many_to_one")
    assert len(pred) == 143064
    return pred


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    table = run_all(predictions_with_marks(), student_groups(load_dataset(), cfg), cfg)
    for layer in ["real", "semi"]:
        table[table["layer"] == layer].to_csv(RESULTS_DIR / f"cumulative_disadvantage_{layer}.csv", index=False)
    log.info("wrote %d rows", len(table))


if __name__ == "__main__":
    main()
