"""T13 group fairness metrics per checkpoint.

Input: the out-of-fold predictions of the default runs (T12) and the audit attributes. The
audit attributes are joined here and nowhere else (hard rule 2).

For every run (layer, fee flags, label), scope (pooled, or one semester and checkpoint),
attribute and model:

  per group    n, events, base_rate, and with the top 10% / 20% of ALL students of each
               checkpoint flagged: flag_rate, recall, fnr (= 1 - recall); auroc; ece;
               calibration_gap (mean predicted risk - observed rate)
  gaps         group minus the reference group, for fnr, flag_rate, auroc and calibration_gap;
               abroca: the area between the two groups' ROC curves (0 = identical curves)

Intervals: 95% percentile bootstrap over students. ABROCA cannot be negative, so two groups
with identical models still show a positive value by chance, larger for small groups. The
columns null_mean and null_p95 give its distribution when group labels are shuffled among
students: an ABROCA below null_p95 is not distinguishable from noise.

Groups with fewer than `min_events` students who drop out in a scope are kept but marked
enough_events = 0. Counts: n and events are rows (a student has one row per checkpoint in the
pooled scope); students and event_students count each student once, and the rule uses those.

    python -m stride.fairness.groups

Outputs (hard rule 3: one file per layer; the semi layer is a method demonstration)
  results/fairness_groups_{real,semi}.csv   one row per run, scope, attribute, group, model, metric
  results/fairness_gaps_{real,semi}.csv     one row per run, scope, attribute, group, model, gap
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.metrics import roc_curve

from stride import CONFIGS_DIR, RESULTS_DIR
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.eval import metrics as M

log = logging.getLogger(__name__)
GRID = np.linspace(0.0, 1.0, 501)
GAP_OF = ["flag_rate", "fnr", "auroc", "calibration_gap"]


def load_config(path=CONFIGS_DIR / "fairness.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def student_groups(ds, cfg: dict) -> pd.DataFrame:
    """One row per student: the level of each attribute and of each intersection."""
    a = ds.audit
    out = pd.DataFrame({"student_id": a["student_id"].astype(str)})
    out["gender"] = np.where(a["gender_male"] == 1, "male", "female")
    out["international"] = np.where(a["international"] == 1, "international", "national")
    out["special_needs"] = np.where(a["special_needs"] == 1, "yes", "no")
    out["marital"] = np.where(a["marital_status_code"] == 1, "single", "other")
    for first, second in cfg["intersections"]:
        out[f"{first} x {second}"] = out[first] + " & " + out[second]
    return out


def attribute_levels(cfg: dict) -> dict[str, list[str]]:
    """Levels per attribute and intersection; the first level is the reference."""
    levels = {a["name"]: list(a["levels"]) for a in cfg["attributes"]}
    for first, second in cfg["intersections"]:
        levels[f"{first} x {second}"] = [f"{x} & {y}" for x in levels[first] for y in levels[second]]
    return levels


def abroca(y_a, p_a, y_b, p_b) -> float:
    """Area between the ROC curves of two groups. NaN if a group lacks one of the classes."""
    curves = []
    for y, p in ((y_a, p_a), (y_b, p_b)):
        if not 0 < np.sum(y) < len(y):
            return np.nan
        fpr, tpr, _ = roc_curve(y, p)
        curves.append(np.interp(GRID, fpr, tpr))
    return float(np.trapz(np.abs(curves[0] - curves[1]), GRID))


def group_metrics(y, p, flags: dict, ece_bins: int) -> dict:
    """Metrics of one group. flags: capacity share -> flagged rows of this group."""
    events = y.sum()
    out = dict(n=len(y), events=events, base_rate=y.mean() if len(y) else np.nan)
    for share, flagged in flags.items():
        k = round(100 * share)
        out[f"flag_rate_top{k}"] = flagged.mean() if len(y) else np.nan
        out[f"recall_top{k}"] = flagged[y == 1].mean() if events else np.nan
        out[f"fnr_top{k}"] = 1 - out[f"recall_top{k}"]
    out["auroc"] = M.auroc(y, p)
    out["ece"] = M.ece(y, p, ece_bins) if len(y) >= ece_bins else np.nan
    out["calibration_gap"] = (p.mean() - y.mean()) if len(y) else np.nan
    return out


def gap_metrics(group: dict, reference: dict, capacity) -> dict:
    out = {}
    for name in GAP_OF:
        keys = [f"{name}_top{round(100 * s)}" for s in capacity] if name in ("flag_rate", "fnr") else [name]
        for key in keys:
            out[f"d_{key}"] = group[key] - reference[key]
    return out


class Scope:
    """Arrays of one scope, and the statistic that is recomputed on every resample."""

    def __init__(self, frame: pd.DataFrame, groups: pd.DataFrame, levels: dict, cfg: dict):
        self.cfg, self.models = cfg, cfg["models"]
        self.y = frame["y"].to_numpy()
        self.p = [frame[f"p_{m}"].to_numpy() for m in self.models]
        self.checkpoint = frame["sem_in_programme"].to_numpy() * 10 + frame["checkpoint"].map(A.CHECKPOINTS.index).to_numpy()
        self.student, students = pd.factorize(frame["student_id"])
        self.n_students = len(students)
        order = np.argsort(self.student, kind="stable")
        start = np.searchsorted(self.student[order], np.arange(self.n_students + 1))
        self.rows_of = lambda sample: np.concatenate([order[start[s]:start[s + 1]] for s in sample])
        g = groups.set_index("student_id").loc[students]
        self.levels = {}
        self.codes = {}                                              # attribute -> level code per student
        self.students, self.event_students = {}, {}                  # (attribute, group) -> distinct students
        has_event = np.bincount(self.student, weights=self.y, minlength=self.n_students) > 0
        for attribute, names in levels.items():
            codes = pd.Categorical(g[attribute], categories=names).codes
            events = np.bincount(codes[has_event], minlength=len(names))
            for i, name in enumerate(names):
                self.students[attribute, name] = int((codes == i).sum())
                self.event_students[attribute, name] = int(events[i])
            keep = list(range(len(names)))
            if " x " in attribute:                                   # intersections: only cells with enough events
                keep = [i for i in keep if events[i] >= cfg["min_events"]]
                if len(keep) < 2:
                    continue
            self.levels[attribute] = [(i, names[i]) for i in keep]
            self.codes[attribute] = codes
        self.names: list[tuple] = []

    def stat(self, rows: np.ndarray, codes: dict | None = None, only_abroca: bool = False) -> np.ndarray:
        """All values of the scope as one vector; self.names holds (kind, attribute, group, model, metric)."""
        cfg, y, checkpoint, names, values = self.cfg, self.y[rows], self.checkpoint[rows], [], []
        codes = codes or self.codes
        for m, p_all in zip(self.models, self.p):
            p = p_all[rows]
            flags = {} if only_abroca else {s: M.flag_top(p, checkpoint, s) for s in cfg["capacity"]}
            for attribute, levels in self.levels.items():
                code = codes[attribute][self.student[rows]]
                members = {i: code == i for i, _ in levels}
                per_group = {} if only_abroca else {
                    i: group_metrics(y[members[i]], p[members[i]], {s: f[members[i]] for s, f in flags.items()}, cfg["ece_bins"])
                    for i, _ in levels}
                ref = levels[0][0]
                for i, name in levels:
                    if not only_abroca:
                        for metric, value in per_group[i].items():
                            names.append(("group", attribute, name, m, metric))
                            values.append(value)
                    if i != ref:
                        gaps = {} if only_abroca else gap_metrics(per_group[i], per_group[ref], cfg["capacity"])
                        gaps["abroca"] = abroca(y[members[i]], p[members[i]], y[members[ref]], p[members[ref]])
                        for metric, value in gaps.items():
                            names.append(("gap", attribute, name, m, metric))
                            values.append(value)
        self.names = names
        return np.array(values, dtype=float)


def evaluate_scope(task: dict, groups: pd.DataFrame, levels: dict, cfg: dict, seed) -> list[dict]:
    frame = task.pop("frame")
    scope = Scope(frame, groups, levels, cfg)
    boot_seed, perm_seed = seed.spawn(2)
    all_rows = np.arange(len(frame))
    point = scope.stat(all_rows)
    names = scope.names
    rng = np.random.default_rng(boot_seed)
    draws = np.array([scope.stat(scope.rows_of(rng.integers(0, scope.n_students, scope.n_students)))
                      for _ in range(cfg["bootstrap"]["n"])])
    usable = np.isfinite(draws).any(axis=0)
    lo, hi = np.full(len(point), np.nan), np.full(len(point), np.nan)
    lo[usable], hi[usable] = np.nanpercentile(draws[:, usable], [2.5, 97.5], axis=0)
    # ABROCA noise floor: shuffle the group labels among students
    rng = np.random.default_rng(perm_seed)
    null = []
    for _ in range(cfg["permutation"]["n"]):
        shuffled = {a: rng.permutation(c) for a, c in scope.codes.items()}
        null.append(scope.stat(all_rows, shuffled, only_abroca=True))
    abroca_names = scope.names
    null = np.array(null)
    null_of = {n[1:4]: (np.nanmean(null[:, j]), np.nanpercentile(null[:, j], 95)) if np.isfinite(null[:, j]).any()
               else (np.nan, np.nan) for j, n in enumerate(abroca_names)}
    events = {(n[1], n[2], n[3]): point[j] for j, n in enumerate(names) if n[0] == "group" and n[4] == "events"}
    size = {(n[1], n[2], n[3]): point[j] for j, n in enumerate(names) if n[0] == "group" and n[4] == "n"}
    reference = {a: lv[0][1] for a, lv in scope.levels.items()}
    rows = []
    for j, (kind, attribute, group, model, metric) in enumerate(names):
        if metric in ("n", "events"):
            continue
        key = (attribute, group, model)
        dropouts = scope.event_students[attribute, group]
        enough = dropouts >= cfg["min_events"] and (
            kind == "group" or scope.event_students[attribute, reference[attribute]] >= cfg["min_events"])
        row = {**task, "kind": kind, "attribute": attribute, "group": group, "reference": reference[attribute],
               "n": int(size[key]), "events": int(events[key]), "students": scope.students[attribute, group],
               "event_students": dropouts, "enough_events": int(enough), "model": model,
               "metric": metric, "value": point[j], "ci_lo": lo[j], "ci_hi": hi[j]}
        if metric == "abroca":
            row["null_mean"], row["null_p95"] = null_of[key]
        rows.append(row)
    return rows


def run(pred: pd.DataFrame, groups: pd.DataFrame, cfg: dict, n_jobs: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-group table, gap table) for every run and scope in `pred`."""
    tasks = [t for t in A.scope_tasks(pred) if t["scope"] != "checkpoint_type"]
    seeds = np.random.SeedSequence(cfg["bootstrap"]["seed"]).spawn(len(tasks))
    levels = attribute_levels(cfg)
    results = Parallel(n_jobs=n_jobs)(delayed(evaluate_scope)(t, groups, levels, cfg, s) for t, s in zip(tasks, seeds))
    table = pd.DataFrame([row for rows in results for row in rows]).round(5)
    per_group = table[table["kind"] == "group"].drop(columns=["kind", "reference", "null_mean", "null_p95"], errors="ignore")
    gaps = table[table["kind"] == "gap"].drop(columns="kind")
    return per_group.reset_index(drop=True), gaps.reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    pred = A.default_predictions()
    per_group, gaps = run(pred, student_groups(load_dataset(), cfg), cfg)
    for layer in ["real", "semi"]:
        per_group[per_group["layer"] == layer].to_csv(RESULTS_DIR / f"fairness_groups_{layer}.csv", index=False)
        gaps[gaps["layer"] == layer].to_csv(RESULTS_DIR / f"fairness_gaps_{layer}.csv", index=False)
    log.info("wrote %d group rows and %d gap rows", len(per_group), len(gaps))


if __name__ == "__main__":
    main()
