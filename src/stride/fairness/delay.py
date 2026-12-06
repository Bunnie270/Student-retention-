"""T14 detection delay disparity.

For students who eventually drop out: at which checkpoint were they first flagged, and how much
warning did that give? Compared by group.

Flags: at each checkpoint the top 10% / 20% of ALL at-risk students by predicted risk (the T12
capacity rule), from the out-of-fold predictions. Two flag sources:
  y_dropout     the model of "dropout by the end of this semester" (the DSS risk flag)
  y_dropout_h   the model of "dropout within two semesters" (an earlier warning)

Per dropout with exit semester e, over the checkpoints c = 1 .. 3e of the window:
  first          the first flagged checkpoint
  warning        checkpoints from the first flag to the exit, 3e - first + 1 (0 = never flagged)
  never_flagged  1 if no checkpoint was flagged
  delay          first, or 3e + 1 when never flagged

Cohorts (hard rule 3)
  real              dropouts who leave in semesters 1-2; flags of the real-layer models
  semi              dropouts who leave in semesters 3-6; flags of semesters 3-6 only
  semi_from_start   the same students, counted from semester 1 (real-layer flags for semesters
                    1-2, then the semi-layer flags). Both semi cohorts are method demonstration.

Group gaps = group minus reference. Later exits allow longer warnings, so each gap is also
given standardised by exit semester (gap within each exit semester, weighted by the number of
dropouts). Intervals: 95% bootstrap over the dropouts; the flags themselves are held fixed.

    python -m stride.fairness.delay

Outputs
  results/detection_delay_{real,semi}.csv        per group
  results/detection_delay_gaps_{real,semi}.csv   group minus reference
  results/detection_curve_{real,semi}.csv        share flagged by k checkpoints before exit (STRIDE)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from stride import RESULTS_DIR
from stride.data.loaders import REAL_SEMESTERS, load_dataset
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.fairness.groups import attribute_levels, load_config, student_groups

log = logging.getLogger(__name__)
MEASURES = ["warning", "never_flagged", "delay", "flagged_at_first"]
COHORTS = {"real": "real", "semi": "semi", "semi_from_start": "semi"}        # cohort -> output layer


def flag_table(pred: pd.DataFrame, models: list[str], capacity: list[float]) -> pd.DataFrame:
    """Risk flags of every row: one boolean column per (model, capacity), chosen over all students."""
    out = pred[A.KEYS + A.ID].copy()
    for _, g in pred.groupby(A.KEYS, sort=False):
        checkpoint = g["sem_in_programme"].to_numpy() * 10 + g["checkpoint"].map(A.CHECKPOINTS.index).to_numpy()
        for m in models:
            for share in capacity:
                out.loc[g.index, f"{m}_top{round(100 * share)}"] = M.flag_top(g[f"p_{m}"].to_numpy(), checkpoint, share)
    return out


def first_flags(flags: pd.DataFrame, column: str, exit_sem: pd.Series, start_sem: int) -> pd.DataFrame:
    """Per dropout: first, warning, never_flagged, delay, flagged_at_first, over the window from start_sem."""
    f = flags[flags["student_id"].isin(exit_sem.index) & (flags["sem_in_programme"] >= start_sem)]
    position = (f["sem_in_programme"] - start_sem) * 3 + f["checkpoint"].map(A.CHECKPOINTS.index) + 1
    first = position.where(f[column].astype(bool)).groupby(f["student_id"]).min()
    n = f.groupby("student_id").size()
    expected = (exit_sem - start_sem + 1) * 3
    if not n.reindex(exit_sem.index).eq(expected).all():
        raise ValueError("a dropout does not have every checkpoint of the window")
    out = pd.DataFrame({"exit_sem": exit_sem, "checkpoints": expected, "first": first.reindex(exit_sem.index)})
    out["never_flagged"] = out["first"].isna().astype(float)
    out["warning"] = (out["checkpoints"] - out["first"] + 1).fillna(0.0)
    out["delay"] = out["first"].fillna(out["checkpoints"] + 1)
    out["flagged_at_first"] = (out["first"] == 1).astype(float)
    return out


def standardised_gap(values: np.ndarray, in_group: np.ndarray, in_ref: np.ndarray, exit_sem: np.ndarray) -> float:
    """Mean gap within exit semesters, weighted by the dropouts of both groups in each."""
    total = weight = 0.0
    for e in np.unique(exit_sem):
        a, b = values[in_group & (exit_sem == e)], values[in_ref & (exit_sem == e)]
        if len(a) and len(b):
            total, weight = total + (a.mean() - b.mean()) * (len(a) + len(b)), weight + len(a) + len(b)
    return total / weight if weight else np.nan


def compare(d: pd.DataFrame, group: pd.Series, levels: list[str], boot: dict, min_events: int) -> tuple[list, list]:
    """Per-group means and gaps to the reference (first level), with bootstrap intervals."""
    code = pd.Categorical(group.reindex(d.index), categories=levels).codes
    exit_sem = d["exit_sem"].to_numpy()
    values = {m: d[m].to_numpy(dtype=float) for m in MEASURES}
    rng = np.random.default_rng(boot["seed"])
    samples = rng.integers(0, len(d), (boot["n"], len(d)))

    def stat(rows):
        c, e = code[rows], exit_sem[rows]
        out = []
        for i in range(len(levels)):
            out += [values[m][rows][c == i].mean() if (c == i).any() else np.nan for m in MEASURES]
        for i in range(1, len(levels)):
            for m in MEASURES:
                v = values[m][rows]
                raw = v[c == i].mean() - v[c == 0].mean() if (c == i).any() and (c == 0).any() else np.nan
                out += [raw, standardised_gap(v, c == i, c == 0, e)]
        return out

    point = np.array(stat(np.arange(len(d))))
    draws = np.array([stat(s) for s in samples])
    ok = np.isfinite(draws).any(axis=0)
    lo, hi = np.full(len(point), np.nan), np.full(len(point), np.nan)
    lo[ok], hi[ok] = np.nanpercentile(draws[:, ok], [2.5, 97.5], axis=0)
    counts = np.bincount(code[code >= 0], minlength=len(levels))
    per_group, gaps, j = [], [], 0
    for i, name in enumerate(levels):
        for m in MEASURES:
            per_group.append(dict(group=name, dropouts=int(counts[i]), enough_events=int(counts[i] >= min_events),
                                  measure=m, value=point[j], ci_lo=lo[j], ci_hi=hi[j]))
            j += 1
    for i, name in enumerate(levels[1:], start=1):
        enough = int(counts[i] >= min_events and counts[0] >= min_events)
        for m in MEASURES:
            for kind in ("raw", "standardised_by_exit_semester"):
                gaps.append(dict(group=name, reference=levels[0], dropouts=int(counts[i]), reference_dropouts=int(counts[0]),
                                 enough_events=enough, measure=m, gap=kind, value=point[j], ci_lo=lo[j], ci_hi=hi[j]))
                j += 1
    return per_group, gaps


def detection_curve(d: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Share of dropouts already flagged k checkpoints before they leave (k = 1 is the last checkpoint)."""
    rows = []
    for name, g in d.groupby(group.reindex(d.index)):
        for k in range(1, int(d["checkpoints"].max()) + 1):
            eligible = g[g["checkpoints"] >= k]                         # students who had a checkpoint that early
            if len(eligible):
                rows.append(dict(group=name, checkpoints_before_exit=k, dropouts=len(eligible),
                                 share_flagged=float((eligible["warning"] >= k).mean())))
    return pd.DataFrame(rows)


def run(pred: pd.DataFrame, outcomes: pd.DataFrame, groups: pd.DataFrame, cfg: dict):
    """(per-group table, gap table, detection curves) for every cohort, flag source, capacity and model."""
    flags = flag_table(pred, cfg["models"], cfg["capacity"])
    scored = set(pred["student_id"])
    dropouts = outcomes[(outcomes["status"] == "dropout") & outcomes["student_id"].isin(scored)].set_index("student_id")["exit_sem"]
    groups = groups.set_index("student_id")
    levels = {a["name"]: a["levels"] for a in cfg["attributes"]}
    tables, gap_tables, curves = [], [], []
    for cohort, layer in COHORTS.items():
        in_real = dropouts.isin(REAL_SEMESTERS)
        exit_sem = dropouts[in_real] if cohort == "real" else dropouts[~in_real]
        start = 3 if cohort == "semi" else 1
        for label in sorted(pred["label"].unique()):
            for fee_flags in ([1, 0] if cohort == "real" else [1]):
                # semi cohorts: the semi layer has fee flags only; semesters 1-2 then use the with-flags run
                f = flags[(flags["label"] == label) & (flags["fee_flags"] == fee_flags) & (flags["variant"] == "default")]
                for m in cfg["models"]:
                    for share in cfg["capacity"]:
                        top = round(100 * share)
                        d = first_flags(f, f"{m}_top{top}", exit_sem, start)
                        head = dict(layer=layer, cohort=cohort, flag_label=label, fee_flags=fee_flags, model=m, capacity=share)
                        everyone, _ = compare(d, pd.Series("all", index=d.index), ["all"], cfg["bootstrap"], cfg["min_events"])
                        tables += [{**head, "attribute": "all", **row} for row in everyone]
                        for attribute, names in levels.items():
                            per_group, gaps = compare(d, groups[attribute], names, cfg["bootstrap"], cfg["min_events"])
                            tables += [{**head, "attribute": attribute, **row} for row in per_group]
                            gap_tables += [{**head, "attribute": attribute, **row} for row in gaps]
                            if m == cfg["models"][0]:
                                curves.append(detection_curve(d, groups[attribute]).assign(**head, attribute=attribute))
    order = ["layer", "cohort", "flag_label", "fee_flags", "model", "capacity", "attribute"]
    curve = pd.concat(curves, ignore_index=True)
    return (pd.DataFrame(tables).round(5), pd.DataFrame(gap_tables).round(5),
            curve[order + [c for c in curve.columns if c not in order]].round(5))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    ds = load_dataset()
    table, gaps, curve = run(A.default_predictions(), ds.outcomes, student_groups(ds, cfg), cfg)
    for layer in ["real", "semi"]:
        table[table["layer"] == layer].to_csv(RESULTS_DIR / f"detection_delay_{layer}.csv", index=False)
        gaps[gaps["layer"] == layer].to_csv(RESULTS_DIR / f"detection_delay_gaps_{layer}.csv", index=False)
        curve[curve["layer"] == layer].to_csv(RESULTS_DIR / f"detection_curve_{layer}.csv", index=False)
    log.info("wrote %d group rows, %d gap rows, %d curve rows", len(table), len(gaps), len(curve))


if __name__ == "__main__":
    main()
