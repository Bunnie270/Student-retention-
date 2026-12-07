"""T21 two-flag logic: a risk flag and an anomaly flag.

Risk flag     the student's predicted risk (STRIDE, dropout this semester) is in the top
              `capacity` share of the students at that checkpoint (as in T12-T14).
Anomaly flag  a sharp fall against the student's OWN past record while the risk flag is off:
                dev_own_baseline_z <= -z_raise   (so-far mark against own past mean, in own sd)
                or dev_absent_share_change >= absent_raise.
              It stays on until a later checkpoint shows recovery (z >= -z_recover and the absent
              change below absent_recover): it then decays. If the risk flag comes on, the
              anomaly has become a risk flag.
The own baseline needs a completed semester, so anomaly flags exist from semester 2: three
checkpoints in the real layer, and semesters 3-6 in the semi layer (method demonstration).
Thresholds are fixed in configs/explain.yaml (set from the feature distributions, before any
outcome was looked at).

An episode is one anomaly from the checkpoint it is raised to its end:
  became_risk   the risk flag came on           recovered  the flag decayed
  left          the student left unflagged      open       still on at the last checkpoint seen
"Is recovery credited equally?": among episodes, how often the flag decays, and by how much the
predicted risk falls when it does, by audit group (audit attributes are joined here only).

    python -m stride.explain.flags

Outputs
  results/flags_rows.csv       one row per checkpoint row: risk, both flags, state (for the DSS)
  results/flags_summary.csv    per run and semester: share of rows and dropout rate by state
  results/flags_groups.csv     episode outcomes overall and by group, with 95% intervals
  results/flags_gaps.csv       group minus reference, with 95% bootstrap intervals over students
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from stride import RESULTS_DIR
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.explain import breakdown as X
from stride.explain.checks import cluster_ci
from stride.explain.disparity import gap_table
from stride.fairness import groups as G
from stride.models.baselines import modelling_table

log = logging.getLogger(__name__)
FEATURES = ["dev_own_baseline_z", "dev_absent_share_change", "cur_avg"]
OUTCOMES = ["became_risk", "recovered", "left", "open"]


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def add_flags(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """frame: the rows of ONE run (student_id, sem_in_programme, checkpoint, p, y and FEATURES).

    Adds time, risk_flag, deviation, anomaly (flag on), anomaly_new, decayed and state
    (none / anomaly / risk)."""
    f = frame.copy()
    f["time"] = (f["sem_in_programme"] - 1) * len(A.CHECKPOINTS) + f["checkpoint"].map(A.CHECKPOINTS.index)
    f = f.sort_values(["student_id", "time"]).reset_index(drop=True)
    f["risk_flag"] = M.flag_top(f["p"].to_numpy(), f["time"].to_numpy(), cfg["capacity"]).astype(int)
    z, absent = f["dev_own_baseline_z"].to_numpy(), f["dev_absent_share_change"].to_numpy()
    deviation = (z <= -cfg["z_raise"]) | (absent >= cfg["absent_raise"])            # NaN compares False
    recovery = (z >= -cfg["z_recover"]) & ~(absent >= cfg["absent_recover"])
    student, risk = f["student_id"].to_numpy(), f["risk_flag"].to_numpy()
    anomaly, new, decayed = (np.zeros(len(f), dtype=int) for _ in range(3))
    on = False
    for i in range(len(f)):
        if i == 0 or student[i] != student[i - 1]:
            on = False
        if risk[i]:
            on = False
        elif deviation[i]:
            new[i], on = int(not on), True
        elif on and recovery[i]:
            decayed[i], on = 1, False
        anomaly[i] = int(on)
    f["deviation"], f["anomaly"], f["anomaly_new"], f["decayed"] = deviation.astype(int), anomaly, new, decayed
    f["state"] = np.where(f["risk_flag"] == 1, "risk", np.where(f["anomaly"] == 1, "anomaly", "none"))
    return f


def episodes(f: pd.DataFrame) -> pd.DataFrame:
    """One row per anomaly episode of a flagged frame (see add_flags)."""
    rows = []
    for student, g in f.groupby("student_id", sort=False):
        g = g.reset_index(drop=True)
        for start in np.flatnonzero(g["anomaly_new"].to_numpy()):
            after = g.iloc[start + 1:]
            end = after[(after["anomaly"] == 0)].head(1)                     # first checkpoint with the flag off
            if len(end) == 0:
                last = g.iloc[-1]
                outcome, stop = ("left" if last["y"] == 1 else "open"), last
            else:
                stop = end.iloc[0]
                outcome = "became_risk" if stop["risk_flag"] == 1 else "recovered"
            first = g.iloc[start]
            later = g.iloc[start:]
            rows.append(dict(student_id=student, sem_in_programme=int(first["sem_in_programme"]), checkpoint=first["checkpoint"],
                             outcome=outcome, checkpoints=int(stop["time"] - first["time"]),
                             risk_next=float(after["risk_flag"].iloc[0]) if len(after) else np.nan,
                             dropout_later=int(later["y"].max()),
                             risk_change=logit(stop["p"]) - logit(first["p"]),
                             mark_change=stop["cur_avg"] - first["cur_avg"],
                             z_start=first["dev_own_baseline_z"]))
    return pd.DataFrame(rows)


def summary(f: pd.DataFrame) -> pd.DataFrame:
    """Share of rows and dropout rate (this semester) by state; what the next checkpoint shows."""
    f = f.copy()
    nxt = f.groupby("student_id")["risk_flag"].shift(-1)
    f["risk_next"] = nxt
    rows = []
    for scope, sem, g in [("all", 0, f[f["dev_own_baseline_z"].notna()])] + \
            [("semester", int(s), g) for s, g in f.groupby("sem_in_programme")]:
        for state, s in g.groupby("state"):
            rows.append(dict(scope=scope, sem_in_programme=sem, state=state, rows=len(s), share=len(s) / len(g),
                             students=s["student_id"].nunique(), dropout_rate=s["y"].mean(),
                             risk_flag_next=s["risk_next"].mean(), mean_risk=s["p"].mean()))
    return pd.DataFrame(rows)


def episode_measures(e: pd.DataFrame) -> pd.DataFrame:
    """Per episode: outcome indicators and, for recovered episodes, the credit given."""
    out = pd.DataFrame({o: (e["outcome"] == o).astype(float) for o in OUTCOMES})
    out["risk_next"] = e["risk_next"].to_numpy()
    out["dropout_later"] = e["dropout_later"].astype(float).to_numpy()
    recovered = (e["outcome"] == "recovered").to_numpy()
    out["checkpoints_to_recovery"] = np.where(recovered, e["checkpoints"], np.nan)
    out["risk_change_at_recovery"] = np.where(recovered, e["risk_change"], np.nan)      # logit; negative = credited
    out["mark_change_at_recovery"] = np.where(recovered, e["mark_change"], np.nan)
    return out


def group_tables(f: pd.DataFrame, e: pd.DataFrame, groups: pd.DataFrame, fair: dict, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Episode outcomes and the rate at which anomalies are raised, overall and by group; gaps to the reference."""
    boot = cfg["bootstrap"]
    eligible = f[(f["risk_flag"] == 0) & f["dev_own_baseline_z"].notna()]              # rows that could raise one
    sets = {"episode": (episode_measures(e), e["student_id"].astype(str).to_numpy()),
            "row": (pd.DataFrame({"anomaly_raised": eligible["anomaly_new"].astype(float).to_numpy(),
                                  "anomaly_on": eligible["anomaly"].astype(float).to_numpy()}),
                    eligible["student_id"].astype(str).to_numpy())}
    by_student = groups.set_index("student_id")
    values, gaps = [], []

    def describe(attribute, group, unit, table, students, keep):
        for measure in table.columns:
            v = table[measure].to_numpy()[keep]
            ok = ~np.isnan(v)
            lo, hi = cluster_ci(v, students[keep], boot["n"], boot["seed"]) if ok.any() else (np.nan, np.nan)
            values.append(dict(attribute=attribute, group=group, unit=unit, measure=measure, n=int(ok.sum()),
                               students=len(set(students[keep][ok])), value=np.nanmean(v) if ok.any() else np.nan,
                               ci_lo=lo, ci_hi=hi))

    for unit, (table, students) in sets.items():
        describe("all", "all", unit, table, students, np.ones(len(table), dtype=bool))
        for attribute in fair["attributes"]:
            name, (reference, *others) = attribute["name"], attribute["levels"]
            level = by_student[name].reindex(students).to_numpy()
            for group in [reference] + others:
                describe(name, group, unit, table, students, level == group)
            for group in others:
                for measure in table.columns:
                    v = table[measure].to_numpy()
                    ok = ~np.isnan(v)
                    a, b = ok & (level == group), ok & (level == reference)
                    row = dict(attribute=name, group=group, reference=reference, unit=unit, measure=measure,
                               n=int(a.sum()), reference_n=int(b.sum()),
                               enough=int(min(a.sum(), b.sum()) >= cfg["min_episodes"]))
                    if a.any() and b.any():
                        g, r, gap, lo, hi = gap_table(v[ok, None], students[ok], a[ok], b[ok], boot["n"], boot["seed"])[0]
                        row.update(group_value=g, reference_value=r, gap=gap, ci_lo=lo, ci_hi=hi)
                    gaps.append(row)
    return pd.DataFrame(values), pd.DataFrame(gaps)


def run_frame(pred: pd.DataFrame, table: pd.DataFrame, run: str) -> pd.DataFrame:
    """Out-of-fold STRIDE predictions of a run with the own-baseline features of the same rows."""
    one = pred.loc[pred["run"] == run, A.ID + ["layer", "p", "y"]]
    out = one.merge(table[A.ID + FEATURES], on=A.ID, how="left", validate="one_to_one")
    assert len(out) == len(one)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    full, fair = X.load_config(), G.load_config()
    cfg = {**full["flags"], "capacity": full["capacity"]}
    ds = load_dataset()
    groups, table = G.student_groups(ds, fair), modelling_table(ds)
    table["student_id"] = table["student_id"].astype(str)
    pred = pd.read_csv(RESULTS_DIR / "stride_cv_predictions.csv", dtype={"student_id": str})
    out = {"rows": [], "summary": [], "groups": [], "gaps": []}
    for run in cfg["runs"]:
        f = add_flags(run_frame(pred, table, run), cfg)
        e = episodes(f)
        values, gaps = group_tables(f, e, groups, fair, cfg)
        layer = f["layer"].iloc[0]
        keep = A.ID + ["p", "y", "dev_own_baseline_z", "dev_absent_share_change", "risk_flag", "anomaly", "anomaly_new", "decayed", "state"]
        for key, t in (("rows", f[keep]), ("summary", summary(f)), ("groups", values), ("gaps", gaps)):
            t = t.copy()
            t.insert(0, "run", run)
            t.insert(1, "layer", layer)
            out[key].append(t)
        log.info("%s: %d episodes of %d students; outcomes %s", run, len(e), e["student_id"].nunique(),
                 e["outcome"].value_counts().to_dict())
    for key, tables in out.items():
        pd.concat(tables, ignore_index=True).round(4).to_csv(RESULTS_DIR / f"flags_{key}.csv", index=False)


if __name__ == "__main__":
    main()
