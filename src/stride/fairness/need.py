"""T14 revisited: flags judged against need, not only against leaving.

T14 looked at eventual dropouts only. But a student who fails a semester and stays is someone the
DSS should also bring to an adviser; scored against "did the student leave?" that flag counts as
a false alarm. Here every student-semester has one of three outcomes:

  leaves                     drops out at the end of the semester (the label of the model)
  stays, failed the semester passed fewer than half of the enrolled units (the project's own rule,
                             configs/features.yaml: failed_term_pass_rate) and did not leave
  stays, passed              neither

"In need" = leaves or failed the semester. The outcome of the semester is used here only to JUDGE
the flags; the flags themselves are the out-of-fold ones of T21 (risk flag: top 10% by STRIDE's
risk at the checkpoint; also top 20%; and the anomaly flag).

Reported
  summary    per checkpoint: how often each outcome is flagged, and what the flagged students are
             (share who leave, share in need, share who were fine);
  detection  per student-semester and outcome: flagged at Seq1, at any checkpoint of the semester,
             never, and the first checkpoint with a flag;
  gaps       by audit group, among struggling stayers (are they flagged equally?) and among
             stayers who passed (do they carry a flag equally often?), with 95% bootstrap
             intervals over students. Audit attributes are joined here only (hard rule 2).
Layers are separate runs (hard rule 3).

    python -m stride.fairness.need

Outputs: results/flags_vs_need_summary.csv, flags_vs_need_detection.csv, flags_vs_need_gaps.csv
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.explain import breakdown as X
from stride.explain.disparity import gap_table
from stride.fairness import groups as G

log = logging.getLogger(__name__)
LEAVES, FAILED, PASSED = "leaves", "stays, failed the semester", "stays, passed"
OUTCOMES = [LEAVES, FAILED, PASSED]
FLAGS = {"risk flag, top 10%": "flag10", "risk flag, top 20%": "flag20", "anomaly flag": "anomaly", "either flag (top 10%)": "either"}


def failed_terms(enrolments: pd.DataFrame) -> pd.DataFrame:
    """Per student and semester: 1 when fewer than half of the enrolled units were passed (as in T5)."""
    with open(CONFIGS_DIR / "features.yaml") as f:
        rate = yaml.safe_load(f)["failed_term_pass_rate"]
    term = enrolments.groupby(["student_id", "sem_in_programme"]).agg(n_units=("unit", "size"), n_passed=("passed", "sum")).reset_index()
    term["failed_term"] = (term["n_passed"] < rate * term["n_units"]).astype(int)
    return term.assign(student_id=term["student_id"].astype(str))[["student_id", "sem_in_programme", "failed_term"]]


def frame(flags: pd.DataFrame, run: str, failed: pd.DataFrame) -> pd.DataFrame:
    """Checkpoint rows of a run with the semester's outcome and the flags."""
    f = flags[flags["run"] == run].merge(failed, on=["student_id", "sem_in_programme"], how="left")
    f["failed_term"] = f["failed_term"].fillna(0).astype(int)                 # no enrolled units: nothing failed
    f["outcome"] = np.where(f["y"] == 1, LEAVES, np.where(f["failed_term"] == 1, FAILED, PASSED))
    f["time"] = (f["sem_in_programme"] - 1) * len(A.CHECKPOINTS) + f["checkpoint"].map(A.CHECKPOINTS.index)
    f["flag10"] = f["risk_flag"]
    f["flag20"] = M.flag_top(f["p"].to_numpy(), f["time"].to_numpy(), 0.20).astype(int)
    f["either"] = ((f["flag10"] == 1) | (f["anomaly"] == 1)).astype(int)
    return f.reset_index(drop=True)


def summary(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, g in [("all", f)] + [(c, f[f["checkpoint"] == c]) for c in A.CHECKPOINTS]:
        share = g["outcome"].value_counts(normalize=True)
        for name, column in FLAGS.items():
            flagged = g[g[column] == 1]
            row = dict(checkpoint=scope, flag=name, rows=len(g), flagged=len(flagged),
                       **{f"share_{o}": share.get(o, 0.0) for o in OUTCOMES},
                       **{f"flag_rate_{o}": g.loc[g["outcome"] == o, column].mean() for o in OUTCOMES},
                       **{f"flagged_who_{o}": (flagged["outcome"] == o).mean() if len(flagged) else np.nan for o in OUTCOMES})
            row["flagged_in_need"] = row[f"flagged_who_{LEAVES}"] + row[f"flagged_who_{FAILED}"]
            need = (g["outcome"] != PASSED).to_numpy().astype(int)             # how well the risk ranks each target
            row["auroc_for_leaving"] = M.auroc((g["outcome"] == LEAVES).to_numpy().astype(int), g["p"].to_numpy())
            row["auroc_for_need"] = M.auroc(need, g["p"].to_numpy())
            stayers = g[g["outcome"] != LEAVES]
            row["auroc_failed_among_stayers"] = M.auroc((stayers["outcome"] == FAILED).to_numpy().astype(int), stayers["p"].to_numpy())
            rows.append(row)
    return pd.DataFrame(rows)


def by_semester(f: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per student and semester: flagged at Seq1, at any checkpoint, first checkpoint with the flag."""
    order = f["checkpoint"].map(A.CHECKPOINTS.index) + 1
    g = f.assign(position=np.where(f[column] == 1, order, np.nan)).groupby(["student_id", "sem_in_programme"])
    out = g.agg(outcome=("outcome", "first"), ever=(column, "max"), first=("position", "min"), checkpoints=(column, "sum")).reset_index()
    seq1 = f[f["checkpoint"] == "seq1"].set_index(["student_id", "sem_in_programme"])[column]
    out["at_seq1"] = seq1.reindex(pd.MultiIndex.from_frame(out[["student_id", "sem_in_programme"]])).to_numpy()
    return out.assign(never=1 - out["ever"])


def detection(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, column in FLAGS.items():
        s = by_semester(f, column)
        for scope, g in [("all", s)] + [(f"semester {k}", s[s["sem_in_programme"] == k]) for k in sorted(s["sem_in_programme"].unique())]:
            for outcome, o in g.groupby("outcome"):
                rows.append(dict(flag=name, scope=scope, outcome=outcome, student_semesters=len(o), flagged_at_seq1=o["at_seq1"].mean(),
                                 flagged_in_semester=o["ever"].mean(), never_flagged=o["never"].mean(),
                                 first_flag_checkpoint=o["first"].mean(), checkpoints_flagged=o["checkpoints"].mean()))
    return pd.DataFrame(rows)


def gaps(f: pd.DataFrame, groups: pd.DataFrame, fair: dict, n: int, seed: int, min_students: int = 30) -> pd.DataFrame:
    rows = []
    for name, column in FLAGS.items():
        s = by_semester(f, column)
        students = s["student_id"].astype(str).to_numpy()
        member = groups.set_index("student_id").reindex(students)
        for outcome, measures in ((FAILED, ["ever", "at_seq1"]), (PASSED, ["ever"]), (LEAVES, ["ever"])):
            keep = (s["outcome"] == outcome).to_numpy()
            for attribute in fair["attributes"]:
                level, (reference, *others) = member[attribute["name"]].to_numpy(), attribute["levels"]
                for group in others:
                    a, b = keep & (level == group), keep & (level == reference)
                    if not a.any() or not b.any():
                        continue
                    values = s[measures].to_numpy(dtype=float)
                    table = gap_table(values[keep], students[keep], a[keep], b[keep], n, seed)
                    for measure, (g, r, gap, lo, hi) in zip(measures, table):
                        rows.append(dict(flag=name, outcome=outcome, measure={"ever": "flagged_in_semester", "at_seq1": "flagged_at_seq1"}[measure],
                                         attribute=attribute["name"], group=group, reference=reference,
                                         students=len(set(students[a])), reference_students=len(set(students[b])),
                                         enough=int(min(len(set(students[a])), len(set(students[b]))) >= min_students),
                                         group_value=g, reference_value=r, gap=gap, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


LEVELS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.10]                        # candidate risk levels for the watch list


def watch_levels(f: pd.DataFrame) -> pd.DataFrame:
    """A watch list by risk LEVEL instead of a fixed share: unflagged students whose predicted risk is at least the level.

    Per level and semester: how long the list gets (risk flag + watch list), how many failing stayers it reaches in the
    semester, and how many listed rows were students who were fine. For comparison: the fixed top 20%."""
    rows = []
    options = [(f"risk at least {level:.1%}", ((f["p"] >= level) | (f["flag10"] == 1)).astype(int)) for level in LEVELS]
    options += [("fixed share: top 20%", f["flag20"]), ("risk flag only: top 10%", f["flag10"])]
    for name, listed in options:
        g = f.assign(listed=listed.to_numpy())
        for scope, part in [("all", g)] + [(f"semester {k}", g[g["sem_in_programme"] == k]) for k in sorted(g["sem_in_programme"].unique())]:
            per = part.groupby(["student_id", "sem_in_programme"]).agg(outcome=("outcome", "first"), ever=("listed", "max"))
            on = part[part["listed"] == 1]
            rows.append(dict(watch_list=name, scope=scope, listed_share=part["listed"].mean(), in_need_share=(part["outcome"] != PASSED).mean(),
                             failing_stayers_reached=per.loc[per["outcome"] == FAILED, "ever"].mean(),
                             leavers_reached=per.loc[per["outcome"] == LEAVES, "ever"].mean(),
                             listed_who_were_fine=(on["outcome"] == PASSED).mean() if len(on) else np.nan))
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    fair, explain = G.load_config(), X.load_config()
    ds = load_dataset()
    groups, failed = G.student_groups(ds, fair), failed_terms(ds.enrolments)
    flags = pd.read_csv(RESULTS_DIR / "flags_rows.csv", dtype={"student_id": str})
    out = {"summary": [], "detection": [], "gaps": [], "watch_levels": []}
    for run in explain["flags"]["runs"]:
        f = frame(flags, run, failed)
        tables = {"summary": summary(f), "detection": detection(f), "gaps": gaps(f, groups, fair, 500, fair["bootstrap"]["seed"]),
                  "watch_levels": watch_levels(f)}
        for key, t in tables.items():
            t.insert(0, "run", run)
            t.insert(1, "layer", f["layer"].iloc[0])
            out[key].append(t)
        log.info("%s: %s", run, f.drop_duplicates(["student_id", "sem_in_programme"])["outcome"].value_counts().to_dict())
    for key, tables in out.items():
        pd.concat(tables, ignore_index=True).round(4).to_csv(RESULTS_DIR / f"flags_vs_need_{key}.csv", index=False)


if __name__ == "__main__":
    main()
