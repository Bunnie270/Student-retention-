"""A second score: the probability that a student fails the semester or leaves ("in need").

Why. The risk flag ranks students by their risk of LEAVING. Students who fail a semester and stay
are also students an adviser should see, and in later semesters many of them have a low risk of
leaving, so a watch list built on the leaving risk misses them (NOTES: "T14 revisited", "Watch
list by risk level"). This score is trained on the broader outcome.

Label y_need = 1 when the student leaves at the end of the semester or passes fewer than half of
the enrolled units (the project's failed-term rule, T5). It is an outcome of the current semester
and is used as a label only; the inputs are the same leak-safe features and event tokens as for
the leaving model. Same STRIDE settings, folds and seeds; one single-cause model per run.
Nothing about the leaving model changes. Results are cross-validated (the holdout has been used).

    python -m stride.models.need_score train | evaluate | all

Outputs
  results/need_cv_predictions.csv     out-of-fold need score per checkpoint row (5-seed average)
  results/need_score_accuracy.csv     ranking and calibration of the need score, next to the leaving risk
  results/need_score_watch.csv        watch lists by need-score level against the leaving-risk watch list
  results/need_score_gaps.csv         by group: failing stayers reached, students who pass and are listed
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR, ROOT
from stride.app import dss as D
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.fairness import groups as G
from stride.fairness import need as N
from stride.models import train as T

log = logging.getLogger(__name__)
MODELS = ROOT / "artifacts" / "stride_need"
LABEL = "y_need"
POSITIONS = {"seq1": "Seq1", "seq2": "Seq2", "exam": "the exam"}
FEATURE = "cur_not_passing_share"      # at the exam checkpoint this visible feature is the semester's pass/fail result


def load_config(path=CONFIGS_DIR / "need_score.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def add_label(table: pd.DataFrame, failed: pd.DataFrame) -> pd.DataFrame:
    """y_need per checkpoint row: leaves at the end of this semester, or fails it."""
    key = table.assign(student_id=table["student_id"].astype(str))[["student_id", "sem_in_programme"]]
    failed_term = key.merge(failed, on=["student_id", "sem_in_programme"], how="left")["failed_term"].fillna(0).to_numpy()
    return table.assign(**{LABEL: ((table["y_dropout"].to_numpy() == 1) | (failed_term == 1)).astype(int)})


def need_run(base: dict) -> dict:
    return {**base, "name": f"{base['name']}__need", "label": LABEL}


def train(cfg: dict) -> None:
    stride_cfg = T.load_config()
    ds = load_dataset()
    ws = T.Workspace(ds)
    ws.table = add_label(ws.table, N.failed_terms(ds.enrolments))
    for name in cfg["runs"]:
        run = need_run(next(r for r in stride_cfg["runs"] if r["name"] == name))
        T.cross_validate(ws, run, stride_cfg, out_dir=MODELS / run["name"])


def collect(cfg: dict) -> pd.DataFrame:
    stride_cfg, frames = T.load_config(), []
    for name in cfg["runs"]:
        base = next(r for r in stride_cfg["runs"] if r["name"] == name)
        one = T.collect_run(f"{name}__need", base["layer"], out_dir=MODELS / f"{name}__need", label=LABEL)
        frames.append(one.assign(run=name)[["run", "layer"] + A.ID + ["fold", "y", "p"]].rename(columns={"y": "y_need", "p": "need"}))
    return pd.concat(frames, ignore_index=True)


def joined(pred: pd.DataFrame, run: str, flags: pd.DataFrame, failed: pd.DataFrame) -> pd.DataFrame:
    """The frame of fairness.need (outcomes, leaving risk, flags) with the need score."""
    f = N.frame(flags, run, failed)
    one = pred[pred["run"] == run].assign(student_id=lambda t: t["student_id"].astype(str))
    out = f.merge(one[A.ID + ["need", "y_need"]], on=A.ID, validate="one_to_one")
    assert len(out) == len(f) and (out["y_need"] == (out["outcome"] != N.PASSED).astype(int)).all()
    return out


def accuracy(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    positions = [(f"after {name}", f[f["checkpoint"] == c]) for c, name in POSITIONS.items()]      # the label is computable from visible marks at the exam
    for scope, g in [("all", f)] + [(f"semester {k}", f[f["sem_in_programme"] == k]) for k in sorted(f["sem_in_programme"].unique())] + positions:
        y, stay = g["y_need"].to_numpy(), g[g["outcome"] != N.LEAVES]
        failed_among_stayers = (stay["outcome"] == N.FAILED).to_numpy().astype(int)
        row = dict(scope=scope, rows=len(g), in_need=int(y.sum()), failing_stayers=int(failed_among_stayers.sum()))
        for name, column in (("need_score", "need"), ("leaving_risk", "p")):
            row[f"auroc_need_{name}"], row[f"auprc_need_{name}"] = M.auroc(y, g[column].to_numpy()), M.auprc(y, g[column].to_numpy())
            row[f"auroc_failing_among_stayers_{name}"] = M.auroc(failed_among_stayers, stay[column].to_numpy())
        if FEATURE in g:                                                        # one visible input alone, rows where it exists
            has, has_stay = g[FEATURE].notna().to_numpy(), stay[FEATURE].notna().to_numpy()
            row["auroc_need_one_feature"] = M.auroc(y[has], g[FEATURE].to_numpy()[has])
            row["auroc_failing_among_stayers_one_feature"] = M.auroc(failed_among_stayers[has_stay], stay[FEATURE].to_numpy()[has_stay])
        row["ece_need_score"], row["mean_need_score"], row["observed_need"] = M.ece(y, g["need"].to_numpy(), 10), g["need"].mean(), y.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def lists(f: pd.DataFrame, cfg: dict, watch_risk: float) -> dict[str, np.ndarray]:
    """Candidate lists (risk flag + watch list), as 0/1 per row."""
    flag = f["flag10"].to_numpy() == 1
    out = {"risk flag only": flag, f"leaving risk at least {watch_risk:.0%}": flag | (f["p"].to_numpy() >= watch_risk),
           "fixed share: top 20% by leaving risk": f["flag20"].to_numpy() == 1}
    out.update({f"need score at least {level:.0%}": flag | (f["need"].to_numpy() >= level) for level in cfg["levels"]})
    return out


def watch_table(f: pd.DataFrame, cfg: dict, watch_risk: float) -> pd.DataFrame:
    rows = []
    for name, listed in lists(f, cfg, watch_risk).items():
        g = f.assign(listed=listed.astype(int))
        for scope, part in [("all", g)] + [(f"semester {k}", g[g["sem_in_programme"] == k]) for k in sorted(g["sem_in_programme"].unique())]:
            per = part.groupby(["student_id", "sem_in_programme"]).agg(outcome=("outcome", "first"), ever=("listed", "max"),
                                                                       at_seq1=("listed", "first"))
            early = part[part["checkpoint"] != "exam"]
            per["by_seq2"] = early.groupby(["student_id", "sem_in_programme"])["listed"].max().reindex(per.index).fillna(0)
            on = part[part["listed"] == 1]
            fine = lambda rows: (rows["outcome"] == N.PASSED).mean() if len(rows) else np.nan
            rows.append(dict(watch_list=name, scope=scope, in_need_share=(part["outcome"] != N.PASSED).mean(), listed_share=part["listed"].mean(),
                             failing_stayers_reached=per.loc[per["outcome"] == N.FAILED, "ever"].mean(),
                             failing_stayers_reached_at_seq1=per.loc[per["outcome"] == N.FAILED, "at_seq1"].mean(),
                             failing_stayers_reached_by_seq2=per.loc[per["outcome"] == N.FAILED, "by_seq2"].mean(),
                             leavers_reached=per.loc[per["outcome"] == N.LEAVES, "ever"].mean(),
                             leavers_reached_at_seq1=per.loc[per["outcome"] == N.LEAVES, "at_seq1"].mean(),
                             leavers_reached_by_seq2=per.loc[per["outcome"] == N.LEAVES, "by_seq2"].mean(),
                             listed_share_at_seq1=part.loc[part["checkpoint"] == "seq1", "listed"].mean(),
                             listed_who_were_fine_at_seq1=fine(on[on["checkpoint"] == "seq1"]),
                             listed_who_were_fine_by_seq2=fine(on[on["checkpoint"] != "exam"]),
                             listed_who_were_fine=(on["outcome"] == N.PASSED).mean() if len(on) else np.nan))
    return pd.DataFrame(rows)


def gap_rows(f: pd.DataFrame, cfg: dict, watch_risk: float, groups: pd.DataFrame, fair: dict) -> pd.DataFrame:
    """By group, for every candidate list: failing stayers reached and students who pass and are listed."""
    from stride.explain.disparity import gap_table
    rows = []
    for name, listed in lists(f, cfg, watch_risk).items():
        per = f.assign(listed=listed.astype(int)).groupby(["student_id", "sem_in_programme"]).agg(outcome=("outcome", "first"), ever=("listed", "max")).reset_index()
        students = per["student_id"].astype(str).to_numpy()
        member = groups.set_index("student_id").reindex(students)
        for outcome, measure in ((N.FAILED, "failing_stayers_reached"), (N.PASSED, "passing_students_listed")):
            keep = (per["outcome"] == outcome).to_numpy()
            for attribute in fair["attributes"]:
                level, (reference, *others) = member[attribute["name"]].to_numpy(), attribute["levels"]
                for group in others:
                    a, b = keep & (level == group), keep & (level == reference)
                    if a.any() and b.any():
                        g, r, gap, lo, hi = gap_table(per[["ever"]].to_numpy(dtype=float)[keep], students[keep], a[keep], b[keep],
                                                      cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])[0]
                        rows.append(dict(watch_list=name, measure=measure, attribute=attribute["name"], group=group, reference=reference,
                                         students=len(set(students[a])), reference_students=len(set(students[b])),
                                         enough=int(min(len(set(students[a])), len(set(students[b]))) >= 30),
                                         group_value=g, reference_value=r, gap=gap, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def evaluate(cfg: dict) -> None:
    pred = collect(cfg)
    pred.to_csv(RESULTS_DIR / "need_cv_predictions.csv", index=False, float_format="%.6f")
    ds, fair = load_dataset(), G.load_config()
    failed, groups = N.failed_terms(ds.enrolments), G.student_groups(ds, fair)
    flags = pd.read_csv(RESULTS_DIR / "flags_rows.csv", dtype={"student_id": str})
    watch_risk = D.load_config().get("watch_risk", 0.02)
    from stride.models.baselines import modelling_table
    feature = modelling_table(ds)[A.ID + [FEATURE]].assign(student_id=lambda t: t["student_id"].astype(str))
    out = {"accuracy": [], "watch": [], "gaps": []}
    for run in cfg["runs"]:
        f = joined(pred, run, flags, failed).merge(feature, on=A.ID, how="left", validate="one_to_one")
        for key, t in (("accuracy", accuracy(f)), ("watch", watch_table(f, cfg, watch_risk)), ("gaps", gap_rows(f, cfg, watch_risk, groups, fair))):
            t.insert(0, "run", run)
            t.insert(1, "layer", f["layer"].iloc[0])
            out[key].append(t)
    for key, tables in out.items():
        pd.concat(tables, ignore_index=True).round(4).to_csv(RESULTS_DIR / f"need_score_{key}.csv", index=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "evaluate", "all"])
    step = parser.parse_args().step
    cfg = load_config()
    if step in ("train", "all"):
        train(cfg)
    if step in ("evaluate", "all"):
        evaluate(cfg)


if __name__ == "__main__":
    main()
