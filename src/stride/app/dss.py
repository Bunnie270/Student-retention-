"""T23 data behind the cohort, student and fairness views (no Streamlit code here).

Everything is read from files that the pipeline wrote, so that each number on screen can be
traced: results/flags_rows.csv (T21), results/explanation_parts.csv (T18), the per-feature
contributions in artifacts/explain/ (T18) and results/token_store.npz (T6).

Only the semi-synthetic layer is shown (semesters 3-6, simulated), with the out-of-fold
predictions of the development students. The outcome is never shown: an adviser would not know it.

Routing sends a flagged student to support, by where the predicted risk comes from:
  fee-related risk (the model's "admin" dropout cause)  -> financial aid
  academic risk                                         -> academic adviser
  an anomaly flag (a fall against the own record)       -> academic adviser
Disciplinary data is not an input of the routing rule, and no branch of it withholds support:
every flagged student is routed to at least one service.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR, ROOT
from stride.eval import accuracy as A
from stride.explain.disparity import SOURCES
from stride.features.visibility import ASSESSMENT_DAYS

ID = A.ID
FINANCIAL, ADVISER, BOTH, NONE = "Financial aid", "Academic adviser", "Financial aid and academic adviser", ""
PART_LABELS = {"static": "Entry profile", "history": "Academic history", "recent": "This semester so far",
               "momentum": "Recent change", "non_academic": "Fees and other non-academic", "residual": "Unexplained"}
MARKS = {"seq1_mark": "Seq1 mark", "seq2_mark": "Seq2 mark", "exam_mark": "Exam mark", "final_mark": "Final mark"}
EVENT_LABELS = {**MARKS, "seq1_absent": "Absent at Seq1", "seq2_absent": "Absent at Seq2", "exam_absent": "Absent at the exam",
                "fee_due": "Fee due", "payment_self": "Payment (student)", "payment_scholarship": "Payment (scholarship)",
                "sanction_minor": "Minor sanction", "sanction_major": "Major sanction", "late_registration": "Late registration",
                "scholarship_late": "Scholarship late", "academic_warning": "Academic warning"}


def load_config(path=CONFIGS_DIR / "app.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def route(risk_flag, anomaly, fee_share, cfg: dict, watch=None) -> np.ndarray:
    """Support service for each row; empty when the student has no flag and is not on the watch list.

    fee_share: fee-related share of the predicted dropout risk. Sanctions are not an argument.
    watch: on the watch list (the next students by the same score); routed like a risk flag."""
    risk_flag, anomaly, fee_share = (np.asarray(v) for v in (risk_flag, anomaly, fee_share))
    listed = (risk_flag == 1) | (np.asarray(watch) == 1 if watch is not None else False)
    by_source = np.where(fee_share >= cfg["financial_aid_from"], FINANCIAL,
                         np.where(fee_share <= cfg["adviser_up_to"], ADVISER, BOTH))
    return np.where(listed, by_source, np.where(anomaly == 1, ADVISER, NONE))


def load_rows(cfg: dict, results=RESULTS_DIR) -> pd.DataFrame:
    """One row per student and checkpoint of the shown run: risk by cause, flags, route."""
    flags = pd.read_csv(results / "flags_rows.csv", dtype={"student_id": str})
    flags = flags[flags["run"] == cfg["run"]]
    assert set(flags["layer"]) == {"semi"}, "the DSS views show the semi-synthetic layer only"
    parts = pd.read_csv(results / "explanation_parts.csv", dtype={"student_id": str},
                        usecols=["run", "cause", "hazard"] + ID)
    hazards = parts[parts["run"] == cfg["run"]].pivot(index=ID, columns="cause", values="hazard")
    rows = flags.merge(hazards.rename(columns={"dropout_academic": "risk_academic", "dropout_admin": "risk_fee"}).reset_index(),
                       on=ID, validate="one_to_one")
    total = rows["risk_fee"] + rows["risk_academic"]
    rows["fee_share"] = (rows["risk_fee"] / total.where(total > 0)).fillna(0.0)      # no risk at all: nothing fee-related
    # the reported risk is T10's seed-averaged `p`; the two causes split it in the proportion of the T18 breakdown
    rows["risk_fee"] = rows["p"] * rows["fee_share"]
    rows["risk_academic"] = rows["p"] - rows["risk_fee"]
    rows["time"] = (rows["sem_in_programme"] - 1) * len(A.CHECKPOINTS) + rows["checkpoint"].map(A.CHECKPOINTS.index)
    need = pd.read_csv(results / "need_cv_predictions.csv", dtype={"student_id": str})
    rows = rows.merge(need.loc[need["run"] == cfg["run"], ID + ["need"]], on=ID, validate="one_to_one")
    rows["watch"] = ((rows["need"] >= cfg["watch_level"]) & (rows["risk_flag"] == 0)).astype(int)   # likely to fail or leave, not flagged
    rows["route"] = route(rows["risk_flag"], rows["anomaly"], rows["fee_share"], cfg["routing"], rows["watch"])
    return rows.drop(columns=["y", "run", "layer"]).sort_values(["student_id", "time"]).reset_index(drop=True)


def cohort(rows: pd.DataFrame, sem: int, checkpoint: str) -> pd.DataFrame:
    """Students at one checkpoint, highest risk first, with rank and flags."""
    c = rows[(rows["sem_in_programme"] == sem) & (rows["checkpoint"] == checkpoint)].sort_values("p", ascending=False)
    c = c.assign(rank=np.arange(1, len(c) + 1))
    c["driver"] = np.where(c["fee_share"] >= 0.5, "Fees", "Grades")
    return c[["rank", "student_id", "p", "need", "risk_flag", "watch", "anomaly", "driver", "fee_share", "route"]].reset_index(drop=True)


def history(rows: pd.DataFrame, student: str) -> pd.DataFrame:
    """A student's risk and flags at every checkpoint seen, in time order."""
    h = rows[rows["student_id"] == student].copy()
    h["point"] = "S" + h["sem_in_programme"].astype(str) + " " + h["checkpoint"]
    return h[["point", "time", "sem_in_programme", "checkpoint", "p", "need", "risk_academic", "risk_fee", "risk_flag", "watch", "anomaly", "route"]]


def load_parts(cfg: dict, results=RESULTS_DIR) -> pd.DataFrame:
    """The T18 parts of the shown run, centred on the average row of each cause (relative to the average student)."""
    names = [p for members in SOURCES.values() for p in members] + ["residual"]
    parts = pd.read_csv(results / "explanation_parts.csv", dtype={"student_id": str},
                        usecols=["run", "cause", "explanation_incomplete", "residual_share"] + ID + names)
    parts = parts[parts["run"] == cfg["run"]].drop(columns="run")
    parts[names] = parts[names] - parts.groupby("cause")[names].transform("mean")
    return parts


def breakdown(parts: pd.DataFrame, student: str, sem: int, checkpoint: str) -> pd.DataFrame:
    """Long table: cause, part label, contribution (logit, relative to the average student)."""
    one = parts[(parts["student_id"] == student) & (parts["sem_in_programme"] == sem) & (parts["checkpoint"] == checkpoint)]
    long = one.melt(id_vars="cause", value_vars=list(PART_LABELS), var_name="part", value_name="contribution")
    long["part"] = long["part"].map(PART_LABELS)
    long["cause"] = long["cause"].map({"dropout_academic": "Academic risk", "dropout_admin": "Fee-related risk"})
    long["direction"] = np.where(long["contribution"] >= 0, "Raises risk", "Lowers risk")
    return long


def load_reasons(cfg: dict, directory=ROOT / "artifacts" / "explain"):
    """Per-feature contributions of the shown run (None when the artifact has not been produced)."""
    path = directory / f"{cfg['run']}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        features = z["features"].astype("float64")
        keys = pd.DataFrame(z["keys"], columns=ID).astype({"sem_in_programme": int})
        return dict(features=features - features.mean(axis=0, keepdims=True), names=[str(n) for n in z["feature_names"]],
                    causes=[str(c) for c in z["causes"]], index=pd.Series(np.arange(len(keys)), index=pd.MultiIndex.from_frame(keys)))


def top_reasons(reasons: dict, student: str, sem: int, checkpoint: str, n: int, descriptions: dict | None = None) -> pd.DataFrame:
    """The n features with the largest contribution to the total dropout logit shift (both dropout causes)."""
    i = reasons["index"].get((student, sem, checkpoint))
    if i is None:
        return pd.DataFrame(columns=["feature", "what it is", "academic risk", "fee-related risk"])
    k = [reasons["causes"].index(c) for c in ("dropout_academic", "dropout_admin")]
    values = reasons["features"][i][:, k]
    order = np.argsort(-np.abs(values).max(axis=1))[:n]
    return pd.DataFrame({"feature": [reasons["names"][j] for j in order],
                         "what it is": [(descriptions or {}).get(reasons["names"][j], "") for j in order],
                         "academic risk": values[order, 0].round(2), "fee-related risk": values[order, 1].round(2)})


def load_events(results=RESULTS_DIR) -> dict:
    with np.load(results / "token_store.npz", allow_pickle=False) as z:
        index = pd.Series(np.arange(len(z["student_id"])),
                          index=pd.MultiIndex.from_arrays([z["student_id"].astype(str), z["sem_in_programme"].astype(int)]))
        return dict(type=z["type"], time=z["time"], value=z["value"], unit=z["unit"], names=[str(t) for t in z["token_types"]], index=index)


def recent_events(events: dict, student: str, sem: int, checkpoint: str) -> pd.DataFrame:
    """Events of the current semester dated up to the checkpoint day (hard rule 1), latest first."""
    i = events["index"].get((student, sem))
    if i is None:
        return pd.DataFrame(columns=["day", "event", "unit", "value"])
    visible = (events["type"][i] != 0) & (events["time"][i] <= ASSESSMENT_DAYS[checkpoint])
    names = [events["names"][t] for t in events["type"][i][visible]]
    value = events["value"][i][visible].astype(float)
    shown = [f"{20 * v:.1f} / 20" if n in MARKS else (f"{100 * v:.0f}% of the fee" if n.startswith("payment") else "")
             for n, v in zip(names, value)]
    unit = events["unit"][i][visible]
    out = pd.DataFrame({"day": events["time"][i][visible].astype(int), "event": [EVENT_LABELS.get(n, n) for n in names],
                        "unit": [f"unit {u}" if u > 0 else "" for u in unit], "value": shown})
    return out.sort_values(["day", "unit"], ascending=[False, True]).reset_index(drop=True)


# ------------------------------------------------------------------------------- fairness tab
NEED_TABLE = "Who the lists reach at the first assessment (Seq1), judged against need"
NEED_TABLE_SEMESTER = "Who the lists reach over the whole semester, judged against need"
AUDIT_NOTES = {
    NEED_TABLE: "In need = leaves, or fails the semester and stays. This is the early warning: the lists as they stand after the first "
                "assessment of a semester. The watch list is students without the risk flag whose need score is at least "
                "the level in `configs/app.yaml`. Source: `results/need_score_watch.csv`.",
    NEED_TABLE_SEMESTER: "A student counts as reached if listed at any checkpoint of the semester, including after the exam, when the "
                         "semester's pass or fail result can already be computed from the visible marks. Read the table above as the "
                         "early-warning result and this one as the upper bound."}


def audit(results=RESULTS_DIR) -> dict[str, pd.DataFrame]:
    """The latest audit tables for the fairness tab, STRIDE, gender (male minus female) unless stated.

    Each table keeps the layer: semesters 1-2 are the real layer, semesters 3-6 a method demonstration."""
    out = {}
    gaps = pd.concat([pd.read_csv(results / f"fairness_gaps_{layer}.csv") for layer in ("real", "semi")])
    g = gaps[(gaps["variant"] == "default") & (gaps["model"] == "stride") & (gaps["label"] == "y_dropout")
             & (gaps["fee_flags"] == 1) & (gaps["attribute"] == "gender") & (gaps["checkpoint"] == "exam")
             & gaps["metric"].isin(["d_auroc", "d_flag_rate_top10", "d_fnr_top10", "d_calibration_gap"])]
    names = {"d_auroc": "AUROC", "d_flag_rate_top10": "Flag rate (top 10%)", "d_fnr_top10": "Missed dropouts (top 10%)",
             "d_calibration_gap": "Predicted minus observed"}
    out["Group gaps at the exam checkpoint"] = g.assign(measure=g["metric"].map(names))[
        ["layer", "sem_in_programme", "measure", "value", "ci_lo", "ci_hi", "enough_events"]]
    delay = pd.concat([pd.read_csv(results / f"detection_delay_gaps_{layer}.csv") for layer in ("real", "semi")])
    d = delay[(delay["model"] == "stride") & (delay["capacity"] == 0.1) & (delay["fee_flags"] == 1) & (delay["attribute"] == "gender")
              & (delay["flag_label"] == "y_dropout") & (delay["gap"] == "standardised_by_exit_semester")
              & delay["measure"].isin(["warning", "never_flagged"])]
    out["Detection delay (checkpoints of warning; standardised by exit semester)"] = d[
        ["layer", "cohort", "measure", "value", "ci_lo", "ci_hi", "enough_events"]]
    e = pd.read_csv(results / "explanation_disparity.csv")
    e = e[(e["label"] == "y_dropout") & (e["scope"] == "pooled") & (e["attribute"] == "gender") & e["run"].isin(["real_flags", "semi_flags"])
          & e["measure"].isin(["share_static_centred", "logit_static", "logit_grades"])]
    out["Where the risk comes from (static = entry profile)"] = e[["layer", "cause", "measure", "group_mean", "reference_mean", "gap", "ci_lo", "ci_hi"]]
    f = pd.read_csv(results / "flags_gaps.csv")
    f = f[(f["attribute"] == "gender") & f["run"].isin(["real_flags", "semi_flags"])
          & f["measure"].isin(["anomaly_raised", "recovered", "became_risk", "risk_change_at_recovery"])]
    out["Anomaly flags"] = f[["layer", "measure", "group_value", "reference_value", "gap", "ci_lo", "ci_hi", "enough"]]
    r = pd.read_csv(results / "recourse_gaps.csv")
    r = r[r["horizon"] == "next"] if "horizon" in r.columns else r
    r = r[(r["attribute"] == "gender") & r["run"].isin(["real_flags", "semi_flags"]) & r["measure"].isin(["recourse_exists", "feasible"])]
    out["Recourse"] = r[["layer", "measure", "group_value", "reference_value", "gap", "ci_lo", "ci_hi", "enough"]]
    if (results / "flags_vs_need_detection.csv").exists():                    # T14 revisited
        level = f"need score at least {load_config()['watch_level']:.0%}"
        n = pd.read_csv(results / "need_score_watch.csv")
        n = n[n["run"].isin(["real_flags", "semi_flags"]) & n["watch_list"].isin(["risk flag only", level])]
        n = n.assign(watch_list=n["watch_list"].replace({level: f"risk flag + watch list ({level})"}))
        n = n.assign(watch_list=n["watch_list"].replace({f"risk flag + watch list ({level})": "risk flag + watch list"}))
        names = ["in need", "listed", "failing stayers reached", "leavers reached", "listed who pass"]
        head = ["layer", "scope", "watch_list"]
        first = ["in_need_share", "listed_share_at_seq1", "failing_stayers_reached_at_seq1", "leavers_reached_at_seq1", "listed_who_were_fine_at_seq1"]
        whole = ["in_need_share", "listed_share", "failing_stayers_reached", "leavers_reached", "listed_who_were_fine"]
        if set(first) <= set(n.columns):                                       # the early-warning figures come first
            out[NEED_TABLE] = n[head + first].rename(columns=dict(zip(first, names)))
        out[NEED_TABLE_SEMESTER] = n[head + whole].rename(columns=dict(zip(whole, names)))
    layers = {"real": "real (semesters 1-2)", "semi": "semi-synthetic (demonstration)"}
    return {name: table.assign(layer=table["layer"].map(layers)).reset_index(drop=True) for name, table in out.items()}


# ------------------------------------------------------------------------------- model comparison page
COMPARED = {"auroc": "AUROC", "auprc": "AUPRC", "recall_top10": "Caught in top 10%", "recall_top20": "Caught in top 20%",
            "ece": "Calibration error"}
MODEL_NAMES = {"stride": "STRIDE", "logreg": "Logistic regression", "ebm": "EBM", "catboost": "CatBoost"}


def model_comparison(results=RESULTS_DIR) -> dict[str, pd.DataFrame]:
    """STRIDE next to the comparison models, with fee flags: cross-validation and the one-time holdout test.

    One table per layer, label, scope and source; cells are "value [95% interval]"."""
    scopes = [("real", "y_dropout", True, "Real layer, semester 1 after the exam (headline), dropout this semester"),
              ("real", "y_dropout", False, "Real layer, all checkpoints of semesters 1-2, dropout this semester"),
              ("real", "y_dropout_h", False, "Real layer, all checkpoints, dropout within two semesters"),
              ("semi", "y_dropout", False, "Semi-synthetic layer (method demonstration), all checkpoints, dropout this semester")]
    out = {}
    for layer, label, headline, title in scopes:
        for source, file in (("cross-validation", f"accuracy_{layer}.csv"), ("holdout students, tested once", f"accuracy_holdout_{layer}.csv")):
            if not (results / file).exists():
                continue
            a = pd.read_csv(results / file)
            a = a[a["variant"].isin(["default", "holdout"]) & (a["fee_flags"] == 1) & (a["label"] == label) & a["metric"].isin(list(COMPARED))]
            a = a[(a["scope"] == "checkpoint") & (a["sem_in_programme"] == 1) & (a["checkpoint"] == "exam")] if headline else a[a["scope"] == "pooled"]
            if a.empty:
                continue
            a = a.assign(cell=[f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in zip(a["value"], a["ci_lo"], a["ci_hi"])])
            wide = a.pivot(index="model", columns="metric", values="cell").reindex(list(MODEL_NAMES))[list(COMPARED)]
            wide = wide.rename(index=MODEL_NAMES, columns=COMPARED).rename_axis("Model").reset_index()
            out[f"{title}: {source} ({int(a['n'].iloc[0]):,} rows, {int(a['events'].iloc[0]):,} dropouts)"] = wide
    return out
