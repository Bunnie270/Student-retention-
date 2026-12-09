"""Scoring of uploaded student files with the trained STRIDE models (no retraining).

An upload is a set of CSV files in the same layout as the project data:

  students     required   one row per student: student_id and the entry attributes
  enrolments   required   one row per student, semester and course unit: seq1, seq2, exam marks
                          (out of 20; empty = absent), and final_mark for finished semesters
  terms        optional   units_credited per student and semester
  fees, payments, discipline, admin
               optional   dated events of semesters 3-6

Files are recognised by their columns, not their names. Audit attributes (gender, nationality,
special needs, marital status) and outcome files are never used: they are ignored if uploaded
(hard rule 2).

Scoring is "as of" one checkpoint (semester k; seq1, seq2 or exam). The upload goes through
the same visibility layer as training (hard rule 1), so anything in the files dated after the
checkpoint cannot influence a score.

Models: the cross-validation models of T10 (5 seeds x 5 folds), averaged. Semesters 1-2 use the
real-layer models; semesters 3-6 use the models trained on simulated semesters (method
demonstration, hard rule 3). If the two fee flags are not in the upload, the models trained
without them are used.
"""
from __future__ import annotations

import functools
import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from stride import RESULTS_DIR
from stride.data import loaders as L
from stride.features.build import build_features
from stride.features.tokens import TokenDataset, build_token_store, load_config as load_token_config
from stride.features.visibility import ASSESSMENT_DAYS, KEY_COLUMNS
from stride.models import train as T
from stride.models.head import PARTS, Stride, hazards

STATIC_COLUMNS = [c for c in L.STUDENT_DTYPES if c not in ("student_id", "curricular_missing", *L.REAL_FEE_FLAGS)]
ENROLMENT_REQUIRED = ["student_id", "sem_in_programme", "unit", "seq1", "seq2", "exam"]
MARKS = ["seq1", "seq2", "exam", "final_mark"]
ALLOWED = {"payments": ("source", {"self", "scholarship"}), "discipline": ("severity", {"minor", "major"}),
           "admin": ("event_type", {"late_registration", "scholarship_late", "academic_warning"})}
# a column that identifies each table, and the columns it must have
SIGNATURE = {"enrolments": "unit", "fees": "amount_due", "payments": "amount", "discipline": "severity",
             "admin": "event_type", "terms": "units_credited", "students": "course"}
REQUIRED = {"students": ["student_id"], "enrolments": ENROLMENT_REQUIRED, "terms": ["student_id", "sem_in_programme", "units_credited"],
            **{name: list(dtypes) for name, dtypes in L.EVENT_TABLES.items()}}
IGNORED = {"gender_male": "audit attributes", "nationality_code": "audit attributes", "status": "outcomes",
           "outcome": "outcomes", "conduct_rate": "conduct audit"}
TEMPLATES = {"students": ["student_id", *STATIC_COLUMNS, *L.REAL_FEE_FLAGS],
             "enrolments": [*ENROLMENT_REQUIRED, "final_mark", "passed", "exam_sittings"],
             "terms": REQUIRED["terms"], **{name: list(dtypes) for name, dtypes in L.EVENT_TABLES.items()}}
PART_LABELS = {"static": "Entry profile", "history": "Academic history", "recent": "This semester's marks and events",
               "momentum": "Recent change", "non_academic": "Fees, sanctions and admin", "interaction": "Combinations of factors",
               "residual": "Unexplained remainder"}


@dataclass
class Message:
    level: str        # "error" (scoring is blocked), "warning" or "info"
    table: str
    text: str


def identify_table(columns) -> str | None:
    """Which table a CSV is, from its column names. None = not recognised; 'ignored: ...' = never used."""
    names = {L.STUDENT_RENAME.get(c, c) for c in columns}
    for column, what in IGNORED.items():
        if column in names:
            return f"ignored: {what}"
    for table, column in SIGNATURE.items():
        if column in names:
            return table
    return None


def read_upload(files: dict[str, bytes]) -> tuple[dict[str, pd.DataFrame], list[Message]]:
    """Parse the uploaded files (name -> content) into tables keyed by table name."""
    tables, messages = {}, []
    for name, content in files.items():
        try:
            frame = pd.read_csv(io.BytesIO(content))
        except Exception as error:                                   # not a readable CSV
            messages.append(Message("error", name, f"could not be read as CSV ({error})"))
            continue
        frame = frame.rename(columns=L.STUDENT_RENAME)
        table = identify_table(frame.columns)
        if table is None:
            messages.append(Message("error", name, "not recognised: its columns match none of the expected files"))
        elif table.startswith("ignored"):
            messages.append(Message("info", name, f"contains {table.split(': ')[1]}; not used for scoring"))
        elif table in tables:
            messages.append(Message("error", name, f"a second {table} file; upload one file per table"))
        else:
            tables[table] = frame
            messages.append(Message("info", name, f"recognised as {table} ({len(frame):,} rows)"))
    return tables, messages


def validate(tables: dict[str, pd.DataFrame]) -> list[Message]:
    """Problems that block scoring (errors) and things the user should know (warnings)."""
    out = []
    error = lambda table, text: out.append(Message("error", table, text))
    warn = lambda table, text: out.append(Message("warning", table, text))
    for table in ["students", "enrolments"]:
        if table not in tables:
            error(table, "this file is required and was not uploaded")
    for table, frame in tables.items():
        missing = [c for c in REQUIRED[table] if c not in frame.columns]
        if missing:
            error(table, f"missing columns: {', '.join(missing)}")
    if any(m.level == "error" for m in out):
        return out

    students, en = tables["students"], tables["enrolments"]
    if students["student_id"].isna().any() or students["student_id"].astype(str).duplicated().any():
        error("students", "student_id must be present and unique")
    ids = set(students["student_id"].astype(str))
    absent = [c for c in STATIC_COLUMNS if c not in students.columns]
    if absent:
        warn("students", f"columns not provided, treated as unknown: {', '.join(absent)}")
    for c in [c for c in STATIC_COLUMNS + L.REAL_FEE_FLAGS if c in students.columns]:
        if pd.to_numeric(students[c], errors="coerce").isna().sum() > students[c].isna().sum():
            error("students", f"{c} must be numeric")
    if not has_fee_flags(students):
        warn("students", "fee flags (debtor, tuition_fees_up_to_date) not complete: the models trained without them are used")

    for table, frame in tables.items():
        if table == "students":
            continue
        unknown = set(frame["student_id"].astype(str)) - ids
        if unknown:
            error(table, f"{len(unknown)} student_id values are not in the students file (e.g. {sorted(unknown)[0]})")
        sem = pd.to_numeric(frame["sem_in_programme"], errors="coerce")
        if sem.isna().any() or not sem.between(1, L.LAST_SEMESTER).all() or (sem % 1 != 0).any():
            error(table, "sem_in_programme must be a whole number from 1 to 6")
        elif table in L.EVENT_TABLES and sem.isin(L.REAL_SEMESTERS).any():
            warn(table, "rows of semesters 1-2 are ignored: the models use dated events from semester 3 on")
        for c in [c for c in ("day", "due_day") if c in frame.columns]:
            day = pd.to_numeric(frame[c], errors="coerce")
            if day.isna().any() or not day.between(0, L.RESULTS_DAY).all():
                error(table, f"{c} must be a day of the semester, 0 to {L.RESULTS_DAY}")
        if table in ALLOWED:
            column, allowed = ALLOWED[table]
            bad = set(frame[column].dropna().astype(str)) - allowed
            if bad or frame[column].isna().any():
                error(table, f"{column} must be one of {', '.join(sorted(allowed))}")
        for c in [c for c in ("amount", "amount_due") if c in frame.columns]:
            amount = pd.to_numeric(frame[c], errors="coerce")
            if amount.isna().any() or (amount < 0).any():
                error(table, f"{c} must be a number, zero or more")

    for c in [c for c in MARKS if c in en.columns]:
        marks = pd.to_numeric(en[c], errors="coerce")
        if marks.isna().sum() > en[c].isna().sum():
            error("enrolments", f"{c} must be a number or empty")
        elif not marks.dropna().between(0, 20).all():
            error("enrolments", f"{c} must be between 0 and 20")
    if en.duplicated(["student_id", "sem_in_programme", "unit"]).any():
        error("enrolments", "the same unit appears twice for a student in one semester")
    if any(m.level == "error" for m in out):
        return out
    units = en.groupby(["student_id", "sem_in_programme"]).size().max()
    if units * 4 + 10 > load_token_config()["max_tokens_per_term"]:
        error("enrolments", f"a student has {units} units in one semester; at most 25 are supported")
    if "final_mark" not in en.columns:
        warn("enrolments", "no final_mark column: earlier semesters cannot contribute academic history")
    else:
        last = en.groupby("student_id")["sem_in_programme"].transform("max")
        earlier = en[en["sem_in_programme"] < last]
        if len(earlier) and earlier["final_mark"].isna().mean() > 0.5:
            warn("enrolments", "most units of earlier semesters have no final_mark: academic history will be thin")
    first = en.groupby("student_id")["sem_in_programme"].agg(["min", "nunique", "max"])
    gaps = int(((first["max"] - first["min"] + 1) != first["nunique"]).sum() + (first["min"] > 1).sum())
    if gaps:
        warn("enrolments", f"{gaps} students have semesters missing before their latest one; their history is incomplete")
    without = len(ids - set(en["student_id"].astype(str)))
    if without:
        warn("students", f"{without} students have no enrolment rows and cannot be scored")
    return out


def has_fee_flags(students: pd.DataFrame) -> bool:
    return all(c in students.columns and students[c].notna().all() for c in L.REAL_FEE_FLAGS)


def to_dataset(tables: dict[str, pd.DataFrame]) -> L.Dataset:
    """A `Dataset` from validated upload tables. Outcome and audit tables are empty."""
    students = tables["students"].copy()
    for c in STATIC_COLUMNS + L.REAL_FEE_FLAGS:
        students[c] = pd.to_numeric(students[c], errors="coerce") if c in students.columns else np.nan
    students["curricular_missing"] = 0
    students = students[list(L.STUDENT_DTYPES)].astype({"student_id": "string"})

    en = tables["enrolments"].copy()
    for c in MARKS:
        en[c] = pd.to_numeric(en[c], errors="coerce") if c in en.columns else np.nan
    if "passed" not in en.columns:
        en["passed"] = (en["final_mark"] >= L.PASS_MARK)
    if "exam_sittings" not in en.columns:
        en["exam_sittings"] = en["exam"].notna()
    en["absent_all"] = en[["seq1", "seq2", "exam"]].isna().all(axis=1)
    for c in ["passed", "exam_sittings", "absent_all"]:
        en[c] = pd.to_numeric(en[c], errors="coerce").fillna(0)
    en = en[list(L.ENROLMENT_DTYPES)].astype(L.ENROLMENT_DTYPES)
    en["layer"] = np.where(en["sem_in_programme"].isin(L.REAL_SEMESTERS), "real", "semi")

    def optional(name: str, dtypes: dict, fill: dict | None = None) -> pd.DataFrame:
        if name not in tables:
            return pd.DataFrame({c: pd.Series(dtype=t) for c, t in dtypes.items()})
        frame = tables[name].copy()
        for c, value in (fill or {}).items():
            if c not in frame.columns:
                frame[c] = value
        frame = frame[list(dtypes)].astype(dtypes)
        if name in L.EVENT_TABLES:
            frame = frame[frame["sem_in_programme"].isin(L.SEMI_SEMESTERS)]
        return frame.reset_index(drop=True)

    term_fill = {c: 0 for c in L.TERM_DTYPES if c not in REQUIRED["terms"]}
    empty = lambda dtypes: pd.DataFrame({c: pd.Series(dtype=t) for c, t in dtypes.items()})
    return L.Dataset(
        students=students.reset_index(drop=True),
        enrolments=en.sort_values(["student_id", "sem_in_programme"], kind="stable").reset_index(drop=True),
        terms=optional("terms", L.TERM_DTYPES, term_fill).assign(layer="uploaded"),
        outcomes=empty(L.OUTCOME_DTYPES), audit=empty(L.AUDIT_DTYPES), true_conduct=empty(L.CONDUCT_DTYPES),
        **{name: optional(name, dtypes) for name, dtypes in L.EVENT_TABLES.items()},
        verification={}, simulation_report={})


def latest_point(ds: L.Dataset) -> tuple[int, str]:
    """The latest semester in the upload and the latest checkpoint of it that has any mark."""
    sem = int(ds.enrolments["sem_in_programme"].max())
    current = ds.enrolments[ds.enrolments["sem_in_programme"] == sem]
    seen = [c for c in ASSESSMENT_DAYS if current[c].notna().any()]
    return sem, (seen[-1] if seen else "seq1")


# ------------------------------------------------------------------------------- models
def run_names(sem: int, fee_flags: bool) -> dict[str, str | None]:
    """The trained runs used for a semester: this-semester risk and two-semester risk."""
    if sem in L.REAL_SEMESTERS:
        base = "real_flags" if fee_flags else "real_noflags"
        return {"main": base, "horizon": f"{base}_h"}
    if fee_flags:
        return {"main": "semi_flags", "horizon": "semi_flags_h"}
    return {"main": "semi_flags__no_fee_flags", "horizon": None}     # no two-semester model without flags


@functools.lru_cache(maxsize=8)
def load_models(run: str) -> list[dict]:
    """Every saved cross-validation model of a run, ready for prediction."""
    files = sorted((T.ARTIFACTS / run).glob("seed*_fold*.pt"))
    if not files:
        raise FileNotFoundError(f"no trained models for '{run}' under {T.ARTIFACTS}: run the training first")
    cfg, models = T.load_config(), []
    for f in files:
        saved = torch.load(f, weights_only=False)
        n_causes = saved["state_dict"]["head.intercept.weight"].shape[1]
        model = Stride(saved["prep"], n_causes, *T.model_configs(cfg, saved["hp"], saved["overrides"]))
        model.load_state_dict(saved["state_dict"])
        models.append({"model": model.eval(), "prep": saved["prep"]})
    return models


def ensemble(run: str, rows: pd.DataFrame, batch: dict) -> dict:
    """Averaged hazards [B, K] and averaged part contributions {part: [B, K]} over a run's models."""
    total, parts, models = None, None, load_models(run)
    with torch.no_grad():
        for m in models:
            out = m["model"](batch, m["prep"].transform(rows))
            h = hazards(out["logit"])
            total = h if total is None else total + h
            parts = out["parts"] if parts is None else {k: parts[k] + v for k, v in out["parts"].items()}
    n = len(models)
    return {"hazard": (total / n).numpy(), "parts": {k: (v / n).numpy() for k, v in parts.items()}, "n_models": n}


def reference_thresholds(run: str, sem: int, checkpoint: str, capacity=(0.10, 0.20)) -> dict[float, float]:
    """Risk above which a student of the project cohort was in the top share at this checkpoint."""
    if "__" in run:
        base, ablation = run.split("__")
        pred = pd.read_csv(RESULTS_DIR / "ablation_predictions.csv")
        pred = pred[(pred["base"] == base) & (pred["ablation"] == ablation)]
    else:
        pred = pd.read_csv(RESULTS_DIR / "stride_cv_predictions.csv")
        pred = pred[pred["run"] == run]
    p = pred.loc[(pred["sem_in_programme"] == sem) & (pred["checkpoint"] == checkpoint), "p"]
    return {share: float(p.quantile(1 - share)) for share in capacity}


def score(ds: L.Dataset, sem: int, checkpoint: str) -> pd.DataFrame:
    """One row per student enrolled in `sem`: risks, flags and the breakdown of the main risk."""
    fee_flags = has_fee_flags(ds.students)
    ids = sorted(ds.enrolments.loc[ds.enrolments["sem_in_programme"] == sem, "student_id"].unique())
    if not ids:
        raise ValueError(f"no student has enrolment rows in semester {sem}")
    keys = pd.DataFrame({"student_id": pd.array(ids, dtype="string"), "sem_in_programme": np.int8(sem),
                         "checkpoint": checkpoint, "day": ASSESSMENT_DAYS[checkpoint]})[KEY_COLUMNS]
    rows = keys.merge(build_features(ds, keys), on=KEY_COLUMNS[:3], validate="one_to_one")
    batch = TokenDataset(build_token_store(ds, keys), keys).batch(range(len(keys)))
    runs = run_names(sem, fee_flags)
    main = ensemble(runs["main"], rows, batch)

    out = keys[["student_id", "sem_in_programme", "checkpoint"]].copy()
    causes = ["dropout"] if main["hazard"].shape[1] == 1 else list(T.CAUSES["semi"])
    dropout = [i for i, c in enumerate(causes) if c.startswith("dropout")]
    out["risk_this_semester"] = main["hazard"][:, dropout].sum(axis=1)
    if len(dropout) > 1:
        for i in dropout:
            out[f"risk_{causes[i]}"] = main["hazard"][:, i]
    if runs["horizon"]:
        out["risk_two_semesters"] = ensemble(runs["horizon"], rows, batch)["hazard"][:, 0]
    else:
        out["risk_two_semesters"] = np.nan
    thresholds = reference_thresholds(runs["main"], sem, checkpoint)
    out["flag"] = np.select([out["risk_this_semester"] >= thresholds[0.10], out["risk_this_semester"] >= thresholds[0.20]],
                            ["top 10%", "top 20%"], default="")
    # breakdown of the logit of the larger dropout cause (T18 turns this into the explanation view)
    cause = np.array(dropout)[main["hazard"][:, dropout].argmax(axis=1)]
    pick = np.arange(len(out))
    for part in PARTS[1:]:
        out[f"part_{part}"] = main["parts"][part][pick, cause]
    contributions = out[[f"part_{p}" for p in PARTS[1:]]].to_numpy()
    out["main_driver"] = [PART_LABELS[PARTS[1:][j]] for j in contributions.argmax(axis=1)]
    out["model"] = runs["main"]
    out["trained_on"] = "real records (semesters 1-2)" if sem in L.REAL_SEMESTERS else "simulated semesters (method demonstration)"
    # students in the upload without any course-unit row in this semester cannot be scored; those without any
    # row at all are already reported when the files are checked
    not_scored = int((~ds.students["student_id"].isin(ids)).sum())
    no_rows = int((~ds.students["student_id"].isin(set(ds.enrolments["student_id"]))).sum())
    out.attrs.update(thresholds=thresholds, n_models=main["n_models"], fee_flags=fee_flags, runs=runs, not_scored=not_scored,
                     other_semesters_only=not_scored - no_rows)
    return out.sort_values("risk_this_semester", ascending=False, kind="stable").reset_index(drop=True)


# ------------------------------------------------------------------------------- example files
def example_tables(n_students: int = 40, seed: int = 7) -> dict[str, pd.DataFrame]:
    """A small upload built from project students (development folds only; no audit, no outcomes)."""
    ds = L.load_dataset()
    splits = pd.read_csv(RESULTS_DIR / "splits.csv")
    pool = splits.loc[splits["fold"] >= 0, "student_id"]
    ids = set(pool.sample(n_students, random_state=seed))
    take = lambda t: t[t["student_id"].isin(ids)].reset_index(drop=True)
    tables = {"students": take(ds.students).drop(columns="curricular_missing"),
              "enrolments": take(ds.enrolments).drop(columns=["layer", "absent_all"]),
              "terms": take(ds.terms)[REQUIRED["terms"]]}
    tables.update({name: take(getattr(ds, name)) for name in L.EVENT_TABLES})
    return tables
