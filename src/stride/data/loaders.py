"""T2 data loaders: every CSV as a typed DataFrame behind one `Dataset` object.

Two layers (hard rule 3), marked by a `layer` column on enrolments and terms:
  * real  = semesters 1-2 (`real_layer/`), from the Realinho data;
  * semi  = semesters 3-6 (`semi_layer/`), simulated by `simulate_semi.py` USING THE OUTCOME.
Fees, payments, discipline and admin events exist for semesters 3-6 only.

Leakage notes (hard rules 1, 2, 4):
  * enrolments.final_mark / passed / exam_sittings and every column of `terms` are only
    visible after day 135 of their semester.
  * `audit` and `true_conduct` must never reach a model matrix.
  * students.debtor / tuition_fees_up_to_date are the undated real fee flags (REAL_FEE_FLAGS).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from stride import REAL_LAYER_DIR, SEMI_LAYER_DIR

PASS_MARK = 10.0
# Semester calendar (days).
FEES_DUE_DAY, SEQ1_DAY, SEQ2_DAY, EXAM_DAY, RESULTS_DAY = 30, 45, 90, 120, 135
REAL_SEMESTERS, SEMI_SEMESTERS, LAST_SEMESTER = [1, 2], [3, 4, 5, 6], 6

STUDENT_RENAME = {
    "Application mode": "application_mode",
    "Application order": "application_order",
    "Course": "course",
    "evening attendance": "evening_attendance",
    "Previous qualification": "previous_qualification",
    "Mother's qualification": "mother_qualification",
    "Father's qualification": "father_qualification",
    "Mother's occupation": "mother_occupation",
    "Father's occupation": "father_occupation",
    "Displaced": "displaced",
    "Debtor": "debtor",
    "Tuition fees up to date": "tuition_fees_up_to_date",
    "Scholarship holder": "scholarship_holder",
    "Age at enrollment": "age_at_enrollment",
    "Unemployment rate": "unemployment_rate",
    "Inflation rate": "inflation_rate",
    "GDP": "gdp",
}
REAL_FEE_FLAGS = ["debtor", "tuition_fees_up_to_date"]
AUDIT_COLUMNS = ["gender_male", "nationality_code", "international", "special_needs",
                 "marital_status_code"]

STUDENT_DTYPES = {
    "student_id": "string",
    "application_mode": "int16", "application_order": "int16", "course": "int16",
    "evening_attendance": "int8", "previous_qualification": "int16",
    "mother_qualification": "int16", "father_qualification": "int16",
    "mother_occupation": "int16", "father_occupation": "int16",
    "displaced": "int8", "debtor": "int8", "tuition_fees_up_to_date": "int8",
    "scholarship_holder": "int8", "age_at_enrollment": "int16",
    "unemployment_rate": "float64", "inflation_rate": "float64", "gdp": "float64",
    "curricular_missing": "int8",
}
ENROLMENT_DTYPES = {
    "student_id": "string", "sem_in_programme": "int8", "unit": "string",
    "seq1": "float64", "seq2": "float64", "exam": "float64", "final_mark": "float64",
    "passed": "int8", "exam_sittings": "int16", "absent_all": "int8",
}
TERM_DTYPES = {
    "student_id": "string", "sem_in_programme": "int8", "units_enrolled": "int16",
    "units_credited": "int16", "units_passed": "int16", "units_failed": "int16",
    "units_absent": "int16", "evaluations": "int16", "real_grade_of_passed": "float64",
}
OUTCOME_DTYPES = {"student_id": "string", "status": "string", "exit_sem": "int8",
                  "exit_reason": "string", "forced": "int8", "layer": "string"}
AUDIT_DTYPES = {"student_id": "string", "gender_male": "int8", "nationality_code": "int16",
                "international": "int8", "special_needs": "int8", "marital_status_code": "int16"}
STATUS_VALUES = {"dropout", "graduated", "censored"}
EXIT_REASONS = {"dropout", "dropout_academic", "dropout_admin", "graduation", "censored"}

# Semi-layer event tables (semesters 3-6 only).
FEE_DTYPES = {"student_id": "string", "sem_in_programme": "int8", "due_day": "int16",
              "amount_due": "float64"}
PAYMENT_DTYPES = {"student_id": "string", "sem_in_programme": "int8", "day": "int16",
                  "amount": "float64", "source": "string"}
DISCIPLINE_DTYPES = {"student_id": "string", "sem_in_programme": "int8", "day": "int16",
                     "severity": "string"}
ADMIN_DTYPES = {"student_id": "string", "sem_in_programme": "int8", "day": "int16",
                "event_type": "string"}
CONDUCT_DTYPES = {"student_id": "string", "conduct_rate": "float64", "incidents_true": "int16",
                  "sanctions_recorded": "int16", "semesters_in_semi_layer": "int8"}
EVENT_TABLES = {"fees": FEE_DTYPES, "payments": PAYMENT_DTYPES, "discipline": DISCIPLINE_DTYPES,
                "admin": ADMIN_DTYPES}
TABLES = ["students", "enrolments", "terms", "outcomes", "audit", "fees", "payments",
          "discipline", "admin", "true_conduct"]


@dataclass(frozen=True)
class Dataset:
    students: pd.DataFrame
    enrolments: pd.DataFrame     # semesters 1-6, with `layer`
    terms: pd.DataFrame          # semesters 1-6, with `layer`
    outcomes: pd.DataFrame       # outcomes_timed: status, exit_sem, exit_reason, forced, layer
    audit: pd.DataFrame          # fairness audit only
    fees: pd.DataFrame
    payments: pd.DataFrame
    discipline: pd.DataFrame
    admin: pd.DataFrame
    true_conduct: pd.DataFrame   # discipline-bias audit (T17) only
    verification: dict           # real_layer/verification.json
    simulation_report: dict      # semi_layer/simulation_report.json

    def row_counts(self) -> dict[str, int]:
        return {n: len(getattr(self, n)) for n in TABLES}


def _read(path: Path, dtypes: dict, rename: dict | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if rename:
        df = df.rename(columns=rename)
    missing, extra = set(dtypes) - set(df.columns), set(df.columns) - set(dtypes)
    if missing or extra:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}, unexpected {sorted(extra)}")
    return df[list(dtypes)].astype(dtypes)


def _both_layers(real: Path, semi: Path, name: str, dtypes: dict) -> pd.DataFrame:
    parts = [_read(d / name, dtypes).assign(layer=layer)
             for d, layer in ((real, "real"), (semi, "semi"))]
    out = pd.concat(parts, ignore_index=True).astype({"layer": "string"})
    return out.sort_values(["student_id", "sem_in_programme"], kind="stable").reset_index(drop=True)


def load_dataset(real_layer_dir: Path | str = REAL_LAYER_DIR,
                 semi_layer_dir: Path | str = SEMI_LAYER_DIR, validate: bool = True) -> Dataset:
    real, semi = Path(real_layer_dir), Path(semi_layer_dir)
    ds = Dataset(
        students=_read(real / "students.csv", STUDENT_DTYPES, STUDENT_RENAME),
        enrolments=_both_layers(real, semi, "enrolments.csv", ENROLMENT_DTYPES),
        terms=_both_layers(real, semi, "terms.csv", TERM_DTYPES),
        outcomes=_read(semi / "outcomes_timed.csv", OUTCOME_DTYPES),
        audit=_read(real / "audit_attributes.csv", AUDIT_DTYPES),
        **{name: _read(semi / f"{name}.csv", dtypes) for name, dtypes in EVENT_TABLES.items()},
        true_conduct=_read(semi / "true_conduct.csv", CONDUCT_DTYPES),
        verification=json.loads((real / "verification.json").read_text()),
        simulation_report=json.loads((semi / "simulation_report.json").read_text()),
    )
    if validate:
        validate_dataset(ds)
    return ds


def validate_dataset(ds: Dataset) -> None:
    """Raise ValueError if keys, references, layers or row counts are inconsistent."""
    problems = []
    ids = set(ds.students["student_id"])
    for name in ["students", "outcomes", "audit", "true_conduct"]:
        t = getattr(ds, name)
        if not t["student_id"].is_unique:
            problems.append(f"{name}: duplicate student_id")
        if set(t["student_id"]) != ids:
            problems.append(f"{name}: student_id set differs from students")
    exit_sem = ds.outcomes.drop_duplicates("student_id").set_index("student_id")["exit_sem"]
    for name in ["enrolments", "terms"]:
        t = getattr(ds, name)
        if not set(t["student_id"]) <= ids:
            problems.append(f"{name}: unknown student_id")
        if not t["sem_in_programme"].between(1, LAST_SEMESTER).all():
            problems.append(f"{name}: sem_in_programme outside 1-6")
        if not ((t["layer"] == "real") == t["sem_in_programme"].isin(REAL_SEMESTERS)).all():
            problems.append(f"{name}: layer does not match semester")
        semi = t[t["layer"] == "semi"]
        if (semi["sem_in_programme"] > semi["student_id"].map(exit_sem)).any():
            problems.append(f"{name}: semi-layer rows after exit_sem")
    for name in EVENT_TABLES:
        t = getattr(ds, name)
        if not set(t["student_id"]) <= ids:
            problems.append(f"{name}: unknown student_id")
        if not t["sem_in_programme"].isin(SEMI_SEMESTERS).all():
            problems.append(f"{name}: events outside semesters 3-6")
        if (t["sem_in_programme"] > t["student_id"].map(exit_sem)).any():
            problems.append(f"{name}: events after exit_sem")
    if ds.terms.duplicated(["student_id", "sem_in_programme"]).any():
        problems.append("terms: duplicate (student_id, sem_in_programme)")
    if ds.enrolments.duplicated(["student_id", "sem_in_programme", "unit"]).any():
        problems.append("enrolments: duplicate (student_id, sem_in_programme, unit)")
    if not set(ds.outcomes["status"]) <= STATUS_VALUES:
        problems.append("outcomes: unexpected status value")
    if not set(ds.outcomes["exit_reason"]) <= EXIT_REASONS:
        problems.append("outcomes: unexpected exit_reason value")
    if not ds.outcomes["exit_sem"].between(1, LAST_SEMESTER).all():
        problems.append("outcomes: exit_sem outside 1-6")
    real_en = int((ds.enrolments["layer"] == "real").sum())
    if len(ds.students) != ds.verification["students"]:
        problems.append("students: row count differs from verification.json")
    if real_en != ds.verification["enrolment_rows"]:
        problems.append("enrolments: real-layer row count differs from verification.json")
    semi_counts = {"outcomes_timed": len(ds.outcomes), "enrolments": len(ds.enrolments) - real_en,
                   "terms": int((ds.terms["layer"] == "semi").sum()),
                   "true_conduct": len(ds.true_conduct),
                   **{n: len(getattr(ds, n)) for n in EVENT_TABLES}}
    for name, n in semi_counts.items():
        if n != ds.simulation_report["rows"][name]:
            problems.append(f"{name}: row count differs from simulation_report.json")
    if problems:
        raise ValueError("Dataset validation failed: " + "; ".join(problems))
