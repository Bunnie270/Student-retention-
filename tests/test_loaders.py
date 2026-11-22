"""T2: row counts match verification.json and simulation_report.json; tables are typed and consistent."""
import dataclasses

import pandas as pd
import pytest

from stride.data import loaders as L


def test_real_layer_counts_match_verification(ds):
    real_en = ds.enrolments[ds.enrolments["layer"] == "real"]
    assert len(ds.students) == ds.verification["students"] == 4424
    assert len(real_en) == ds.verification["enrolment_rows"] == 55312
    assert (ds.terms["layer"] == "real").sum() == 2 * 4424
    assert len(ds.audit) == 4424


def test_semi_layer_counts_match_simulation_report(ds):
    rows = ds.simulation_report["rows"]
    assert len(ds.outcomes) == rows["outcomes_timed"] == 4424
    assert (ds.enrolments["layer"] == "semi").sum() == rows["enrolments"]
    assert (ds.terms["layer"] == "semi").sum() == rows["terms"]
    for name in ["fees", "payments", "discipline", "admin", "true_conduct"]:
        assert len(getattr(ds, name)) == rows[name] > 0


@pytest.mark.parametrize("table,dtypes", [
    ("students", L.STUDENT_DTYPES), ("outcomes", L.OUTCOME_DTYPES), ("audit", L.AUDIT_DTYPES),
    ("enrolments", {**L.ENROLMENT_DTYPES, "layer": "string"}),
    ("terms", {**L.TERM_DTYPES, "layer": "string"}),
    ("fees", L.FEE_DTYPES), ("payments", L.PAYMENT_DTYPES), ("discipline", L.DISCIPLINE_DTYPES),
    ("admin", L.ADMIN_DTYPES), ("true_conduct", L.CONDUCT_DTYPES)])
def test_dtypes(ds, table, dtypes):
    t = getattr(ds, table)
    assert {c: str(t[c].dtype) for c in t.columns} == dtypes


def test_audit_columns_not_in_students(ds):
    assert not set(L.AUDIT_COLUMNS) & set(ds.students.columns)
    assert set(L.AUDIT_COLUMNS) <= set(ds.audit.columns)


def test_outcomes_match_real_layer_status(ds):
    real = pd.read_csv(L.REAL_LAYER_DIR / "outcomes.csv")
    m = ds.outcomes.merge(real, on="student_id", suffixes=("", "_real"))
    assert len(m) == 4424 and (m["status"] == m["status_real"]).all()
    assert ds.outcomes["status"].value_counts().to_dict() == {
        "graduated": 2209, "dropout": 1421, "censored": 794}


def test_exit_timing_rules(ds):
    o = ds.outcomes
    assert (o.loc[o["status"] != "dropout", "exit_sem"] == 6).all()
    assert ((o["layer"] == "real") == (o["exit_sem"] <= 2)).all()
    early = o["exit_sem"] <= 2
    assert (o.loc[early, "exit_reason"] == "dropout").all()
    late_drop = (o["status"] == "dropout") & ~early
    assert o.loc[late_drop, "exit_reason"].isin(["dropout_academic", "dropout_admin"]).all()


def test_semesters_attended(ds):
    """Semi-layer terms run from semester 3 to exit_sem, with no gaps and nothing after exit."""
    semi = ds.terms[ds.terms["layer"] == "semi"]
    n = semi.groupby("student_id").size().reindex(ds.outcomes["student_id"], fill_value=0)
    assert (n.values == (ds.outcomes["exit_sem"] - 2).clip(lower=0).values).all()
    for name in L.EVENT_TABLES:
        assert getattr(ds, name)["sem_in_programme"].isin(L.SEMI_SEMESTERS).all()
    assert ds.payments["day"].between(1, 135).all() and ds.discipline["day"].between(1, 135).all()


def test_marks_missing_only_when_absent(ds):
    e = ds.enrolments
    absent = e["absent_all"] == 1
    marks = e[["seq1", "seq2", "exam", "final_mark"]]
    assert marks[absent].isna().all().all()
    assert marks[~absent].notna().all().all()
    assert marks.stack().between(0, 20).all()
    assert (e.loc[absent, "passed"] == 0).all()
    assert ((e["final_mark"] >= L.PASS_MARK) == (e["passed"] == 1))[~absent].all()


def test_terms_reconcile_with_enrolments(ds):
    agg = ds.enrolments.groupby(["student_id", "sem_in_programme"]).agg(
        n_passed=("passed", "sum"), n_absent=("absent_all", "sum"), n_units=("unit", "size"))
    m = ds.terms.merge(agg, how="left", on=["student_id", "sem_in_programme"]).fillna(
        {"n_passed": 0, "n_absent": 0, "n_units": 0})
    assert (m["n_passed"] == m["units_passed"]).all()
    assert (m["n_absent"] == m["units_absent"]).all()
    assert (m["n_units"] == m["units_passed"] + m["units_failed"] + m["units_absent"]).all()


def test_fee_balance_matches_exit_reason(ds):
    due = ds.fees.groupby("student_id")["amount_due"].sum()
    paid = ds.payments.groupby("student_id")["amount"].sum()
    o = ds.outcomes.set_index("student_id")
    balance = (due.reindex(o.index, fill_value=0) - paid.reindex(o.index, fill_value=0)).round(2)
    admin = o["exit_reason"] == "dropout_admin"
    assert (balance[admin] > 0).all() and (balance[~admin] == 0).all()


def test_validation_catches_corruption(ds):
    bad = dataclasses.replace(ds, outcomes=ds.outcomes.iloc[:-1])
    with pytest.raises(ValueError, match="outcomes"):
        L.validate_dataset(bad)
    bad = dataclasses.replace(ds, enrolments=pd.concat([ds.enrolments, ds.enrolments.iloc[:1]]))
    with pytest.raises(ValueError, match="enrolments"):
        L.validate_dataset(bad)
    bad = dataclasses.replace(ds, payments=ds.payments.assign(sem_in_programme=1))
    with pytest.raises(ValueError, match="payments: events outside"):
        L.validate_dataset(bad)
