"""Upload scoring: file recognition, validation, no leakage, and agreement with the pipeline."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR, ROOT
from stride.app import scoring as S
from stride.features.build import build_features
from stride.features.visibility import ASSESSMENT_DAYS, KEY_COLUMNS
from stride.models import train as T

needs_models = pytest.mark.skipif(not any((T.ARTIFACTS / "real_flags").glob("*.pt")),
                                  reason="trained models not on disk (run the T10 training)")


@pytest.fixture(scope="module")
def tables():
    return S.example_tables(n_students=30, seed=3)


def as_files(tables):
    return {f"file_{i}.csv": t.to_csv(index=False).encode() for i, t in enumerate(tables.values())}


def levels(messages, level):
    return [m for m in messages if m.level == level]


def test_tables_are_recognised_by_columns(tables):
    read, messages = S.read_upload(as_files(tables))                        # file names say nothing
    assert set(read) == set(tables) and not levels(messages, "error")
    assert S.identify_table(["student_id", "Course", "Age at enrollment"]) == "students"   # original column names
    assert S.identify_table(["student_id", "gender_male"]).startswith("ignored")
    assert S.identify_table(["student_id", "status", "exit_sem"]).startswith("ignored")
    assert S.identify_table(["a", "b"]) is None


def test_audit_and_outcome_files_are_never_used(ds, tables):
    files = as_files(tables)
    files["audit.csv"] = ds.audit.to_csv(index=False).encode()
    files["outcomes.csv"] = ds.outcomes.to_csv(index=False).encode()
    files["notes.csv"] = b"a,b\n1,2\n"
    read, messages = S.read_upload(files)
    assert set(read) == set(tables)
    assert len(levels(messages, "info")) == len(tables) + 2 and len(levels(messages, "error")) == 1
    built = S.to_dataset(read)
    assert len(built.audit) == 0 and len(built.outcomes) == 0 and len(built.true_conduct) == 0


def test_valid_upload_has_no_errors(tables):
    assert not levels(S.validate(tables), "error")


@pytest.mark.parametrize("change, expected", [
    (lambda t: t.pop("enrolments"), "required"),
    (lambda t: t.update(enrolments=t["enrolments"].drop(columns="seq2")), "missing columns: seq2"),
    (lambda t: t.update(enrolments=t["enrolments"].assign(seq1=25.0)), "between 0 and 20"),
    (lambda t: t.update(enrolments=t["enrolments"].assign(exam="high")), "must be a number or empty"),
    (lambda t: t.update(enrolments=t["enrolments"].assign(sem_in_programme=9)), "1 to 6"),
    (lambda t: t.update(enrolments=pd.concat([t["enrolments"], t["enrolments"].head(1)])), "appears twice"),
    (lambda t: t.update(students=t["students"].iloc[1:]), "not in the students file"),
    (lambda t: t.update(students=pd.concat([t["students"], t["students"].head(1)])), "unique"),
    (lambda t: t.update(payments=t["payments"].assign(source="bank")), "must be one of"),
    (lambda t: t.update(discipline=t["discipline"].assign(day=400)), "day of the semester"),
])
def test_validation_catches_problems(tables, change, expected):
    broken = dict(tables)
    change(broken)
    errors = levels(S.validate(broken), "error")
    assert errors and any(expected in m.text for m in errors), [m.text for m in errors]


def test_warnings(tables):
    slim = dict(tables)
    slim["students"] = tables["students"].drop(columns=["debtor", "gdp"])
    slim["enrolments"] = tables["enrolments"].drop(columns="final_mark")
    messages = S.validate(slim)
    text = " | ".join(m.text for m in levels(messages, "warning"))
    assert not levels(messages, "error")
    assert "gdp" in text and "fee flags" in text and "final_mark" in text
    assert not S.has_fee_flags(slim["students"]) and S.has_fee_flags(tables["students"])


def test_upload_features_equal_pipeline_features(ds, tables):
    """The uploaded copy of project students gives exactly the features the pipeline computes."""
    built = S.to_dataset(S.read_upload(as_files(tables))[0])
    ids = sorted(built.enrolments.loc[built.enrolments["sem_in_programme"] == 4, "student_id"].unique())
    assert len(ids) > 5
    keys = pd.DataFrame({"student_id": pd.array(ids, dtype="string"), "sem_in_programme": np.int8(4),
                         "checkpoint": "seq2", "day": ASSESSMENT_DAYS["seq2"]})[KEY_COLUMNS]
    mine, theirs = build_features(built, keys), build_features(ds, keys)
    pd.testing.assert_frame_equal(mine, theirs, check_dtype=False)


def test_latest_point(tables):
    built = S.to_dataset(tables)
    assert S.latest_point(built) == (6, "exam")
    early = dict(tables)
    en = tables["enrolments"][tables["enrolments"]["sem_in_programme"] <= 2].copy()
    en.loc[en["sem_in_programme"] == 2, ["seq2", "exam", "final_mark"]] = np.nan
    early["enrolments"] = en
    assert S.latest_point(S.to_dataset(early)) == (2, "seq1")


def test_run_names():
    assert S.run_names(1, True) == {"main": "real_flags", "horizon": "real_flags_h"}
    assert S.run_names(2, False) == {"main": "real_noflags", "horizon": "real_noflags_h"}
    assert S.run_names(5, True) == {"main": "semi_flags", "horizon": "semi_flags_h"}
    assert S.run_names(3, False)["horizon"] is None


@needs_models
@pytest.mark.parametrize("sem, checkpoint", [(1, "exam"), (4, "seq1")])
def test_score(tables, sem, checkpoint):
    result = S.score(S.to_dataset(tables), sem, checkpoint)
    enrolled = tables["enrolments"].loc[tables["enrolments"]["sem_in_programme"] == sem, "student_id"].nunique()
    assert len(result) == enrolled and result["student_id"].is_unique
    assert result["risk_this_semester"].between(0, 1).all() and result["risk_two_semesters"].between(0, 1).all()
    assert result["risk_this_semester"].is_monotonic_decreasing
    assert set(result["flag"]) <= {"", "top 10%", "top 20%"} and result.attrs["n_models"] == 25
    if sem >= 3:
        np.testing.assert_allclose(result["risk_dropout_academic"] + result["risk_dropout_admin"],
                                   result["risk_this_semester"], atol=1e-6)
    # agrees with the cross-validated predictions of the same students (same models, differently averaged)
    cv = pd.read_csv(RESULTS_DIR / "stride_cv_predictions.csv")
    cv = cv[(cv["run"] == result["model"].iloc[0]) & (cv["sem_in_programme"] == sem) & (cv["checkpoint"] == checkpoint)]
    both = result.merge(cv[["student_id", "p"]], on="student_id")
    assert len(both) == len(result) and np.abs(both["risk_this_semester"] - both["p"]).median() < 0.02


@needs_models
def test_scores_ignore_everything_after_the_checkpoint(tables):
    """Hard rule 1 for uploads: later marks, results and events in the files change nothing."""
    before = S.score(S.to_dataset(tables), 4, "seq1")
    changed = {k: v.copy() for k, v in tables.items()}
    en = changed["enrolments"]
    now, later = en["sem_in_programme"] == 4, en["sem_in_programme"] > 4
    en.loc[now, ["seq2", "exam", "final_mark"]] = 0.0
    en.loc[now, "passed"] = 0
    en.loc[later, ["seq1", "seq2", "exam", "final_mark"]] = 0.0
    for name in ["payments", "discipline", "admin"]:
        t = changed[name]
        future = (t["sem_in_programme"] > 4) | ((t["sem_in_programme"] == 4) & (t["day"] > 45))
        changed[name] = t[~future]
    after = S.score(S.to_dataset(changed), 4, "seq1")
    pd.testing.assert_frame_equal(before, after, check_exact=False, atol=1e-6)
    # ...while a change before the checkpoint does move the scores
    en.loc[now, "seq1"] = 0.0
    moved = S.score(S.to_dataset(changed), 4, "seq1")
    assert moved["risk_this_semester"].mean() > before["risk_this_semester"].mean()


@needs_models
def test_scoring_without_fee_flags(tables):
    slim = dict(tables)
    slim["students"] = tables["students"].drop(columns=["debtor", "tuition_fees_up_to_date"])
    real, semi = S.score(S.to_dataset(slim), 2, "seq2"), S.score(S.to_dataset(slim), 3, "exam")
    assert real["model"].iloc[0] == "real_noflags" and real["risk_two_semesters"].notna().all()
    assert semi["model"].iloc[0] == "semi_flags__no_fee_flags" and semi["risk_two_semesters"].isna().all()


@needs_models
def test_app_page_runs():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "src" / "stride" / "app" / "main.py"), default_timeout=300)
    app.session_state["page"] = "Score uploaded students"                    # the upload page of the DSS (T23)
    app.run()
    assert not app.exception and "Demonstration only" in app.warning[0].value
    app.toggle[0].set_value(True).run()                                      # the built-in example files
    assert not app.exception and not app.error
    assert [m.label for m in app.metric] == ["Students scored", "Flagged at 10% capacity", "Flagged at 20% capacity"]
    example = S.example_tables()["enrolments"]                               # scored at the latest semester in the files
    assert app.metric[0].value == str(example.loc[example["sem_in_programme"] == 6, "student_id"].nunique())
