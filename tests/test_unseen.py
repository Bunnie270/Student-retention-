"""Upload sets that mimic an institution's export: anonymous, cut off at the checkpoint, no outcomes."""
import numpy as np
import pandas as pd
import pytest

from stride.app import dss as D
from stride.app import scoring as S
from stride.app import unseen as U
from stride.data import loaders as L
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.features.visibility import ASSESSMENT_DAYS
from stride.models import train as T

CFG = D.load_config()["unseen"]
needs_models = pytest.mark.skipif(not any((T.ARTIFACTS / "real_flags").glob("seed0_fold*.pt")), reason="needs the trained STRIDE models")
FORBIDDEN = {"status", "exit_sem", "exit_reason", "forced", "outcome", "y_dropout", "y_dropout_h", "event", "gender_male", "nationality_code",
             "international", "special_needs", "marital_status_code", "fold", "layer"}


@pytest.fixture(scope="module")
def built():
    from stride.models.baselines import modelling_table
    ds = L.load_dataset()
    table = modelling_table(ds)
    return ds, table, {s["name"]: (s, *U.build_set(ds, table, s["sem"], s["checkpoint"], CFG["seed"])) for s in CFG["sets"]}


def test_no_outcomes_no_audit_and_anonymous_ids(built):
    ds, table, sets = built
    project_ids = set(ds.students["student_id"].astype(str))
    for name, (s, tables, key) in sets.items():
        for t in tables.values():
            assert not FORBIDDEN & set(t.columns), name
            assert t["student_id"].str.fullmatch(r"U\d{4}").all() and not set(t["student_id"]) & project_ids
        assert "outcomes" not in tables and "audit" not in tables
        holdout = set(table.loc[table["fold"] == HOLDOUT_FOLD, "student_id"].astype(str))
        assert set(key["project_id"].astype(str)) <= holdout                    # only students no saved model was trained on
        assert set(tables["students"]["student_id"]) == set(key["upload_id"]) and key["upload_id"].is_unique


def test_cut_off_at_the_checkpoint(built):
    for name, (s, tables, _) in built[2].items():
        sem, day, en = s["sem"], ASSESSMENT_DAYS[s["checkpoint"]], tables["enrolments"]
        assert en["sem_in_programme"].max() == sem and tables["terms"]["sem_in_programme"].max() < sem
        now = en[en["sem_in_programme"] == sem]
        assert now[U.LATER[s["checkpoint"]] + U.END_OF_TERM].isna().all().all()  # not held yet / not known yet
        assert now[s["checkpoint"]].notna().any()
        assert en.loc[en["sem_in_programme"] < sem, "final_mark"].notna().any()   # finished semesters are complete
        for table_name in L.EVENT_TABLES:
            t = tables[table_name]
            date = "due_day" if table_name == "fees" else "day"
            assert t["sem_in_programme"].max() <= sem if len(t) else True
            assert (t.loc[t["sem_in_programme"] == sem, date] <= day).all()


@needs_models
def test_scores_do_not_depend_on_what_was_cut_off(built):
    """The upload set and the same students' full records give the same scores: nothing later is used."""
    ds, _, sets = built
    s, tables, key = sets[CFG["sets"][0]["name"]]
    some = key.iloc[:60]
    pick = lambda t: t[t["student_id"].isin(set(some["upload_id"]))]
    upload = S.score(S.to_dataset({n: pick(t) for n, t in tables.items() if len(pick(t))}), s["sem"], s["checkpoint"])
    back = dict(zip(some["project_id"].astype(str), some["upload_id"]))
    full = lambda t: t[t["student_id"].astype(str).isin(back)].assign(student_id=lambda x: x["student_id"].astype(str).map(back))
    complete = {"students": full(ds.students).drop(columns="curricular_missing"), "enrolments": full(ds.enrolments).drop(columns=["layer", "absent_all"]),
                "terms": full(ds.terms)[S.REQUIRED["terms"]]}
    reference = S.score(S.to_dataset(complete), s["sem"], s["checkpoint"])
    both = upload.merge(reference, on="student_id", suffixes=("", "_full"))
    assert len(both) == len(upload) > 40
    np.testing.assert_allclose(both["risk_this_semester"], both["risk_this_semester_full"], atol=1e-6)
    np.testing.assert_allclose(both["risk_two_semesters"], both["risk_two_semesters_full"], atol=1e-6)


@needs_models
def test_saved_sets_go_through_the_upload_page_code():
    if not (U.UPLOADS / CFG["sets"][0]["name"]).exists():
        pytest.skip("run `python -m stride.app.unseen all` first")
    s = CFG["sets"][0]
    scored = U.score_folder(U.UPLOADS / s["name"], s["sem"], s["checkpoint"])
    students = pd.read_csv(U.UPLOADS / s["name"] / "students.csv")
    assert len(scored) + scored.attrs["not_scored"] == len(students)
    assert scored["risk_this_semester"].between(0, 1).all() and scored["student_id"].str.startswith("U").all()
    assert not list((U.UPLOADS / s["name"]).glob("*key*")) and not list((U.UPLOADS / s["name"]).glob("*outcome*"))
