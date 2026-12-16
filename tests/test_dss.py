"""T23: the data behind the DSS views, the routing rule, and the pages themselves."""
import inspect

import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR, ROOT
from stride.app import dss as D
from stride.features.visibility import ASSESSMENT_DAYS

CFG = D.load_config()
READY = all((RESULTS_DIR / f).exists() for f in ["flags_rows.csv", "explanation_parts.csv", "token_store.npz"])
needs_results = pytest.mark.skipif(not READY, reason="run the pipeline up to T21 first")


def test_routing_rule():
    r = CFG["routing"]
    out = D.route([1, 1, 1, 0, 0], [0, 0, 0, 1, 0], [0.9, 0.1, 0.5, 0.9, 0.9], r)
    assert out.tolist() == [D.FINANCIAL, D.ADVISER, D.BOTH, D.ADVISER, D.NONE]
    watched = D.route([0, 0, 0], [0, 0, 0], [0.9, 0.1, 0.5], r, watch=[1, 1, 0])
    assert watched.tolist() == [D.FINANCIAL, D.ADVISER, D.NONE]                        # the watch list is routed like a flag
    # every flagged student is routed to a service, whatever the shares
    shares = np.linspace(0, 1, 101)
    assert (D.route(np.ones(101), np.zeros(101), shares, r) != D.NONE).all()
    assert (D.route(np.zeros(101), np.ones(101), shares, r) != D.NONE).all()


def test_discipline_is_not_an_input_of_routing():
    assert list(inspect.signature(D.route).parameters) == ["risk_flag", "anomaly", "fee_share", "cfg", "watch"]
    assert "sanction" not in inspect.getsource(D.route).split('"""')[2]          # the body, without the docstring


@needs_results
def test_rows_are_the_semi_layer_without_outcomes_or_audit():
    rows = D.load_rows(CFG)
    assert rows["sem_in_programme"].between(3, 6).all() and len(rows) == 32025
    assert not {"y", "event", "gender", "marital", "nationality", "international", "special_needs"} & set(rows.columns)
    assert np.allclose(rows["risk_academic"] + rows["risk_fee"], rows["p"]) and rows["fee_share"].between(0, 1).all()
    flagged = (rows["risk_flag"] == 1) | (rows["anomaly"] == 1) | (rows["watch"] == 1)
    assert (rows.loc[flagged, "route"] != D.NONE).all() and (rows.loc[~flagged, "route"] == D.NONE).all()
    assert not ((rows["risk_flag"] == 1) & (rows["watch"] == 1)).any()                # two tiers, never both
    assert (rows.loc[rows["watch"] == 1, "need"] >= CFG["watch_level"]).all()          # by the need score, at a level
    unlisted = rows[(rows["watch"] == 0) & (rows["risk_flag"] == 0)]
    assert (unlisted["need"] < CFG["watch_level"]).all() and rows["need"].between(0, 1).all()
    size = rows.groupby("sem_in_programme")["watch"].mean()
    assert size.loc[3] > size.loc[6] > 0                                               # shorter where fewer are in need, never empty
    cohort = D.cohort(rows, 3, "seq1")
    assert cohort["p"].is_monotonic_decreasing and cohort["rank"].tolist() == list(range(1, len(cohort) + 1))
    assert cohort["risk_flag"].mean() == pytest.approx(CFG["capacity"], abs=0.002)
    assert cohort.loc[cohort["risk_flag"] == 1, "rank"].max() == cohort["risk_flag"].sum()   # the flag is the top of the ranking


@needs_results
def test_student_view_data():
    rows, parts, events = D.load_rows(CFG), D.load_parts(CFG), D.load_events()
    student = D.cohort(rows, 4, "seq2")["student_id"].iloc[0]
    h = D.history(rows, student)
    assert h["time"].is_monotonic_increasing and h["point"].iloc[0] == "S3 seq1"
    b = D.breakdown(parts, student, 4, "seq2")
    assert len(b) == 2 * len(D.PART_LABELS) and set(b["cause"]) == {"Academic risk", "Fee-related risk"}
    assert set(b["direction"]) <= {"Raises risk", "Lowers risk"}
    for checkpoint, day in ASSESSMENT_DAYS.items():                              # hard rule 1: nothing after the checkpoint
        e = D.recent_events(events, student, 4, checkpoint)
        assert (e["day"] <= day).all()
        assert not e["event"].isin(["Final mark", "Academic warning"]).any()     # both become visible on day 135
    assert not D.recent_events(events, student, 4, "seq1")["event"].isin(["Seq2 mark", "Exam mark"]).any()
    assert D.recent_events(events, "nobody", 4, "seq1").empty
    reasons = D.load_reasons(CFG)
    if reasons is not None:
        top = D.top_reasons(reasons, student, 4, "seq2", 5)
        assert len(top) == 5 and not top["feature"].str.contains("gender|marital|nationality|international|special").any()


@needs_results
def test_audit_tables_keep_the_layers_apart():
    for name, table in D.audit().items():
        assert len(table) and set(table["layer"]) <= {"real (semesters 1-2)", "semi-synthetic (demonstration)"}, name


@needs_results
@pytest.mark.parametrize("page", ["Cohort", "Student", "Fairness audit", "Model comparison"])
def test_pages_render(page):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "src" / "stride" / "app" / "main.py"), default_timeout=120)
    app.session_state["page"] = page
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    assert app.title[0].value == page
    assert any("imulated" in w.value for w in app.warning)                       # the banner


@needs_results
def test_model_comparison_tables():
    tables = D.model_comparison()
    assert any("holdout" in name for name in tables) and any("cross-validation" in name for name in tables)
    for name, table in tables.items():
        assert table["Model"].tolist() == list(D.MODEL_NAMES.values()), name
        assert ("Real layer" in name) != ("Semi-synthetic" in name)                    # hard rule 3: never mixed
        assert table["AUROC"].str.contains(r"\[").all()


@needs_results
def test_need_table_leads_with_the_first_assessment():
    """The early-warning figures (lists as they stand after Seq1) come before the whole-semester ones, with a note."""
    tables = D.audit()
    names = list(tables)
    assert names.index(D.NEED_TABLE) < names.index(D.NEED_TABLE_SEMESTER)
    first, whole = tables[D.NEED_TABLE], tables[D.NEED_TABLE_SEMESTER]
    assert list(first.columns) == list(whole.columns) and len(first.columns) <= 8          # fits the page without scrolling
    assert (first["failing stayers reached"] <= whole["failing stayers reached"] + 1e-9).all()
    assert "after the exam" in D.AUDIT_NOTES[D.NEED_TABLE_SEMESTER]
