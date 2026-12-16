"""The second score: probability of failing the semester or leaving."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.fairness import need as N
from stride.models import need_score as S
from stride.models import train as T

CFG = S.load_config()


def test_label_and_run():
    table = pd.DataFrame({"student_id": ["a", "b", "c", "d"], "sem_in_programme": 1, "y_dropout": [1, 0, 0, 0]})
    failed = pd.DataFrame({"student_id": ["a", "b", "c"], "sem_in_programme": 1, "failed_term": [0, 1, 0]})
    assert S.add_label(table, failed)["y_need"].tolist() == [1, 1, 0, 0]       # leaves; fails and stays; passes; no units
    base = next(r for r in T.load_config()["runs"] if r["name"] == "real_flags")
    run = S.need_run(base)
    assert run["label"] == "y_need" and run["name"] == "real_flags__need" and run["fee_flags"] == base["fee_flags"]
    assert T.SINGLE_CAUSES["y_need"].startswith("dropout") and T.SINGLE_CAUSES[T.HORIZON_LABEL] == "dropout_h"
    assert S.MODELS != T.ARTIFACTS                                              # the leaving models are not touched


def test_single_cause_label_trains_on_a_table_column():
    """The workspace accepts the new label like the two-semester label: one cause, rows with a known label."""
    ws = T.Workspace()
    ws.table = ws.table.assign(y_need=(ws.table["y_dropout"] == 1).astype(int))
    data = ws.run("x", "real", True, label="y_need")
    assert data.causes == ["dropout_or_fail"] and data.dropout_positions == [0]
    assert (data.event.numpy() == data.rows["y_need"].to_numpy()).all() and len(data.rows) == (ws.table["layer"] == "real").sum()
    assert not [c for c in data.columns if "need" in c or c.startswith("y_")]   # the label is not a feature


def test_lists():
    f = pd.DataFrame({"flag10": [1, 0, 0, 0], "flag20": [1, 1, 0, 0], "p": [0.9, 0.05, 0.001, 0.001], "need": [0.9, 0.2, 0.6, 0.1]})
    out = S.lists(f, dict(levels=[0.5]), 0.02)
    assert out["risk flag only"].tolist() == [True, False, False, False]
    assert out["leaving risk at least 2%"].tolist() == [True, True, False, False]
    assert out["need score at least 50%"].tolist() == [True, False, True, False]   # finds the student the leaving risk misses


def test_saved_tables():
    if not (RESULTS_DIR / "need_score_watch.csv").exists():
        pytest.skip("run `python -m stride.models.need_score all` first")
    pred = pd.read_csv(RESULTS_DIR / "need_cv_predictions.csv")
    assert set(pred["run"]) == set(CFG["runs"]) and pred["need"].between(0, 1).all() and (pred["fold"] >= 0).all()
    acc = pd.read_csv(RESULTS_DIR / "need_score_accuracy.csv")
    whole = acc[acc["scope"] == "all"]
    assert (whole["auroc_need_need_score"] >= whole["auroc_need_leaving_risk"] - 0.005).all()   # at least as good on its own target
    positions = [f"after {name}" for name in S.POSITIONS.values()]
    assert (acc.loc[acc["layer"] == "real", "scope"].isin(["all", "semester 1", "semester 2"] + positions)).all()
    exam = acc[acc["scope"] == "after the exam"]                                 # there the label is computable from visible marks
    assert (exam["auroc_failing_among_stayers_one_feature"] > 0.99).all()
    watch = pd.read_csv(RESULTS_DIR / "need_score_watch.csv")
    assert watch["listed_share"].between(0.099, 1).all()
    assert (watch["failing_stayers_reached_at_seq1"] <= watch["failing_stayers_reached_by_seq2"] + 1e-9).all()
    assert (watch["failing_stayers_reached_by_seq2"] <= watch["failing_stayers_reached"] + 1e-9).all()                        # every list contains the 10% risk flag
