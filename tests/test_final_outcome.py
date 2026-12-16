"""The rule-free result: predicting the real final outcome (dropout against graduate)."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.models import final_outcome as F
from stride.models import train as T

CFG = F.load_config()


def test_label_and_runs():
    table = pd.DataFrame({"status": ["dropout", "graduated", "censored"]})
    y = F.add_label(table)[F.LABEL]
    assert y.iloc[0] == 1 and y.iloc[1] == 0 and np.isnan(y.iloc[2])            # students still enrolled are left out
    runs = F.base_runs(CFG)
    assert {r["layer"] for r in runs} == {"real"} and {r["fee_flags"] for r in runs} == {True, False}    # hard rules 3 and 4
    run = F.outcome_run(runs[0])
    assert run["label"] == F.LABEL and run["name"].endswith("__final")
    assert T.SINGLE_CAUSES[F.LABEL].startswith("dropout") and F.MODELS != T.ARTIFACTS                  # the final models are not touched


def test_the_label_is_never_a_feature_and_censored_rows_are_dropped():
    ws = T.Workspace()
    ws.table = F.add_label(ws.table)
    data = ws.run("x", "real", True, label=F.LABEL)
    assert not [c for c in data.columns if c.startswith("y_") or "status" in c or "final" in c]
    assert set(data.rows["status"]) == {"dropout", "graduated"}
    assert (data.event.numpy() == (data.rows["status"] == "dropout").to_numpy()).all()


def test_gender_measures():
    frame = pd.DataFrame({"y": [1, 1, 0, 0, 1, 1, 0, 0], "p_m": [0.9, 0.2, 0.1, 0.6, 0.9, 0.8, 0.1, 0.2],
                          "gender": ["female"] * 4 + ["male"] * 4, "band": ["below 8"] * 8})
    out = F.gender_measures(frame, "p_m", dict(threshold=0.5, capacity=0.25))
    assert out["fnr, p >= 0.5"] == (0.5, 0.0) and out["fpr, p >= 0.5"] == (0.5, 0.0)
    assert out["auroc"][1] == 1.0 and out["auroc"][0] < 1.0
    assert out["flag_rate, top 25%"] == (0.25, 0.25)                             # the two highest of eight: 0.9 and 0.9


def test_saved_tables():
    if not (RESULTS_DIR / "final_outcome_accuracy.csv").exists():
        pytest.skip("run `python -m stride.models.final_outcome all` first")
    pred = pd.read_csv(RESULTS_DIR / "final_outcome_cv_predictions.csv")
    assert (pred["fold"] >= 0).all() and set(pred["sem_in_programme"]) == {1, 2}  # development students, real layer
    assert pred[[c for c in pred.columns if c.startswith("p_")]].stack().between(0, 1).all()
    acc = pd.read_csv(RESULTS_DIR / "final_outcome_accuracy.csv")
    assert set(acc["model"]) == {"stride", "logreg", "ebm", "catboost"} and set(acc["fee_flags"]) == {0, 1}
    head = acc[(acc["scope"] == "semester 1, after the exam") & (acc["metric"] == "auroc")]
    assert head["value"].between(0.5, 1).all() and (head["ci_lo"] <= head["value"]).all()
    rank = pd.read_csv(RESULTS_DIR / "final_outcome_rankers.csv")
    assert rank["target"].nunique() == 2 and rank["auroc"].between(0.5, 1).all()
