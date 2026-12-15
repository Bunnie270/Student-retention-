"""Model details and the STRIDE-against-each-model comparison tables."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.eval import model_card as C


def test_verdict_respects_the_direction_of_the_metric():
    assert C.verdict(0.02, 0.01, 0.03, +1) == "STRIDE better" and C.verdict(-0.02, -0.03, -0.01, +1) == "STRIDE worse"
    assert C.verdict(-0.01, -0.02, -0.001, -1) == "STRIDE better"            # calibration error: lower is better
    assert C.verdict(0.01, -0.01, 0.03, +1) == "no difference"


def test_scoreboard_counts():
    d = pd.DataFrame({"layer": "real", "source": "cross-validation", "compared_with": ["EBM", "EBM", "CatBoost"],
                      "verdict": ["STRIDE better", "no difference", "STRIDE worse"]})
    b = C.scoreboard(d).set_index("compared_with")
    assert b.loc["EBM", ["STRIDE better", "no difference", "STRIDE worse", "comparisons"]].tolist() == [1, 1, 0, 2]
    assert b.loc["CatBoost", "STRIDE worse"] == 1


def test_saved_tables_match_their_sources():
    if not (C.OUT / "model_details.csv").exists():
        pytest.skip("run `python -m stride.eval.model_card all` first")
    details = pd.read_csv(C.OUT / "model_details.csv").set_index("Property")
    assert list(details.columns) == list(C.NAMES.values()) and (details.loc["Sees the audit attributes"] == "no").all()
    acc = pd.read_csv(RESULTS_DIR / "accuracy_real.csv")
    cv = acc[(acc["variant"] == "default") & (acc["fee_flags"] == 1) & (acc["label"] == "y_dropout") & (acc["scope"] == "pooled")
             & (acc["metric"] == "auroc")].set_index("model")["value"]
    for key, name in C.NAMES.items():
        assert float(details.loc["AUROC, real layer, all checkpoints (cross-validated)", name]) == pytest.approx(cv[key], abs=6e-4)
    for layer in ("real", "semi"):
        d = pd.read_csv(C.OUT / f"model_differences_{layer}.csv")
        assert set(d["layer"]) == {layer} and set(d["source"]) == {"cross-validation", "holdout"}
        clear = (d["ci_lo"].abs() > 1e-4) & (d["ci_hi"].abs() > 1e-4)          # the file keeps four decimals
        inside = (d["ci_lo"] <= 0) & (d["ci_hi"] >= 0)
        assert ((d["verdict"] == "no difference") == inside)[clear].all()
        source = pd.read_csv(RESULTS_DIR / f"accuracy_differences_{layer}.csv")
        s = source[(source["variant"] == "default") & (source["fee_flags"] == 1) & (source["label"] == "y_dropout") & (source["scope"] == "pooled")
                   & (source["metric"] == "auroc") & (source["comparison"] == "stride_minus_ebm")]["value"].iloc[0]
        mine = d[(d["label"] == "dropout this semester") & (d["scope"] == "all checkpoints") & (d["source"] == "cross-validation")
                 & (d["compared_with"] == "EBM") & (d["metric"] == "AUROC")]["difference"].iloc[0]
        assert mine == pytest.approx(s, abs=1e-4)
    board = pd.read_csv(C.OUT / "model_scoreboard.csv")
    assert (board[["STRIDE better", "no difference", "STRIDE worse"]].sum(axis=1) == board["comparisons"]).all()
