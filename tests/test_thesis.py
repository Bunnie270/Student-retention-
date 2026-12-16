"""T24: thesis tables and figures are exported from the result files, one set per layer."""
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.app import dss as D
from stride.eval import thesis as T

READY = all((RESULTS_DIR / f).exists() for f in ["accuracy_real.csv", "ablation_table.csv", "fairness_gaps_real.csv", "flags_rows.csv"])
pytestmark = pytest.mark.skipif(not READY, reason="run the pipeline up to T22 first")
CFG = T.load_config()


def test_interval_format():
    assert T.interval(0.9634, 0.9491, 0.9742) == "0.963 [0.949, 0.974]" and T.interval(float("nan"), 0, 1) == ""
    assert T.interval(-0.0007, -0.0011, -0.0002, 4) == "-0.0007 [-0.0011, -0.0002]"


@pytest.mark.parametrize("layer", ["real", "semi"])
def test_tables_are_per_layer_and_match_the_results(layer):
    table = T.model_comparison(layer, CFG)
    assert set(table["layer"]) == {layer} and set(table["model"]) == set(CFG["models"])
    source = pd.read_csv(RESULTS_DIR / f"accuracy_{layer}.csv")
    s = source[(source["variant"] == "default") & (source["model"] == "stride") & (source["label"] == "y_dropout") & (source["fee_flags"] == 1)
               & (source["scope"] == "pooled") & (source["metric"] == "auroc")].iloc[0]
    cell = table[(table["model"] == "stride") & (table["label"] == "y_dropout") & (table["fee_flags"] == 1)
                 & (table["scope"] == "all checkpoints")]["auroc"].iloc[0]
    assert cell == T.interval(s["value"], s["ci_lo"], s["ci_hi"])
    fair = T.fairness_table(layer, CFG)
    assert set(fair["layer"]) == {layer} and set(fair["attribute"]) == set(CFG["fairness"]["attributes"])
    if layer == "real":
        assert (table["scope"] == "semester 1, after the exam").any()           # the headline checkpoint
        assert not fair["where"].str.contains("semester [3-6]").any()


def test_ablation_table():
    t = T.ablation_table()
    assert {"layer", "ablation", "removes", "delta_auroc"} <= set(t.columns) and t["delta_auroc"].str.contains(r"\[").all()


def test_cases_are_simulated_students_and_fit_their_name():
    app = {**D.load_config(), "run": CFG["cases"]["run"]}
    rows = D.load_rows(app)
    cases = T.choose_cases(rows, CFG["cases"])
    assert cases == T.choose_cases(rows, CFG["cases"]) and len({c[0] for c in cases.values()}) == 3     # deterministic, distinct
    one = lambda name: rows[rows["student_id"] == cases[name][0]]
    assert rows["sem_in_programme"].min() >= 3                                                           # semi layer only
    assert one("one_term_setback")["risk_flag"].sum() == 0 and one("one_term_setback")["decayed"].sum() >= 1
    assert one("chronic_failure")["risk_flag"].sum() >= CFG["cases"]["min_risk_flags"]
    assert (one("fee_driven_risk")["route"] == D.FINANCIAL).sum() >= CFG["cases"]["min_financial_rows"]


def test_exported_files():
    if not (T.OUT / "ablation.csv").exists():
        pytest.skip("run `python -m stride.eval.thesis` first")
    for layer in ("real", "semi"):
        for name in ("accuracy_progression", "detection_delay", "cumulative_disadvantage", "explanation_progression"):
            assert (T.FIGURES / f"{name}_{layer}.png").stat().st_size > 10_000
        assert len(pd.read_csv(T.OUT / f"model_comparison_{layer}.csv")) and len(pd.read_csv(T.OUT / f"fairness_{layer}.csv"))
    for case in ("one_term_setback", "chronic_failure", "fee_driven_risk"):
        table = pd.read_csv(T.OUT / f"case_{case}.csv")
        assert table["key_checkpoint"].sum() == 1 and (T.FIGURES / f"case_{case}.png").exists()
        assert not {"y", "gender", "marital"} & set(table.columns)


def test_final_outcome_tables():
    if not (RESULTS_DIR / "final_outcome_accuracy.csv").exists():
        pytest.skip("run `python -m stride.models.final_outcome all` first")
    accuracy, gender = T.final_outcome_tables()
    assert set(accuracy["layer"]) == {"real"} and set(accuracy["fee_flags"]) == {0, 1}           # hard rules 3 and 4
    assert accuracy.iloc[0]["scope"] == "semester 1, after the exam" and accuracy.iloc[0]["model"] == "stride"
    raw = pd.read_csv(RESULTS_DIR / "final_outcome_accuracy.csv")
    one = raw[(raw["fee_flags"] == 1) & (raw["scope"] == accuracy.iloc[0]["scope"]) & (raw["model"] == "stride") & (raw["metric"] == "auroc")].iloc[0]
    assert accuracy.iloc[0]["auroc"] == T.interval(one["value"], one["ci_lo"], one["ci_hi"])
    assert {"female", "male", "male_minus_female"} <= set(gender.columns)
