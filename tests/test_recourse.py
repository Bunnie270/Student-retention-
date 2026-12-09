"""T22: recourse with DiCE on STRIDE itself, future-actionable changes only."""
import inspect

import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.explain import breakdown as X
from stride.explain import recourse as R
from stride.models import train as T

CFG = dict(total_cfs=3, sample_size=300, seed=1, max_mark_gain=4.0, observed_quantile=0.95, min_students=1,
           bootstrap=dict(n=50, seed=1))
READY = (RESULTS_DIR / "flags_rows.csv").exists() and any((T.ARTIFACTS / "semi_flags").glob("seed0_fold*.pt"))
needs_models = pytest.mark.skipif(not READY, reason="needs the trained STRIDE models and the T21 flags")


def test_no_other_model_is_involved():
    source = inspect.getsource(R)
    code = source.split('"""', 2)[2]                                          # the module without its docstring
    assert "catboost" not in code.lower() and "baselines.make_model" not in code and "make_model(" not in code
    assert "X.load_model" in code                                             # the saved STRIDE models


@pytest.fixture(scope="module")
def setup():
    from stride.data.loaders import load_dataset
    from stride.models.baselines import modelling_table
    ds = load_dataset()
    table = modelling_table(ds)
    table["student_id"] = table["student_id"].astype(str)
    flags = pd.read_csv(RESULTS_DIR / "flags_rows.csv", dtype={"student_id": str})
    cases = R.load_cases("semi_flags", table, flags)
    sample = cases.iloc[:: len(cases) // 60].reset_index(drop=True)
    sample["case"] = np.arange(len(sample))
    return ds, table, flags, cases, sample


@needs_models
def test_cases_are_flagged_students_at_their_next_checkpoint(setup):
    _, _, flags, cases, _ = setup
    assert set(cases["checkpoint"]) == {"seq2", "exam"} and cases["sem_in_programme"].between(3, 6).all()
    f = flags[flags["run"] == "semi_flags"].set_index(R.A.ID)["risk_flag"]
    before = [f[(s, k, R.PREVIOUS[c])] for s, k, c in cases[R.A.ID].itertuples(index=False)]
    assert all(v == 1 for v in before)
    assert cases["fold"].ge(0).all()                                          # development students only: the holdout is untouched


@needs_models
def test_unchanged_copy_reproduces_strides_risk_and_inputs(setup):
    ds, table, _, _, sample = setup
    rows, dataset = R.stride_inputs(*R.clone_dataset(ds, sample))
    original = sample[R.A.ID].merge(table, on=R.A.ID)
    numeric = [c for c in rows.select_dtypes("number").columns if c in original.columns and c not in ("day", "sem_in_programme")]
    np.testing.assert_allclose(rows[numeric].to_numpy(dtype=float), original[numeric].to_numpy(dtype=float), equal_nan=True)
    risk = R.Scorer("semi_flags", "semi").risk(rows, dataset, sample["fold"].to_numpy())
    np.testing.assert_allclose(risk, sample["p"], atol=2e-4)                  # out-of-fold models, 5 seeds; `p` has 4 decimals


@needs_models
def test_a_counterfactual_changes_only_what_is_still_ahead(setup):
    ds, table, _, _, sample = setup
    original = sample[R.A.ID].merge(table, on=R.A.ID)
    rows, _ = R.stride_inputs(*R.clone_dataset(ds, sample, mark=12.0, attend=True, pay=True))
    seq2 = (sample["checkpoint"] == "seq2").to_numpy()
    mean = np.where(seq2, rows["cur_seq2_mean"], rows["cur_exam_mean"])
    assert np.nanmax(mean) <= 12.0 + 1e-6 and np.nanmin(mean) > 11.0          # the target, less where a unit was clipped at 20
    assert np.where(seq2, rows["cur_seq2_absent"], rows["cur_exam_absent"]).max() == 0
    assert rows["na_fee_balance_ratio"].max() == 0
    frozen = [c for c in rows.columns if c.startswith(("st_", "cum_", "pm_", "rec_", "flag_"))] + ["cur_seq1_mean", "cur_seq1_absent",
                                                                                                    "cur_units", "na_sanctions_minor", "na_sanctions_major"]
    np.testing.assert_allclose(rows[frozen].to_numpy(dtype=float), original[frozen].to_numpy(dtype=float), equal_nan=True)
    exam = ~seq2                                                              # at the exam checkpoint the Seq2 marks are in the past
    np.testing.assert_allclose(rows.loc[exam, "cur_seq2_mean"], original.loc[exam, "cur_seq2_mean"], equal_nan=True)
    # marks only: absences and fees stay as they were
    marks_only, _ = R.stride_inputs(*R.clone_dataset(ds, sample, mark=12.0))
    np.testing.assert_allclose(marks_only["na_fee_balance_ratio"], original["na_fee_balance_ratio"], equal_nan=True)
    np.testing.assert_allclose(np.where(seq2, marks_only["cur_seq2_absent"], marks_only["cur_exam_absent"]),
                               np.where(seq2, original["cur_seq2_absent"], original["cur_exam_absent"]))
    # a higher mark lowers STRIDE's risk on average
    scorer, fold = R.Scorer("semi_flags", "semi", seeds=[0]), sample["fold"].to_numpy()
    low = scorer.risk(*R.stride_inputs(*R.clone_dataset(ds, sample, mark=4.0)), fold)
    high = scorer.risk(*R.stride_inputs(*R.clone_dataset(ds, sample, mark=16.0)), fold)
    assert high.mean() < low.mean()


def toy_grid():
    """Three students; risk falls with the mark, and by a fixed step for attending and for paying."""
    marks = np.arange(0.0, 21.0, 1.0)
    base = np.array([0.0, 2.0, 9.0])[:, None, None, None]                     # the third is beyond recourse
    score = base - 0.5 * (marks[None, :, None, None] - 10) - 1.0 * np.arange(2)[None, None, :, None] - 2.0 * np.arange(2)[None, None, None, :]
    return 1 / (1 + np.exp(-score)), marks


def test_grid_model_exact_minimum_and_dice():
    grid, marks = toy_grid()
    model = R.GridModel(grid, marks, threshold=np.full(3, 0.5))
    cases = pd.DataFrame({"next_mark": [8.2, 6.0, 5.0], "next_absent": [0, 2, 1], "fee_balance": [0.0, 0.5, 0.3]})
    small = R.start_frame(cases, marks)
    assert small["next_mark"].tolist() == [8.0, 6.0, 5.0] and small["attend_all"].tolist() == [1.0, 0.0, 0.0]
    assert small["pay_fees"].tolist() == [1.0, 0.0, 0.0]
    assert model.predict(small).tolist() == [0, 1, 1]                         # the first already attends and has paid
    assert R.exact_minimum(model)[1] == 9.0 and np.isnan(R.exact_minimum(model)[2])
    cf = R.dice_counterfactuals(model, small.iloc[[1, 2]], CFG)
    assert cf["cf_next_mark"].notna().tolist() == [True, False]
    found = cf.iloc[0]
    assert found["cf_next_mark"] >= 9.0 and found["cf_attend_all"] in (0.0, 1.0) and found["cf_pay_fees"] in (0.0, 1.0)
    check = pd.DataFrame({"row": [1.0], "next_mark": [found["cf_next_mark"]], "attend_all": [found["cf_attend_all"]],
                          "pay_fees": [found["cf_pay_fees"]]})
    assert model.predict(check).tolist() == [0]
    # an action that is already taken is not offered for undoing: the first student cannot "un-pay"
    again = R.dice_counterfactuals(R.GridModel(grid, marks, threshold=np.full(3, 0.01)), small.iloc[[0]], CFG)
    assert again["cf_pay_fees"].isna().all() or (again["cf_pay_fees"] == 1).all()


def test_evaluate_cases_and_group_tables():
    grid, marks = toy_grid()
    cases = pd.DataFrame({"case": [0, 1, 2], "student_id": ["a", "b", "c"], "threshold": 0.5, "previous_mark": [8.0, 7.0, np.nan],
                          "next_mark": [8.2, 6.0, 5.0], "next_absent": [0, 2, 1], "fee_balance": [0.0, 0.5, 0.3]})
    factual = np.array([0.2, 0.9, 0.99])
    case = R.evaluate_cases(cases, grid, factual, marks, CFG)
    assert case["below_already"].tolist() == [1.0, 0.0, 0.0]
    assert np.isnan(case.loc[0, "recourse_exists"]) and case["recourse_exists"].tolist()[1:] == [1.0, 0.0]
    assert case["dice_found"].tolist()[1:] == [1.0, 0.0] and case.loc[2, "feasible"] == 0.0
    assert case.loc[1, "mark_gain_needed"] == case.loc[1, "cf_next_mark"] - 7.0
    assert case["observed_gain_limit"].nunique() == 1 and case["observed_gain_limit"].iloc[0] <= 5.0     # gains were 0.2, -1, 5
    assert case.loc[1, "within_observed"] == float(case.loc[1, "mark_gain_needed"] <= case.loc[1, "observed_gain_limit"])
    groups = pd.DataFrame({"student_id": ["a", "b", "c"], "gender": ["female", "female", "male"]})
    values, gaps = R.group_tables(case, groups, dict(attributes=[dict(name="gender", levels=["female", "male"])]), CFG)
    assert set(values["measure"]) == set(R.MEASURES)
    assert gaps.set_index("measure").loc["recourse_exists", "gap"] == -1.0


def test_saved_tables():
    if not (RESULTS_DIR / "recourse_cases.csv").exists():
        pytest.skip("run `python -m stride.explain.recourse` first")
    cfg = X.load_config()["recourse"]
    case = pd.read_csv(RESULTS_DIR / "recourse_cases.csv")
    if "cf_attend_all" not in case.columns:
        pytest.skip("results are from the earlier stand-in version: run `python -m stride.explain.recourse`")
    assert set(case["run"]) == {r["name"] for r in cfg["runs"]} and set(case["checkpoint"]) == {"seq2", "exam"}
    assert (case.loc[case["layer"] == "real", "sem_in_programme"] <= 2).all()
    assert (case["risk"] - case["p"]).abs().max() < 2e-4                      # the unchanged copy is STRIDE's own prediction
    assert set(case["horizon"]) == set(cfg["horizons"]) and set(case.loc[case["horizon"] == "rest", "checkpoint"]) == {"exam"}
    found = case.dropna(subset=["cf_next_mark"])
    assert found["cf_next_mark"].between(0, 20).all() and (found["below_already"] == 0).all()
    assert (found.loc[found["layer"] == "real", "cf_pay_fees"] == 1).all()    # no fee action exists in the real layer
    assert (case.loc[case["feasible"] == 1, "mark_gain_needed"] <= cfg["max_mark_gain"] + 1e-6).all()
    inside = case[case["within_observed"] == 1]
    assert (inside["mark_gain_needed"] <= inside["observed_gain_limit"] + 1e-6).all()
    need = case[case["below_already"] == 0]
    assert ((need["dice_found"] == 1) <= (need["recourse_exists"] == 1)).all()   # DiCE cannot find what the full grid rules out
    assert not (RESULTS_DIR / "recourse_model.csv").exists()                  # the stand-in model is gone


@needs_models
def test_rest_of_semester_changes_both_remaining_assessments(setup):
    ds, table, flags, _, _ = setup
    cases = R.load_cases("semi_flags", table, flags, horizon="rest")
    assert set(cases["checkpoint"]) == {"exam"}
    f = flags[flags["run"] == "semi_flags"].set_index(R.A.ID)["risk_flag"]
    assert all(f[(s, k, "seq1")] == 1 for s, k in cases[["student_id", "sem_in_programme"]].itertuples(index=False))
    sample = cases.iloc[:: max(1, len(cases) // 40)].reset_index(drop=True)
    sample["case"] = np.arange(len(sample))
    original = sample[R.A.ID].merge(table, on=R.A.ID)
    rows, _ = R.stride_inputs(*R.clone_dataset(ds, sample, mark=13.0, attend=True, horizon="rest"))
    assert rows["cur_seq2_mean"].between(12.0, 13.0 + 1e-6).all() and rows["cur_exam_mean"].between(12.0, 13.0 + 1e-6).all()
    assert rows["cur_seq2_absent"].max() == 0 and rows["cur_exam_absent"].max() == 0
    np.testing.assert_allclose(rows["cur_seq1_mean"], original["cur_seq1_mean"], equal_nan=True)     # the past stays
    np.testing.assert_allclose(rows["cum_cgpa"], original["cum_cgpa"], equal_nan=True)
    one, _ = R.stride_inputs(*R.clone_dataset(ds, sample, mark=13.0, attend=True, horizon="next"))   # one ahead: the exam only
    np.testing.assert_allclose(one["cur_seq2_mean"], original["cur_seq2_mean"], equal_nan=True)
