"""T22: recourse with DiCE on future-actionable values only."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.explain import breakdown as X
from stride.explain import recourse as R
from stride.features.build import FEATURES
from stride.features.leakage import check_feature_names

CFG = dict(total_cfs=3, sample_size=300, seed=1, max_mark_gain=4.0, min_students=1, capacity=0.1, bootstrap=dict(n=50, seed=1))


class Rule:
    """A stand-in model: risk falls with the next mark, rises with absences, unpaid fees and a frozen burden."""

    def predict_proba(self, X_):
        mark = X_["cur_exam_mean"].fillna(X_["cur_seq2_mean"]).fillna(0).to_numpy()      # the latest mark there is
        score = X_["burden"].to_numpy() - 0.5 * (mark - 10) + 1.0 * (X_["cur_seq2_absent"].fillna(0) + X_["cur_exam_absent"].fillna(0)).to_numpy() \
            + 2.0 * X_["na_fee_balance_ratio"].fillna(0).to_numpy()
        p = 1 / (1 + np.exp(-score))
        return np.column_stack([1 - p, p])


def toy_rows():
    rows = pd.DataFrame({"student_id": list("abcd"), "sem_in_programme": 3, "checkpoint": ["seq2", "seq2", "exam", "seq2"],
                         "cur_units": 5.0, "cur_seq1_mean": [9.0, 9.0, 8.0, 9.0], "cur_seq2_mean": [8.0, 8.0, 7.0, 8.0],
                         "cur_exam_mean": [np.nan, np.nan, 6.0, np.nan], "cur_seq1_absent": 0.0,
                         "cur_seq2_absent": [0.0, 1.0, 0.0, 0.0], "cur_exam_absent": [np.nan, np.nan, 0.0, np.nan],
                         "na_fee_balance_ratio": [0.0, 0.5, 0.0, 0.0], "burden": [0.0, 0.0, 1.0, 9.0]})
    columns = ["cur_seq1_mean", "cur_seq2_mean", "cur_exam_mean", "cur_seq1_absent", "cur_seq2_absent", "cur_exam_absent",
               "na_fee_balance_ratio", "burden"]
    return rows, columns


def test_derived_features_are_left_out_and_audit_never_enters():
    names = [name for name, *_ in FEATURES]
    assert set(R.DERIVED) <= set(names)
    kept = [n for n in names if n not in R.DERIVED]
    check_feature_names(kept)                                                # raises on an audit column
    assert {"cur_seq2_mean", "cur_exam_mean", "cur_seq2_absent", "cur_exam_absent", "na_fee_balance_ratio"} <= set(kept)
    assert not {"cur_avg", "mom_current_minus_cgpa", "dev_own_baseline_z"} & set(kept)


def test_only_the_next_assessment_and_the_fee_balance_change():
    rows, columns = toy_rows()
    model = R.RecourseModel(Rule(), rows, columns, threshold=np.full(4, 0.5))
    small = R.small_frame(rows)
    assert small["next_mark"].tolist() == [8.0, 8.0, 6.0, 8.0] and small["fee_balance"].tolist() == [0.0, 0.5, 0.0, 0.0]
    np.testing.assert_allclose(model.risk(small), Rule().predict_proba(rows[columns])[:, 1])   # factual = the model itself
    assert model.predict(small).tolist() == [1, 1, 1, 1]
    # the exam row: writing a new mark touches cur_exam_mean only; the Seq1 and Seq2 marks stay as they were
    changed = small.assign(next_mark=20.0)
    before = model.frozen.copy()
    model.risk(changed)
    pd.testing.assert_frame_equal(model.frozen, before)                      # the lookup table is never modified
    assert model.risk(changed)[2] < model.risk(small)[2]
    # all units missed: there is no mark, whatever DiCE proposes
    none = small.assign(next_absent=5.0, next_mark=20.0)
    assert model.risk(none)[0] == pytest.approx(Rule().predict_proba(rows.assign(cur_seq2_mean=np.nan, cur_seq2_absent=5.0)[columns])[0, 1])
    # a threshold above the risk means "not flagged"
    assert R.RecourseModel(Rule(), rows, columns, threshold=np.full(4, 0.9999999)).predict(small).tolist() == [0, 0, 0, 0]


def test_exact_scan_and_dice_agree_on_the_toy():
    rows, columns = toy_rows()
    model = R.RecourseModel(Rule(), rows, columns, threshold=np.full(4, 0.5))
    small = R.small_frame(rows)
    scan = R.exact_scan(model, small)
    assert scan[0] == 10.5 and scan[1] == 10.5 and scan[2] == 12.5 and np.isnan(scan[3])     # d: frozen burden, no recourse
    cf = R.dice_counterfactuals(model, small, CFG)
    assert cf["cf_next_mark"].notna().tolist() == [True, True, True, False]
    assert (cf["cf_next_mark"].dropna() >= scan[:3] - 0.5).all() and (cf["cf_next_mark"].dropna() <= 20).all()
    assert (cf["cf_fee_balance"].dropna() <= small["fee_balance"][:3] + 1e-9).all()         # fees can only be paid down
    assert (cf["cf_next_absent"].dropna() <= 5).all()
    valid = cf.dropna().rename(columns=lambda c: c[3:]).assign(row=[0.0, 1.0, 2.0])
    assert model.predict(valid[["row"] + R.ACTIONABLE]).tolist() == [0, 0, 0]


def test_group_tables():
    case = pd.DataFrame({"student_id": [str(i) for i in range(40)], "below_already": 0.0, "recourse_exists": 1.0,
                         "dice_found": 1.0, "feasible": [1.0] * 20 + [0.0] * 20, "mark_needed": 12.0,
                         "mark_gain_needed": [2.0] * 20 + [6.0] * 20})
    groups = pd.DataFrame({"student_id": case["student_id"], "gender": ["female"] * 20 + ["male"] * 20})
    values, gaps = R.group_tables(case, groups, dict(attributes=[dict(name="gender", levels=["female", "male"])]), CFG)
    gap = gaps.set_index("measure")
    assert gap.loc["feasible", "gap"] == -1.0 and gap.loc["mark_gain_needed", "gap"] == 4.0 and gap.loc["feasible", "enough"] == 1
    assert values[(values["attribute"] == "all") & (values["measure"] == "feasible")]["value"].iloc[0] == 0.5


def test_saved_tables():
    if not (RESULTS_DIR / "recourse_cases.csv").exists():
        pytest.skip("run `python -m stride.explain.recourse` first")
    cfg = X.load_config()["recourse"]
    case = pd.read_csv(RESULTS_DIR / "recourse_cases.csv")
    assert set(case["run"]) == {r["name"] for r in cfg["runs"]} and set(case["checkpoint"]) == {"seq2", "exam"}
    assert (case.loc[case["layer"] == "real", "sem_in_programme"] <= 2).all()
    found = case.dropna(subset=["cf_next_mark"])
    assert found["cf_next_mark"].between(0, 20).all() and (found["cf_next_absent"] <= found["units"] + 1e-6).all()
    assert (found["cf_fee_balance"] <= found["fee_balance"] + 1e-4).all() and (found["below_already"] == 0).all()
    assert (case.loc[case["feasible"] == 1, "mark_gain_needed"] <= cfg["max_mark_gain"] + 1e-6).all()
