"""T12: accuracy metrics, bootstrap intervals, and the saved accuracy tables."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from stride import RESULTS_DIR
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.eval import accuracy as A
from stride.eval import metrics as M


@pytest.fixture(scope="module")
def cfg():
    return A.load_config()


def test_auroc_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.round(y * 0.3 + rng.random(500), 1)                               # with ties
    assert M.auroc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert np.isnan(M.auroc(np.zeros(5), np.arange(5)))


def test_fast_metrics_match_reference_implementations():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 2000)
    for p in [y * 0.3 + rng.random(2000), np.round(y * 0.3 + rng.random(2000), 1), np.zeros(2000)]:
        assert M.auprc(y, p) == pytest.approx(average_precision_score(y, p), abs=1e-12)
        t = M.reliability_table(y, p, 10)
        assert M.ece(y, p) == pytest.approx(np.sum(t["n"] * np.abs(t["mean_predicted"] - t["observed"])) / 2000, abs=1e-12)
        group = rng.integers(0, 5, 2000)
        slow = np.zeros(2000, dtype=bool)
        for g in range(5):
            rows = np.flatnonzero(group == g)
            slow[rows[np.argsort(-p[rows], kind="stable")[:int(np.ceil(0.1 * len(rows)))]]] = True
        assert (M.flag_top(p, group, 0.1) == slow).all()
    yy = np.where(rng.random((400, 3)) < 0.1, 1.0, 0.0)
    yy[np.cumsum(yy, axis=1) - yy > 0] = np.nan                               # not at risk after the event
    hazard = np.where(np.isnan(yy), np.nan, np.round(np.nan_to_num(yy) * 0.2 + rng.random((400, 3)), 1))
    s = M.survival_arrays(yy, hazard, np.array([1, 2, 3]))
    assert M.td_c_index(s) == pytest.approx(M.td_c_index_sksurv(s), abs=1e-12)


def test_ece_and_reliability():
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)
    assert M.ece(y, p) < 0.02                                                # calibrated
    assert M.ece(y, p / 2) == pytest.approx(0.25, abs=0.02)                  # risks halved: off by p / 2 on average
    t = M.reliability_table(y, p, 10)
    assert len(t) == 10 and t["n"].sum() == 20000 and t["mean_predicted"].is_monotonic_increasing
    zeros = M.reliability_table(np.array([0, 1, 0, 1]), np.zeros(4), 2)      # ties do not break the bins
    assert list(zeros["n"]) == [2, 2]


def test_recall_at_capacity():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0])
    p = np.linspace(1, 0, 20)
    one = np.zeros(20, dtype=int)
    assert M.flag_top(p, one, 0.10).sum() == 2 and M.recall_at_capacity(y, p, one, 0.10) == 0.5
    assert M.recall_at_capacity(y, p, one, 0.95) == 1.0
    # capacity applies within each checkpoint: the low-risk checkpoint still gets its share of flags
    group = np.repeat([0, 1], 10)
    flagged = M.flag_top(p, group, 0.20)
    assert flagged[:10].sum() == 2 and flagged[10:].sum() == 2
    assert np.isnan(M.recall_at_capacity(np.zeros(20), p, one, 0.1))


def survival_example():
    # 4 students, semesters 1-2. A drops out in 1, B in 2, C and D stay.
    y = np.array([[1, np.nan], [0, 1], [0, 0], [0, 0]])
    good = np.array([[0.9, np.nan], [0.2, 0.8], [0.1, 0.1], [0.05, 0.2]])
    return y, good, np.array([1, 2])


def test_survival_arrays():
    y, hazard, semesters = survival_example()
    s = M.survival_arrays(y, hazard, semesters)
    assert s["event"].tolist() == [True, True, False, False]
    assert s["time"].tolist() == [1, 2, 2.5, 2.5]                            # survivors censored after the layer
    np.testing.assert_allclose(s["survival"][0], [0.1, 0.1])                 # carried forward after leaving
    np.testing.assert_allclose(s["survival"][1], [0.8, 0.8 * 0.2])


def test_td_c_index_and_integrated_brier():
    y, good, semesters = survival_example()
    s = M.survival_arrays(y, good, semesters)
    assert M.td_c_index(s) == 1.0
    bad = M.survival_arrays(y, 1 - np.nan_to_num(good, nan=0.5), semesters)
    assert M.td_c_index(bad) == 0.0
    assert M.td_c_index(M.survival_arrays(y, np.where(np.isnan(y), np.nan, 0.3), semesters)) == 0.5   # all ties
    # no censoring before the end, so the Brier score at semester k is the plain mean squared error
    expected = np.mean([np.mean((s["survival"][:, j] - (s["time"] > k)) ** 2) for j, k in enumerate(semesters)])
    assert M.integrated_brier(s) == pytest.approx(expected, abs=1e-9)
    assert M.integrated_brier(s) < M.integrated_brier(bad)
    assert M.td_c_index(s, np.array([1, 2, 3])) == 1.0 and np.isnan(M.td_c_index(s, np.array([2, 3])))   # no dropout: undefined


def toy_predictions(n=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        risk = rng.random()
        for sem in [1, 2]:
            for ck in A.CHECKPOINTS:
                rows.append(dict(student_id=f"S{i:04d}", sem_in_programme=sem, checkpoint=ck, risk=risk))
    d = pd.DataFrame(rows)
    drop = d.groupby("student_id")["risk"].transform("first") > 0.8
    d["y"] = (drop & (d["sem_in_programme"] == 2)).astype(int)
    d["p_stride"] = (d["risk"] * 0.5).clip(0, 1)
    d["p_logreg"] = rng.random(len(d))
    for i, (k, v) in enumerate(zip(A.KEYS, ["default", "real", 1, A.MAIN_LABEL])):
        d.insert(i, k, v)
    return d.drop(columns="risk")


def test_evaluate_on_toy_data(cfg):
    small = {**cfg, "models": ["stride", "logreg"], "bootstrap": {"n": 40, "seed": 1}}
    pred = toy_predictions()
    table, diffs = A.evaluate(pred, small, n_jobs=1)
    assert set(table["scope"]) == {"pooled", "checkpoint", "checkpoint_type"}
    assert len(table[table["scope"] == "checkpoint"].drop_duplicates(["sem_in_programme", "checkpoint"])) == 6
    pooled = table[(table["scope"] == "pooled")].set_index(["model", "metric"])
    assert pooled.loc[("stride", "auroc"), "value"] > 0.75 > pooled.loc[("logreg", "auroc"), "value"]
    ok = table.dropna(subset=["value"])
    assert ((ok["ci_lo"] <= ok["value"] + 1e-9) & (ok["value"] <= ok["ci_hi"] + 1e-9)).mean() > 0.95
    semester_1 = table[(table["scope"] == "checkpoint") & (table["sem_in_programme"] == 1) & (table["metric"] == "auroc")]
    assert semester_1["value"].isna().all()                                  # no events there: undefined, not zero
    d = diffs[(diffs["scope"] == "pooled") & (diffs["metric"] == "auroc")].iloc[0]
    assert d["comparison"] == "stride_minus_logreg" and d["ci_lo"] > 0
    assert d["value"] == pytest.approx(pooled.loc[("stride", "auroc"), "value"] - pooled.loc[("logreg", "auroc"), "value"], abs=2e-5)
    assert set(table.loc[table["scope"] == "checkpoint_type", "metric"]) == set(A.SURVIVAL_METRICS)
    again, _ = A.evaluate(pred, small, n_jobs=1)
    pd.testing.assert_frame_equal(table, again)                              # fixed seed


def test_default_predictions_cover_every_run():
    pred = A.default_predictions()
    assert len(pred) == 143064 and not pred.duplicated(A.KEYS + A.ID).any()
    assert pred[[f"p_{m}" for m in ["stride", "logreg", "ebm", "catboost"]]].notna().all().all()
    assert (pred["fold"] != HOLDOUT_FOLD).all()
    assert len(pred.groupby(A.KEYS)) == 6


def test_saved_tables(cfg):
    """The full T12 run; skipped until it has been produced."""
    if not (RESULTS_DIR / "accuracy_real.csv").exists():
        pytest.skip("run `python -m stride.eval.accuracy evaluate` first")
    real, semi = pd.read_csv(RESULTS_DIR / "accuracy_real.csv"), pd.read_csv(RESULTS_DIR / "accuracy_semi.csv")
    assert set(real["layer"]) == {"real"} and set(semi["layer"]) == {"semi"}          # hard rule 3
    assert set(real["sem_in_programme"]) <= {0, 1, 2} and set(semi["sem_in_programme"]) <= {0, 3, 4, 5, 6}
    for table in (real, semi):
        assert set(table["model"]) == set(cfg["models"])
        assert set(table["variant"]) == {"default", "no_forced", "no_curricular_missing"}
        assert {"auroc", "auprc", "brier", "ece", "recall_top10", "recall_top20", "td_c_index", "integrated_brier"} == set(table["metric"])
        ok = table.dropna(subset=["value"])
        assert (ok["ci_lo"] <= ok["ci_hi"]).all()
        # ECE cannot go below zero, so resampling noise pushes it up: when it is nearly zero its
        # percentile interval can lie just above the point value. Every other metric is inside.
        rest = ok[ok["metric"] != "ece"]
        assert ((rest["ci_lo"] <= rest["value"] + 1e-6) & (rest["value"] <= rest["ci_hi"] + 1e-6)).all()
        ece = ok[ok["metric"] == "ece"]
        assert (ece["value"] <= ece["ci_hi"] + 1e-6).all() and (ece["ci_lo"] - ece["value"]).max() < 0.001
    assert set(real.loc[real["variant"] == "default", "fee_flags"]) == {0, 1}          # hard rule 4
    # the headline number agrees with the T10 summary
    summary = pd.read_csv(RESULTS_DIR / "stride_cv_summary.csv")
    t10 = summary[(summary["run"] == "real_flags") & (summary["sem_in_programme"] == 1) & (summary["checkpoint"] == "exam")]
    mine = real[(real["variant"] == "default") & (real["fee_flags"] == 1) & (real["label"] == "y_dropout") &
                (real["scope"] == "checkpoint") & (real["sem_in_programme"] == 1) & (real["checkpoint"] == "exam") &
                (real["model"] == "stride") & (real["metric"] == "auroc")]
    assert mine["value"].iloc[0] == pytest.approx(t10["auroc"].iloc[0], abs=1e-4)
    # sensitivity runs contain none of the excluded students
    from stride.data.loaders import load_dataset
    ds = load_dataset()
    sens = pd.read_csv(RESULTS_DIR / "sensitivity_cv_predictions.csv")
    forced = set(ds.outcomes.loc[ds.outcomes["forced"] == 1, "student_id"])
    missing = set(ds.students.loc[ds.students["curricular_missing"] == 1, "student_id"])
    assert not set(sens.loc[sens["variant"] == "no_forced", "student_id"]) & forced
    assert not set(sens.loc[sens["variant"] == "no_curricular_missing", "student_id"]) & missing
    assert (sens["fold"] != HOLDOUT_FOLD).all()
    assert (RESULTS_DIR / "figures" / "reliability_real.png").exists()
