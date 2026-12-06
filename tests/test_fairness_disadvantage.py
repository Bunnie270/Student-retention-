"""T15: group gap in predicted risk at equal current-term performance, and its trend."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.eval import accuracy as A
from stride.fairness import disadvantage as D
from stride.fairness.groups import load_config


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    return {**c, "models": ["stride"], "bootstrap": {"n": 60, "seed": 1}}


def test_bands():
    values = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan, 10.0, 20.0])
    by = pd.Series([1, 1, 1, 1, 1, 2, 2])
    assert D.bands(values, by, 2).tolist() == [1, 1, 2, 2, 0, 1, 2]           # within checkpoint; missing = 0


def test_stratified_gap():
    # two cells; in each the group is 1.0 above the reference; the plain means differ by much more
    value = np.array([1.0, 2.0, 2.0, 11.0, 11.0, 10.0])
    cell = np.array([0, 0, 0, 1, 1, 1])
    in_group = np.array([0, 1, 1, 1, 1, 0])
    gap, weight = D.stratified_gap(value, np.ones(6), cell, in_group, 2)
    assert gap.tolist() == [1.0, 1.0] and weight.tolist() == [3.0, 3.0]
    # a cell with only one group gets no weight
    gap, weight = D.stratified_gap(value, np.ones(6), cell, np.array([0, 1, 1, 1, 1, 1]), 2)
    assert weight.tolist() == [3.0, 0.0]


def toy(widening: float, n=1500, seed=0):
    """Risk depends on the current mark; men get an extra `widening` x (semester - 1) on top."""
    rng = np.random.default_rng(seed)
    male = rng.random(n) < 0.4
    rows = []
    for sem in [3, 4, 5, 6]:
        for ck in A.CHECKPOINTS:
            mark = rng.normal(12, 3, n) - 2.0 * male                           # men have lower marks
            risk = np.clip(0.5 - 0.03 * mark + widening * (sem - 3) * male, 0.01, 0.99)
            rows.append(pd.DataFrame({"student_id": [f"S{i:04d}" for i in range(n)], "sem_in_programme": sem, "checkpoint": ck,
                                      "cur_avg": mark, "cum_cgpa": mark + rng.normal(0, 1, n), "p_stride": risk,
                                      "y": (rng.random(n) < np.clip(0.5 - 0.03 * mark, 0, 1)).astype(int)}))
    frame = pd.concat(rows, ignore_index=True)
    group = pd.Series(np.where(male, "male", "female"), index=[f"S{i:04d}" for i in range(n)])
    return frame, group


def table(frame, group, cfg):
    rows = pd.DataFrame(D.evaluate(frame, group, ["female", "male"], cfg, np.random.SeedSequence(3)))
    return rows.set_index(["adjustment", "source", "measure", "sem_in_programme"])


def test_no_gap_at_equal_performance_when_risk_depends_on_marks_only(cfg):
    frame, group = toy(widening=0.0)
    t = table(frame, group, cfg)
    raw = t.loc[("none", "stride", "gap", 3)]
    adjusted = t.loc[("current_term", "stride", "gap", 3)]
    assert raw["value"] > 0.04 and raw["ci_lo"] > 0                             # lower marks -> higher risk
    assert abs(adjusted["value"]) < 0.01                                        # ...and nothing beyond that
    trend = t.loc[("current_term", "stride", "trend_per_semester", 0)]
    assert trend["ci_lo"] < 0 < trend["ci_hi"]
    assert t.loc[("none", "stride", "gap", 3), "students"] + t.loc[("none", "stride", "gap", 3), "reference_students"] == 1500


def test_widening_gap_is_detected(cfg):
    frame, group = toy(widening=0.03)
    t = table(frame, group, cfg)
    gaps = [t.loc[("current_term", "stride", "gap", s), "value"] for s in [3, 4, 5, 6]]
    assert gaps == sorted(gaps) and gaps[-1] == pytest.approx(0.09, abs=0.015)
    trend = t.loc[("current_term", "stride", "trend_per_semester", 0)]
    assert trend["value"] == pytest.approx(0.03, abs=0.005) and trend["ci_lo"] > 0.02
    # the outcome does not depend on gender at equal marks, so the model's gap is all "excess"
    excess = t.loc[("current_term", "stride_minus_observed", "gap", 6)]
    assert excess["ci_lo"] > 0 and abs(t.loc[("current_term", "observed", "gap", 6), "value"]) < 0.04


def test_saved_tables():
    """The full T15 run; skipped until it has been produced."""
    if not (RESULTS_DIR / "cumulative_disadvantage_real.csv").exists():
        pytest.skip("run `python -m stride.fairness.disadvantage` first")
    cfg = load_config()
    real = pd.read_csv(RESULTS_DIR / "cumulative_disadvantage_real.csv")
    semi = pd.read_csv(RESULTS_DIR / "cumulative_disadvantage_semi.csv")
    assert set(real["sem_in_programme"]) == {0, 1, 2} and set(semi["sem_in_programme"]) == {0, 3, 4, 5, 6}   # hard rule 3
    assert set(real["fee_flags"]) == {0, 1} and set(real["adjustment"]) == set(D.ADJUSTMENTS)                  # hard rule 4
    sources = set(cfg["models"]) | {"observed"} | {f"{m}_minus_observed" for m in cfg["models"]}
    assert set(real["source"]) == sources == set(semi["source"])
    gender = real[real["attribute"] == "gender"]
    assert (gender["students"] == 1225).all() and (gender["reference_students"] == 2314).all()   # development students
    assert (gender["enough_students"] == 1).all()
    assert (real.loc[real["attribute"] == "special_needs", "enough_students"] == 0).all()
    ok = real.dropna(subset=["value"])
    assert ((ok["ci_lo"] <= ok["value"] + 1e-6) & (ok["value"] <= ok["ci_hi"] + 1e-6)).mean() > 0.99
    # in the real layer the trend over two semesters is the semester-2 gap minus the semester-1 gap
    key = ["fee_flags", "label", "attribute", "group", "adjustment", "source"]
    wide = real.pivot_table(index=key, columns=["measure", "sem_in_programme"], values="value")
    np.testing.assert_allclose(wide[("trend_per_semester", 0)], wide[("gap", 2)] - wide[("gap", 1)], atol=3e-5)
