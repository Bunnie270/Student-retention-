"""T14: first-flag timing of eventual dropouts and its comparison by group."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.eval import accuracy as A
from stride.fairness import delay as D
from stride.fairness.groups import load_config


def flags_frame(rows):
    """rows: (student, semester, checkpoint, flagged)."""
    f = pd.DataFrame(rows, columns=["student_id", "sem_in_programme", "checkpoint", "m_top10"])
    return f


def test_first_flags():
    rows = []
    plan = {"A": (2, [0, 0, 0, 1, 0, 1]),      # exits in semester 2, first flagged at checkpoint 4
            "B": (1, [0, 0, 0]),               # never flagged
            "C": (2, [1, 0, 0, 0, 0, 0])}      # flagged at the very first checkpoint only
    for student, (exit_sem, flags) in plan.items():
        for i, flagged in enumerate(flags):
            rows.append((student, i // 3 + 1, A.CHECKPOINTS[i % 3], flagged))
    exit_sem = pd.Series({s: e for s, (e, _) in plan.items()})
    d = D.first_flags(flags_frame(rows), "m_top10", exit_sem, start_sem=1)
    assert d.loc["A", ["first", "warning", "delay", "never_flagged"]].tolist() == [4, 3, 4, 0]
    assert d.loc["B", ["warning", "delay", "never_flagged", "flagged_at_first"]].tolist() == [0, 4, 1, 0] and np.isnan(d.loc["B", "first"])
    assert d.loc["C", ["first", "warning", "flagged_at_first"]].tolist() == [1, 6, 1]
    # a window that starts later ignores the earlier flag
    late = D.first_flags(flags_frame(rows), "m_top10", exit_sem[["A", "C"]], start_sem=2)
    assert late.loc["A", ["first", "warning"]].tolist() == [1, 3] and late.loc["C", "never_flagged"] == 1
    with pytest.raises(ValueError):
        D.first_flags(flags_frame(rows[:-1]), "m_top10", exit_sem, start_sem=1)      # a checkpoint is missing


def test_standardised_gap_removes_exit_semester_mix():
    # warning is 1 for exit semester 1 and 4 for exit semester 2, identically in both groups;
    # group a leaves later on average, so the raw gap is positive and the standardised gap is zero
    exit_sem = np.array([1, 2, 2, 2, 1, 1, 1, 2])
    values = np.where(exit_sem == 1, 1.0, 4.0)
    a = np.array([True] * 4 + [False] * 4)
    assert values[a].mean() - values[~a].mean() > 1
    assert D.standardised_gap(values, a, ~a, exit_sem) == 0


def test_compare_and_curve():
    rng = np.random.default_rng(0)
    n = 400
    d = pd.DataFrame({"exit_sem": 2, "checkpoints": 6}, index=[f"S{i}" for i in range(n)])
    group = pd.Series(np.where(rng.random(n) < 0.5, "male", "female"), index=d.index)
    d["first"] = np.where(group == "male", 5.0, 2.0)                           # men are flagged three checkpoints later
    d.loc[d.index[:20], "first"] = np.nan
    d["never_flagged"] = d["first"].isna().astype(float)
    d["warning"] = (6 - d["first"] + 1).fillna(0)
    d["delay"] = d["first"].fillna(7)
    d["flagged_at_first"] = (d["first"] == 1).astype(float)
    per_group, gaps = D.compare(d, group, ["female", "male"], {"n": 100, "seed": 1}, min_events=30)
    g = pd.DataFrame(gaps).set_index(["measure", "gap"])
    w = g.loc[("warning", "raw")]
    assert w["value"] == pytest.approx(-3, abs=0.4) and w["ci_hi"] < -2 and w["reference"] == "female"
    assert g.loc[("warning", "standardised_by_exit_semester"), "value"] == pytest.approx(w["value"])
    assert pd.DataFrame(per_group)["dropouts"].sum() == n * len(D.MEASURES) and g["enough_events"].eq(1).all()
    curve = D.detection_curve(d, group).set_index(["group", "checkpoints_before_exit"])["share_flagged"]
    assert curve["female", 5] > 0.9 and curve["male", 5] == 0 and curve["male", 2] > 0.9
    assert (curve.groupby(level=0).diff().dropna() <= 1e-12).all()             # fewer are flagged the earlier we look


def test_flag_table_uses_capacity_over_all_students():
    pred = pd.DataFrame({"student_id": [f"S{i}" for i in range(50)] * 2, "sem_in_programme": 1,
                         "checkpoint": ["seq1"] * 50 + ["seq2"] * 50, "p_stride": np.tile(np.linspace(0, 1, 50), 2)})
    for i, (k, v) in enumerate(zip(A.KEYS, ["default", "real", 1, A.MAIN_LABEL])):
        pred.insert(i, k, v)
    flags = D.flag_table(pred, ["stride"], [0.10])
    assert flags.groupby("checkpoint")["stride_top10"].sum().tolist() == [5, 5]
    assert set(flags.loc[flags["stride_top10"].astype(bool), "student_id"]) == {f"S{i}" for i in range(45, 50)}


def test_saved_tables():
    """The full T14 run; skipped until it has been produced."""
    if not (RESULTS_DIR / "detection_delay_gaps_real.csv").exists():
        pytest.skip("run `python -m stride.fairness.delay` first")
    cfg = load_config()
    real = pd.read_csv(RESULTS_DIR / "detection_delay_real.csv")
    semi = pd.read_csv(RESULTS_DIR / "detection_delay_semi.csv")
    gaps = pd.read_csv(RESULTS_DIR / "detection_delay_gaps_real.csv")
    assert set(real["cohort"]) == {"real"} and set(semi["cohort"]) == {"semi", "semi_from_start"}      # hard rule 3
    assert set(real["fee_flags"]) == {0, 1} and set(real["model"]) == set(cfg["models"])               # hard rule 4
    everyone = real[(real["attribute"] == "all") & (real["measure"] == "never_flagged")]
    assert (everyone["dropouts"] == 520).all() and everyone["value"].between(0, 1).all()
    # at the same capacity a looser flag (20%) never warns later than a tighter one (10%)
    w = real[(real["attribute"] == "all") & (real["measure"] == "warning")].pivot_table(
        index=["flag_label", "fee_flags", "model"], columns="capacity", values="value")
    assert (w[0.20] >= w[0.10]).all()
    assert {"raw", "standardised_by_exit_semester"} == set(gaps["gap"]) and {"gender", "marital"} <= set(gaps["attribute"])
    small = gaps[gaps["attribute"].isin(["international", "special_needs"])]
    assert (small["enough_events"] == 0).all()
    curve = pd.read_csv(RESULTS_DIR / "detection_curve_real.csv")
    assert curve["share_flagged"].between(0, 1).all() and set(curve["model"]) == {"stride"}
