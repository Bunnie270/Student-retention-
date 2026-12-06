"""T13: group fairness metrics, gaps, ABROCA and the saved fairness tables."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.eval import accuracy as A
from stride.fairness import groups as G


@pytest.fixture(scope="module")
def cfg():
    return G.load_config()


def test_student_groups(ds, cfg):
    g = G.student_groups(ds, cfg)
    assert len(g) == 4424 and g["student_id"].is_unique
    levels = G.attribute_levels(cfg)
    for attribute, names in levels.items():
        assert set(g[attribute]) <= set(names), attribute
    assert (g["gender"] == "male").sum() == 1556 and (g["international"] == "international").sum() == 110
    assert (g["special_needs"] == "yes").sum() == 51 and (g["marital"] == "single").sum() == 3919
    assert levels["gender x marital"][0] == "female & single"                 # reference = both references


def test_abroca():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    p = y * 0.5 + rng.random(4000)
    assert G.abroca(y, p, y, p) == 0
    half = np.arange(4000) < 2000
    assert G.abroca(y[half], p[half], y[~half], p[~half]) < 0.03              # same model, two random halves
    noise = rng.random(2000)
    assert G.abroca(y[half], p[half], y[~half], noise) > 0.2                  # a useless score for one group
    assert np.isnan(G.abroca(np.zeros(5), np.arange(5.0), y, p))


def test_group_and_gap_metrics():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    flagged = np.array([True, False, True] + [False] * 7)
    m = G.group_metrics(y, p, {0.20: flagged}, ece_bins=2)
    assert m["n"] == 10 and m["events"] == 2 and m["base_rate"] == 0.2
    assert m["flag_rate_top20"] == pytest.approx(0.2) and m["recall_top20"] == 0.5 and m["fnr_top20"] == 0.5
    assert m["calibration_gap"] == pytest.approx(p.mean() - 0.2)
    other = {**m, "fnr_top20": 0.2, "flag_rate_top20": 0.1, "auroc": m["auroc"] - 0.1, "calibration_gap": 0.0}
    gap = G.gap_metrics(other, m, [0.20])
    assert gap["d_fnr_top20"] == pytest.approx(-0.3) and gap["d_flag_rate_top20"] == pytest.approx(-0.1)
    assert gap["d_auroc"] == pytest.approx(-0.1)


def toy(n=1200, seed=0):
    """Two models. `stride` is equally good for everyone; `logreg` is noise for male students."""
    rng = np.random.default_rng(seed)
    students = pd.DataFrame({"student_id": [f"S{i:04d}" for i in range(n)]})
    students["gender"] = np.where(rng.random(n) < 0.4, "male", "female")
    students["international"] = np.where(rng.random(n) < 0.02, "international", "national")
    students["special_needs"], students["marital"] = "no", "single"
    risk = rng.random(n)
    rows = []
    for sem in [1, 2]:
        for ck in A.CHECKPOINTS:
            d = students[["student_id"]].copy()
            d["sem_in_programme"], d["checkpoint"] = sem, ck
            d["y"] = (rng.random(n) < 0.3 * risk).astype(int)
            d["p_stride"] = 0.3 * risk
            d["p_logreg"] = np.where(students["gender"] == "male", rng.random(n) * 0.3, 0.3 * risk)
            rows.append(d)
    pred = pd.concat(rows, ignore_index=True)
    for i, (k, v) in enumerate(zip(A.KEYS, ["default", "real", 1, A.MAIN_LABEL])):
        pred.insert(i, k, v)
    return pred, students


def test_run_on_toy_data(cfg):
    small = {**cfg, "models": ["stride", "logreg"], "bootstrap": {"n": 30, "seed": 1}, "permutation": {"n": 30, "seed": 1},
             "intersections": [["gender", "international"]]}
    pred, students = toy()
    students["gender x international"] = students["gender"] + " & " + students["international"]
    per_group, gaps = G.run(pred, students, small, n_jobs=1)
    assert set(per_group["scope"]) == {"pooled", "checkpoint"}
    pooled = gaps[(gaps["scope"] == "pooled") & (gaps["attribute"] == "gender")].set_index(["model", "metric"])
    assert set(pooled["group"]) == {"male"} and set(pooled["reference"]) == {"female"}
    # the biased model is found: lower AUROC for male students, ABROCA above its noise floor
    bad, fair = pooled.loc[("logreg", "abroca")], pooled.loc[("stride", "abroca")]
    assert bad["value"] > bad["null_p95"] and bad["ci_lo"] > 0.05
    assert fair["value"] < 0.05 and pooled.loc[("stride", "d_auroc"), "ci_lo"] < 0 < pooled.loc[("stride", "d_auroc"), "ci_hi"]
    assert pooled.loc[("logreg", "d_auroc"), "ci_hi"] < 0 and pooled.loc[("logreg", "d_fnr_top20"), "ci_lo"] > 0
    # flags are chosen over all students: the flag rates of the groups average to the capacity
    f = per_group[(per_group["scope"] == "pooled") & (per_group["attribute"] == "gender") &
                  (per_group["model"] == "stride") & (per_group["metric"] == "flag_rate_top20")]
    assert np.average(f["value"], weights=f["n"]) == pytest.approx(0.20, abs=0.002)
    # too few events: kept but marked; and the intersection keeps only cells with enough events
    intl = per_group[(per_group["attribute"] == "international") & (per_group["group"] == "international")]
    assert (intl["enough_events"] == 0).all() and (per_group[per_group["attribute"] == "gender"]["enough_events"] == 1).any()
    cells = set(per_group.loc[per_group["attribute"] == "gender x international", "group"])
    assert cells <= {"female & national", "male & national"}
    again, _ = G.run(pred, students, small, n_jobs=1)
    pd.testing.assert_frame_equal(per_group, again)


def test_audit_attributes_are_not_model_inputs():
    from stride.data.loaders import AUDIT_COLUMNS
    from stride.features.build import FEATURES
    from stride.features.tokens import STATE_NAMES, TOKEN_TYPES
    names = {n for n, *_ in FEATURES} | set(STATE_NAMES) | set(TOKEN_TYPES)
    assert not names & (set(AUDIT_COLUMNS) | {"gender", "nationality", "international", "special_needs", "marital"})


def test_saved_tables(cfg):
    """The full T13 run; skipped until it has been produced."""
    if not (RESULTS_DIR / "fairness_gaps_real.csv").exists():
        pytest.skip("run `python -m stride.fairness.groups` first")
    for layer, semesters in [("real", {0, 1, 2}), ("semi", {0, 3, 4, 5, 6})]:
        groups = pd.read_csv(RESULTS_DIR / f"fairness_groups_{layer}.csv")
        gaps = pd.read_csv(RESULTS_DIR / f"fairness_gaps_{layer}.csv")
        for t in (groups, gaps):
            assert set(t["layer"]) == {layer} and set(t["sem_in_programme"]) <= semesters      # hard rule 3
            assert set(t["model"]) == set(cfg["models"]) and set(t["variant"]) == {"default"}
            assert {"gender", "international", "special_needs", "marital"} <= set(t["attribute"])
        if layer == "real":
            assert set(gaps["fee_flags"]) == {0, 1}                                              # hard rule 4
        assert {"d_fnr_top10", "d_fnr_top20", "d_auroc", "d_calibration_gap", "abroca"} <= set(gaps["metric"])
        a = gaps[gaps["metric"] == "abroca"].dropna(subset=["value"])
        assert (a["value"] >= 0).all() and a["null_p95"].notna().all()
        x = gaps[(gaps["attribute"].str.contains(" x "))]
        assert (x["event_students"] >= cfg["min_events"]).all()                                  # intersections rule
        pooled = gaps[gaps["scope"] == "pooled"]
        assert (pooled["event_students"] <= pooled["events"]).all() and (gaps["students"] <= gaps["n"]).all()
        assert ((gaps["event_students"] >= cfg["min_events"]) >= (gaps["enough_events"] == 1)).all()
        r = groups[groups["metric"].str.startswith("recall")].dropna(subset=["value"])
        assert r["value"].between(0, 1).all()
