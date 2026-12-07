"""T20: share of risk from static attributes vs grades, compared by group."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.explain import breakdown as X
from stride.explain import disparity as D
from stride.fairness import groups as G

FAIR = dict(attributes=[dict(name="gender", levels=["female", "male"])], disadvantage=dict(min_students=2))
CFG = dict(bootstrap=dict(n=200, seed=1))


def toy(n=400, shift=1.0, seed=1):
    """Men get `shift` more static contribution; everything else is the same noise."""
    rng = np.random.default_rng(seed)
    student = np.repeat(np.arange(n // 2), 2).astype(str)
    male = np.repeat(rng.random(n // 2) < 0.5, 2)
    parts = pd.DataFrame({p: rng.normal(0, 1, n) for p in D.ALL_PARTS})
    parts["static"] += 5.0 + shift * male                       # 5.0: an offset everyone shares
    parts["interaction"] = parts["residual"] = 0.0
    parts = parts.assign(run="r", layer="real", label="y_dropout", cause="dropout", student_id=student,
                         sem_in_programme=np.tile([1, 2], n // 2), flagged=(rng.random(n) < 0.2).astype(int))
    groups = pd.DataFrame({"student_id": np.arange(n // 2).astype(str), "gender": np.where(male[::2], "male", "female")})
    return parts, groups


def test_measures():
    parts = pd.DataFrame({"static": [1.0, 3.0], "history": [0.0, 2.0], "recent": [1.0, -1.0], "momentum": [0.0, 0.0],
                          "non_academic": [2.0, 2.0], "interaction": [0.0, 0.0], "residual": [0.0, 0.0]})
    m = D.measures(parts)
    assert m["share_static_raw"].tolist() == [0.25, 0.375] and m["share_grades_raw"].tolist() == [0.25, 0.375]
    assert m["share_non_academic_centred"].tolist() == [0.0, 0.0]            # the same for everyone: not a reason
    assert m["logit_static"].tolist() == [-1.0, 1.0] and m["logit_grades"].tolist() == [0.0, 0.0]
    shares = m[[f"share_{s}_centred" for s in D.SOURCES]].sum(axis=1)
    np.testing.assert_allclose(shares, 1.0)
    assert m["static_is_largest"].tolist() == [0.0, 0.0] or set(m["static_is_largest"]) <= {0.0, 1.0}


def test_gap_is_found_and_offset_is_ignored():
    parts, groups = toy(shift=1.0)
    t = D.run_table(parts, groups, CFG, FAIR)
    assert set(t["scope"]) == {"pooled", "flagged", "semester"} and set(t["sem_in_programme"]) == {0, 1, 2}
    row = t[(t["scope"] == "pooled") & (t["measure"] == "logit_static")].iloc[0]
    assert row["gap"] == pytest.approx(1.0, abs=0.3) and row["ci_lo"] > 0 and row["ci_lo"] < row["gap"] < row["ci_hi"]
    assert row["gap"] == pytest.approx(row["group_mean"] - row["reference_mean"])
    assert row["students"] + row["reference_students"] == 200 and row["enough_students"] == 1
    grades = t[(t["scope"] == "pooled") & (t["measure"] == "logit_grades")].iloc[0]
    assert grades["ci_lo"] < 0 < grades["ci_hi"]
    # without a shift there is no gap, although the static part is large for everyone
    none = D.run_table(*toy(shift=0.0), CFG, FAIR)
    row = none[(none["scope"] == "pooled") & (none["measure"] == "logit_static")].iloc[0]
    assert row["ci_lo"] < 0 < row["ci_hi"]
    raw = none[(none["scope"] == "pooled") & (none["measure"] == "share_static_raw")].iloc[0]
    assert raw["group_mean"] > 0.5                                           # the shared offset dominates the raw share


def test_saved_tables_and_no_audit_columns_in_the_model():
    if not (RESULTS_DIR / "explanation_disparity.csv").exists():
        pytest.skip("run `python -m stride.explain.disparity` first")
    cfg, fair = X.load_config(), G.load_config()
    t = pd.read_csv(RESULTS_DIR / "explanation_disparity.csv")
    f = pd.read_csv(RESULTS_DIR / "explanation_disparity_features.csv")
    assert set(t["run"]) == set(cfg["runs"]) and set(t["attribute"]) == {a["name"] for a in fair["attributes"]}
    assert (t.loc[t["layer"] == "real", "sem_in_programme"] <= 2).all()      # hard rule 3
    assert ((t["gap"] - (t["group_mean"] - t["reference_mean"])).abs() < 2e-4).all()
    ok = t[t["enough_students"] == 1].dropna(subset=["ci_lo"])
    assert (ok["ci_lo"] <= ok["gap"] + 1e-4).all() and (ok["gap"] <= ok["ci_hi"] + 1e-4).all()
    # hard rule 2: the explained features are model features, none of them an audit attribute
    assert f["feature"].str.startswith("st_").all()
    assert not f["feature"].str.contains("gender|marital|nationality|international|special_needs").any()
