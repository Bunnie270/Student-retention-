"""T16: probes that try to recover audit attributes from model inputs and representations."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.fairness import proxy as P
from stride.fairness.groups import load_config
from stride.models import train as T


@pytest.fixture(scope="module")
def cfg():
    c = load_config()
    return {**c, "proxy": {**c["proxy"], "bootstrap_n": 40}}


def test_probe_finds_a_planted_proxy_and_nothing_in_noise(cfg):
    rng = np.random.default_rng(0)
    n = 1500
    y = rng.integers(0, 2, n)
    fold = rng.integers(0, 5, n)
    planted = np.column_stack([rng.normal(size=n), y + rng.normal(0, 0.7, n), rng.normal(size=n)])
    noise = rng.normal(size=(n, 3))
    for kind in P.PROBES:
        found = P.auroc_with_interval(y, [P.probe(planted, y, fold, kind, cfg)], 40, 1)
        nothing = P.auroc_with_interval(y, [P.probe(noise, y, fold, kind, cfg)], 40, 1)
        assert found["auroc"] > 0.8 and found["ci_lo"] > 0.75
        assert nothing["ci_lo"] < 0.5 < nothing["ci_hi"]
    # a nonlinear proxy: only the boosted probe finds it
    ring = np.column_stack([np.where(y == 1, 2.0, 0.3) * np.sign(rng.normal(size=n)) + rng.normal(0, 0.3, n)])
    assert P.auroc_with_interval(y, [P.probe(ring, y, fold, "gbm", cfg)], 20, 1)["auroc"] > 0.9
    assert P.auroc_with_interval(y, [P.probe(ring, y, fold, "logreg", cfg)], 20, 1)["auroc"] < 0.65


def test_probe_predictions_are_out_of_fold(cfg):
    """A feature that is the student's row number cannot be learned across folds."""
    n = 600
    y = np.random.default_rng(1).integers(0, 2, n)
    fold = np.arange(n) % 5
    memorise = np.arange(n, dtype=float).reshape(-1, 1)
    assert P.auroc_with_interval(y, [P.probe(memorise, y, fold, "gbm", cfg)], 20, 1)["auroc"] < 0.6


def test_feature_sets(cfg):
    from stride.models.baselines import modelling_table
    table = modelling_table()
    for sem in [1, 4]:
        rows = table[(table["sem_in_programme"] == sem) & (table["checkpoint"] == "exam")]
        sets = P.feature_sets(rows, cfg)
        assert set(sets["features_no_fee"]) == set(sets["features"]) - set(cfg["proxy"]["fee_features"])
        assert set(sets["static"]) | set(sets["academic"]) | set(sets["fee"]) <= set(sets["features"])
        assert not set(sets["static"]) & set(sets["academic"]) and all(c.startswith("st_") for c in sets["static"])
        assert "ck_semester" not in sets["features"]                           # constant within a checkpoint
        expected_fee = 2 if sem == 1 else 7                                    # only the two flags exist in semesters 1-2
        assert len(sets["fee"]) == expected_fee


def test_run_settings():
    assert P.run_settings("real_flags")["fee_flags"] is True
    no_tokens = P.run_settings("semi_flags__no_non_academic")
    assert "fee_due" in no_tokens["drop_token_types"] and no_tokens["exclude_families"] == ["non_academic"]


@pytest.mark.skipif(not any((T.ARTIFACTS / "real_flags").glob("*.pt")), reason="trained models not on disk")
def test_saved_tables():
    """The full T16 run; skipped until it has been produced."""
    if not (RESULTS_DIR / "proxy_probe_real.csv").exists():
        pytest.skip("run `python -m stride.fairness.proxy` first")
    real, semi = pd.read_csv(RESULTS_DIR / "proxy_probe_real.csv"), pd.read_csv(RESULTS_DIR / "proxy_probe_semi.csv")
    assert set(real["sem_in_programme"]) == {1, 2} and set(semi["sem_in_programme"]) == {3, 4, 5, 6}     # hard rule 3
    inputs = {"features", "features_no_fee", "static", "academic", "fee", "risk_score", "representation", "representation_no_fee"}
    for table in (real, semi):
        assert set(table["input"]) == inputs and set(table["probe"]) == set(P.PROBES)
        assert set(table["attribute"]) == set(P.TARGETS)
        assert table["auroc"].between(0, 1).all() and (table["ci_lo"] <= table["ci_hi"]).all()
        rep = table[table["input"].str.startswith("representation")]
        assert rep["auroc_sd_models"].notna().all() and (rep["n_inputs"] == 32).all()
    headline = real[(real["sem_in_programme"] == 1) & (real["attribute"] == "gender")]
    assert (headline["students"] == 3539).all() and (headline["positives"] == 1225).all()
