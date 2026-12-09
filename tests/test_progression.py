"""Refinement: the value of the earlier semesters' academic record, semester by semester."""
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.features.build import FEATURES
from stride.features.tokens import STATE_NAMES
from stride.models import progression as P
from stride.models import train as T
from stride.models.head import head_feature_columns

CFG = P.load_config()


def test_the_reduced_model_sees_the_present_but_not_the_academic_past():
    base = next(r for r in T.load_config()["runs"] if r["name"] == "real_flags")
    run = P.without_history(base, CFG)
    assert run["name"] == "real_flags__no_academic_history" and run["layer"] == base["layer"] and run["fee_flags"] == base["fee_flags"]
    family = {name: fam for name, fam, *_ in FEATURES}
    kept = head_feature_columns(run["exclude_families"], True, True)
    assert not {family[c] for c in kept} & set(CFG["exclude_families"])
    assert {"static", "current_term", "real_fee_flags"} <= {family[c] for c in kept}
    assert not [c for c in kept if c.startswith(("cum_", "pm_", "rec_", "mom_", "dev_"))]
    left = set(STATE_NAMES) - set(run["drop_state"])
    assert left == {"cur_units", "cur_retake_units", "cur_units_missing", "cur_retake_units_missing"}
    assert P.MODELS != T.ARTIFACTS


def test_saved_table():
    if not (RESULTS_DIR / "progression_value.csv").exists():
        pytest.skip("run `python -m stride.models.progression all` first")
    t = pd.read_csv(RESULTS_DIR / "progression_value.csv")
    assert set(t["run"]) == set(CFG["runs"])
    assert (t.loc[t["layer"] == "real", "sem_in_programme"] <= 2).all() and (t.loc[t["layer"] == "semi", "sem_in_programme"] >= 3).all()
    assert ((t["d_auroc"] - (t["auroc_no_history"] - t["auroc_full"])).abs() < 2e-4).all()
    first = t[(t["sem_in_programme"] == 1) & (t["label"] == "y_dropout")].iloc[0]
    assert abs(first["d_auroc"]) < 0.01                                        # no earlier record in semester 1: the models agree
