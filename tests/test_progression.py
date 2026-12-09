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
    assert run["keep_features"] == ["mom_seq2_minus_seq1"]                     # within the current semester: present, not past
    availability = {name: rule for name, _, _, rule, *_ in FEATURES}
    assert "completed" not in availability["mom_seq2_minus_seq1"] and "previous" not in availability["mom_seq2_minus_seq1"]
    left = set(STATE_NAMES) - set(run["drop_state"])
    assert left == {"cur_units", "cur_retake_units", "cur_units_missing", "cur_retake_units_missing"}
    assert P.MODELS != T.ARTIFACTS


def test_one_model_per_semester():
    base = next(r for r in T.load_config()["runs"] if r["name"] == "semi_flags")
    runs = P.semester_runs(base, 5, CFG)
    assert runs["full"]["name"] == "semi_flags__sem5_full" and "exclude_families" not in runs["full"]
    assert runs["no_history"]["exclude_families"] == CFG["exclude_families"]
    assert runs["full"]["exclude_students"] == runs["no_history"]["exclude_students"] == "not_sem5"   # the same rows for both
    table = pd.DataFrame({"layer": ["real", "real", "semi", "semi"], "sem_in_programme": [1, 2, 3, 4]})
    assert P.semesters(table, "real") == [2] and P.semesters(table, "semi") == [3, 4]                 # semester 1 has no history


def test_saved_table():
    if not (RESULTS_DIR / "progression_value.csv").exists():
        pytest.skip("run `python -m stride.models.progression all` first")
    t = pd.read_csv(RESULTS_DIR / "progression_value.csv")
    assert set(t["run"]) == set(CFG["runs"]) and t["sem_in_programme"].min() == 2
    assert (t.loc[t["layer"] == "real", "sem_in_programme"] == 2).all() and (t.loc[t["layer"] == "semi", "sem_in_programme"] >= 3).all()
    assert ((t["d_auroc"] - (t["auroc_no_history"] - t["auroc_full"])).abs() < 2e-4).all()
    assert (t["d_auroc_lo"] <= t["d_auroc"] + 1e-4).all() and (t["d_auroc"] <= t["d_auroc_hi"] + 1e-4).all()
