"""Refinement: sensitivity of the thresholds chosen in T21-T23."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.app import dss as D
from stride.explain import breakdown as X
from stride.explain import sensitivity as S


def test_recourse_rows():
    cases = pd.DataFrame({"run": "r", "below_already": [1, 0, 0, 0, 0], "mark_gain_needed": [np.nan, 1.0, 3.5, 5.5, np.nan],
                          "next_mark": [10, 8, 7, 6, 5.0], "previous_mark": [9, 8, 6, 6, np.nan]})
    rows = pd.DataFrame(S.recourse_rows(cases, dict(max_mark_gain=4.0, observed_quantile=0.95)))
    feasible = rows[rows["measure"] == "feasible"].set_index("setting")["value"]
    assert feasible["feasible: at most +2 points"] == 0.25 and feasible["feasible: at most +4 points"] == 0.5
    assert feasible.is_monotonic_increasing and rows["adopted"].sum() == 2          # one adopted gain, one adopted quantile


def test_routing_rows():
    rows = pd.DataFrame({"student_id": list("abcd"), "sem_in_programme": 3, "checkpoint": "seq1", "risk_flag": 1, "anomaly": 0,
                         "fee_share": [0.9, 0.55, 0.1, 0.9]})
    events = rows[["student_id", "sem_in_programme", "checkpoint"]].assign(event_code=[S.ADMIN, S.ADMIN, S.ACADEMIC, S.ACADEMIC])
    out = pd.DataFrame(S.routing_rows(rows, events, dict(run="x", routing=dict(financial_aid_from=0.6, adviser_up_to=0.4))))
    pick = lambda setting, measure: out[(out["setting"] == setting) & (out["measure"] == measure)]["value"].iloc[0]
    assert pick("aid from 0.6, adviser up to 0.4", "fee_leavers_sent_to_aid") == 1.0      # 0.55 -> both, which counts
    assert pick("aid from 0.6, adviser up to 0.4", "academic_leavers_sent_to_adviser") == 0.5
    assert pick("aid from 0.5, adviser up to 0.5", "to_both") == 0.0
    assert out.loc[out["adopted"] == 1, "setting"].unique().tolist() == ["aid from 0.6, adviser up to 0.4"]


def test_adopted_settings_are_in_the_grids():
    full, app = X.load_config(), D.load_config()
    assert (full["flags"]["z_raise"], full["flags"]["z_recover"]) in S.ANOMALY
    assert (app["routing"]["financial_aid_from"], app["routing"]["adviser_up_to"]) in S.ROUTING
    assert full["recourse"]["max_mark_gain"] in S.GAINS and full["recourse"]["observed_quantile"] in S.QUANTILES


def test_saved_table():
    if not (RESULTS_DIR / "design_sensitivity.csv").exists():
        pytest.skip("run `python -m stride.explain.sensitivity` first")
    t = pd.read_csv(RESULTS_DIR / "design_sensitivity.csv")
    assert set(t["analysis"]) == {"anomaly", "routing", "recourse"}
    adopted = t[(t["analysis"] == "anomaly") & (t["adopted"] == 1) & (t["measure"] == "episodes")].set_index("run")["value"]
    episodes = pd.read_csv(RESULTS_DIR / "flags_groups.csv").query("attribute == 'all' and measure == 'recovered'").set_index("run")["n"]
    assert (adopted == episodes.reindex(adopted.index)).all()                             # the adopted row is T21 itself
