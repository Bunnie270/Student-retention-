"""Experiment on the value of the sequence encoder: only the residual penalty differs from the final model."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.models import encoder_value as E
from stride.models import train as T


def test_only_the_residual_penalty_differs():
    cfg = T.load_config()
    for layer in ("real", "semi"):
        final, free = T.tuned(layer, cfg), E.free_settings(layer, cfg)
        assert set(final) == set(free)
        assert {k for k in final if final[k] != free[k]} == {"residual_l2"}
        assert free["residual_l2"] == T.searched(layer, cfg)["residual_l2"] < final["residual_l2"] == 0.25
    assert cfg["head"]["current_features"] is True                             # the current-term features stay in the head
    assert E.MODELS != T.ARTIFACTS                                             # the final models are not overwritten


def test_paired_difference_and_scopes():
    rng = np.random.default_rng(0)
    students = np.repeat(np.arange(300), 2)
    y = (rng.random(600) < 0.2).astype(int)
    good, noise = y + rng.normal(0, 0.5, 600), rng.normal(0, 1, 600)
    d = E.paired_difference(students, y, noise, good, 200, 1)
    assert d["d_auroc"] > 0.2 and d["d_auroc_lo"] > 0 and d["d_auroc_lo"] < d["d_auroc"] < d["d_auroc_hi"] and d["d_auprc_lo"] > 0
    same = E.paired_difference(students, y, good, good, 50, 1)
    assert same["d_auroc"] == 0 and same["d_auroc_lo"] == same["d_auroc_hi"] == 0
    frame = pd.DataFrame({"sem_in_programme": [1, 1, 2, 2], "checkpoint": ["seq1", "exam", "seq1", "exam"]})
    names = [name for name, _ in E.scopes(frame)]
    assert names == ["all checkpoints", "semester 1, after the exam", "semester 1", "semester 2"]
    assert [name for name, _ in E.scopes(frame.assign(sem_in_programme=[3, 3, 4, 4]))] == ["all checkpoints", "semester 3", "semester 4"]


def test_saved_table():
    if not (RESULTS_DIR / "encoder_value.csv").exists():
        pytest.skip("run `python -m stride.models.encoder_value all` first")
    t = pd.read_csv(RESULTS_DIR / "encoder_value.csv")
    assert set(t["run"]) == set(E.load_config()["runs"])
    assert ((t["d_auroc"] - (t["auroc_free"] - t["auroc_final"])).abs() < 2e-4).all()
    assert (t["d_auroc_lo"] <= t["d_auroc"] + 1e-4).all() and (t["d_auroc"] <= t["d_auroc_hi"] + 1e-4).all()
    assert (t.loc[t["layer"] == "real", "scope"].str.contains("semester [3-6]") == False).all()    # hard rule 3
    whole = t[t["scope"] == "all checkpoints"]
    assert (whole["incomplete_final"] == 0).all()                              # the final model's explanations are complete
