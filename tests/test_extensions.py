"""Head-extension experiment: current-term features and interaction terms."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.models import extensions as E
from stride.models import head as H
from stride.models import train as T


def test_variants_set_the_extensions_explicitly():
    cfg, base = E.load_config(), {"name": "real_flags", "layer": "real", "fee_flags": True}
    runs = {v["name"]: E.variant_run(base, v) for v in cfg["variants"]}
    assert runs["current"]["current_features"] is True and "overrides" not in runs["current"]
    assert runs["interactions"]["current_features"] is False and runs["interactions"]["overrides"] == {"n_interactions": 10}
    assert runs["both"]["current_features"] is True and runs["both"]["name"] == "real_flags__both"


def test_current_features_switch():
    without, with_ = H.head_feature_columns(), H.head_feature_columns(current_features=True)
    extra = set(with_) - set(without)
    assert len(extra) == 11 and all(c.startswith("cur_") for c in extra)
    assert T.load_config()["head"]["current_features"] is True              # the adopted setting


def test_select_pairs_finds_a_planted_interaction():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 6))
    y = ((x[:, 1] * x[:, 4] > 0.3) | (rng.random(4000) < 0.05)).astype(int)
    x[rng.random(x.shape) < 0.02] = np.nan
    assert H.select_pairs(x, y, 3)[0] in [(1, 4), (4, 1)]


def test_saved_table():
    path = RESULTS_DIR / "head_extensions.csv"
    if not path.exists():
        pytest.skip("run `python -m stride.models.extensions all` first")
    t = pd.read_csv(path)
    assert set(t["model"]) == {"base", "current", "interactions", "both", "logreg", "ebm", "catboost"}
    base = t[t["model"] == "base"]
    assert (base[["d_auroc", "d_auprc", "d_recall_top10"]] == 0).all().all()
    assert set(t["scope"]) == {"all", "sem1_exam"} and (t.loc[t["scope"] == "sem1_exam", "events"] == 176).all()
    assert (t["d_auprc_lo"] <= t["d_auprc"]).all() and (t["d_auprc"] <= t["d_auprc_hi"]).all()
