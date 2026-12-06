"""T18 follow-up: residual penalty against explanation completeness."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.explain import breakdown as X
from stride.explain import residual_penalty as R


def test_variants_run_from_weakest_to_strongest_penalty():
    cfg = X.load_config()
    v = R.variants("real_flags", cfg)
    assert [label for label, _, _ in v][0] == "tuned" and v[-1] == ("no_residual", "real_flags__no_residual", np.inf)
    penalties = [value for _, _, value in v]
    assert penalties == sorted(penalties) and v[0][1] == "real_flags"
    assert all(name.startswith("real_flags__l2_") for label, name, _ in v if label.startswith("l2_"))


def test_saved_table():
    """The full run; skipped until it has been produced."""
    path = RESULTS_DIR / "residual_penalty.csv"
    if not path.exists():
        pytest.skip("run `python -m stride.explain.residual_penalty all` first")
    cfg = X.load_config()
    t = pd.read_csv(path)
    assert set(t["base"]) == set(cfg["residual_penalty"]["bases"]) and len(t) == 2 * (len(cfg["residual_penalty"]["values"]) + 2)
    for _, g in t.groupby("base"):
        tuned, none = g[g["variant"] == "tuned"].iloc[0], g[g["variant"] == "no_residual"].iloc[0]
        assert tuned["d_auroc"] == 0 and none["residual_share_mean"] == 0 and none["incomplete"] == 0
        assert g["residual_share_mean"].is_monotonic_decreasing          # a stronger penalty shrinks the residual
        assert (g["d_auroc_lo"] <= g["d_auroc"]).all() and (g["d_auroc"] <= g["d_auroc_hi"]).all()
    # the tuned rows repeat T18 and T10
    old = RESULTS_DIR / "l2_tuned"                                       # results with the searched penalty
    summary = pd.read_csv(old / "explanation_summary.csv")
    t18 = summary[(summary["run"] == "real_flags") & (summary["scope"] == "pooled")].iloc[0]
    mine = t[(t["base"] == "real_flags") & (t["variant"] == "tuned")].iloc[0]
    assert mine["incomplete"] == pytest.approx(t18["incomplete_share"], abs=1e-4)
    t10 = pd.read_csv(old / "stride_cv_summary.csv")
    assert mine["auroc"] == pytest.approx(t10[(t10["run"] == "real_flags") & (t10["checkpoint"] == "all")]["auroc"].iloc[0], abs=2e-4)
