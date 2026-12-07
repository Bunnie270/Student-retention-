"""T18: per-prediction breakdown of the logit, residual share and the "explanation incomplete" mark."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.eval import accuracy as A
from stride.explain import breakdown as X
from stride.models import train as T
from stride.models.head import PARTS

HP = dict(lr=0.005, weight_decay=1e-4, dropout=0.0, d_model=32, n_layers=1, hidden=8, residual_l2=0.01, epochs=1)


def test_residual_share():
    parts = pd.DataFrame({"intercept": [-3.0, -3.0, -3.0], "static": [1.0, 0.0, 0.0], "history": [1.0, 0.0, 0.0],
                          "recent": [-1.0, 0.0, 0.0], "momentum": [0.0, 0.0, 0.0], "non_academic": [0.0, 0.0, 0.0],
                          "interaction": [0.0, 0.0, 0.0],
                          "residual": [-1.0, 0.5, 0.0]})
    assert X.residual_share(parts).tolist() == [0.25, 1.0, 0.0]               # signs do not cancel; intercept excluded
    assert set(X.SHARED) == set(PARTS) - {"intercept"} and "residual" not in X.EXPLAINED


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Two seeds of a tiny real-layer run on every 12th student, and its computed breakdown."""
    from stride.data.loaders import load_dataset
    from stride.features.tokens import TokenDataset, build_token_store
    from stride.features.visibility import KEY_COLUMNS
    ws = T.Workspace()
    keep = np.sort(ws.table["student_id"].unique())[::12]
    ws.table = ws.table[ws.table["student_id"].isin(keep)].reset_index(drop=True)
    ws.dataset = TokenDataset(build_token_store(load_dataset(), ws.table[KEY_COLUMNS]), ws.table[KEY_COLUMNS])
    cfg = T.load_config()
    run = next(r for r in cfg["runs"] if r["name"] == "real_flags")
    models = tmp_path_factory.mktemp("models")
    T.cross_validate(ws, run, cfg, hp=HP, seeds=[0, 1], out_dir=models)
    out = tmp_path_factory.mktemp("explain")
    result = X.compute(ws, "real_flags", seeds=[0, 1], artifacts=models, out_dir=out)
    return ws, models, out, result


def test_parts_sum_to_the_models_logit(small):
    ws, models, out, r = small
    pred = T.collect_run("real_flags", "real", out_dir=models)                # per-seed out-of-fold hazards
    table = X.parts_table("real_flags", r, threshold=0.25)
    assert len(table) == len(pred) and set(table["cause"]) == {"dropout"}
    np.testing.assert_allclose(table[PARTS].sum(axis=1), table["logit"], atol=1e-5)
    # per-feature contributions add up to their parts
    assert list(r["part_names"]) == PARTS
    for j, part in enumerate(PARTS):
        members = r["feature_parts"] == part
        if members.any() and part != "recent":                                # recent = summary features + event tokens
            np.testing.assert_allclose(r["features"][:, members, 0].sum(axis=1), r["parts"][:, j, 0], atol=1e-4)
    # the hazard of the averaged logit is close to the average of the per-seed hazards, row by row
    both = table.merge(pred, on=A.ID)
    assert np.corrcoef(both["hazard"], both["p"])[0, 1] > 0.99 and (both["y_x"] == both["y_y"]).all()
    again = X.load("real_flags", out)
    np.testing.assert_array_equal(again["parts"], r["parts"])
    assert int(again["n_seeds"]) == 2 and list(again["causes"]) == ["dropout"]


def test_incomplete_mark_and_summaries(small):
    _, _, _, r = small
    table = X.add_flags(X.parts_table("real_flags", r, threshold=0.25), capacity=0.10)
    assert ((table["residual_share"] > 0.25) == (table["explanation_incomplete"] == 1)).all()
    assert table.groupby(["sem_in_programme", "checkpoint"])["flagged"].mean().between(0.09, 0.12).all()
    summary, groups, quality = X.summary_tables(table)
    pooled = summary[summary["scope"] == "pooled"].iloc[0]
    assert sum(pooled[f"share_{p}"] for p in X.SHARED) == pytest.approx(1.0, abs=1e-3)
    assert pooled["n"] == len(table) and set(summary["scope"]) == {"pooled", "semester", "checkpoint"}
    assert set(groups["group"]) == {"flagged", "not flagged", "drops out", "does not drop out"}
    assert quality["auroc_full"].iloc[0] > 0.8


def test_saved_tables():
    """The full T18 run; skipped until it has been produced."""
    if not (RESULTS_DIR / "explanation_parts.csv").exists():
        pytest.skip("run `python -m stride.explain.breakdown all` first")
    cfg = X.load_config()
    parts = pd.read_csv(RESULTS_DIR / "explanation_parts.csv")
    assert set(parts["run"]) == set(cfg["runs"]) and len(parts) == 143064 + 32025        # two dropout causes in the semi layer
    assert (parts[PARTS].sum(axis=1) - parts["logit"]).abs().max() < 1e-3                 # exact up to the 4 decimals saved
    assert (parts.loc[parts["layer"] == "real", "sem_in_programme"] <= 2).all()
    marked = parts["residual_share"] > cfg["incomplete_threshold"]
    borderline = (parts["residual_share"] - cfg["incomplete_threshold"]).abs() < 1e-4     # rounding in the file
    assert ((marked == (parts["explanation_incomplete"] == 1)) | borderline).all()
    # same rows and nearly the same risk as the T10 predictions
    t10 = pd.read_csv(RESULTS_DIR / "stride_cv_predictions.csv")
    risk = parts.groupby(["run"] + A.ID, as_index=False)["hazard"].sum().merge(t10[["run"] + A.ID + ["p"]], on=["run"] + A.ID)
    assert len(risk) == len(t10) and np.corrcoef(risk["hazard"], risk["p"])[0, 1] > 0.999
    quality = pd.read_csv(RESULTS_DIR / "explanation_quality.csv")
    assert (quality["auroc_without_residual"] <= quality["auroc_full"] + 0.002).all()
