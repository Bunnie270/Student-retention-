"""Final holdout test: the code path is checked on a pretend holdout made of development students."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.eval import accuracy as A
from stride.eval import holdout as H
from stride.models import baselines as B
from stride.models import train as T


@pytest.fixture(scope="module")
def pretend():
    """Every 10th development student; fold 0 plays the holdout. The real holdout students are left out."""
    from stride.data.loaders import load_dataset
    from stride.features.tokens import TokenDataset, build_token_store
    from stride.features.visibility import KEY_COLUMNS
    ws = T.Workspace()
    real_holdout = set(ws.table.loc[ws.table["fold"] == HOLDOUT_FOLD, "student_id"])
    dev = np.sort(ws.table.loc[ws.table["fold"] != HOLDOUT_FOLD, "student_id"].unique())[::10]
    ws.table = ws.table[ws.table["student_id"].isin(dev)].reset_index(drop=True)
    ws.table["fold"] = ws.table["fold"].replace(0, HOLDOUT_FOLD)
    ws.dataset = TokenDataset(build_token_store(load_dataset(), ws.table[KEY_COLUMNS]), ws.table[KEY_COLUMNS])
    cfg = T.load_config()
    run = next(r for r in cfg["runs"] if r["name"] == "real_flags")
    pred = H.predict_all(ws, cfg, B.load_config(), runs=[run], seeds=[0], models=["logreg"])
    return ws, pred, real_holdout


def test_trained_on_development_predicted_on_holdout(pretend):
    ws, pred, real_holdout = pretend
    held = ws.table[(ws.table["fold"] == HOLDOUT_FOLD) & (ws.table["layer"] == "real")]
    assert len(pred) == len(held) and set(pred["student_id"]) == set(held["student_id"])
    assert not set(pred["student_id"]) & real_holdout                        # the test itself never touches the real holdout
    assert (pred["fold"] == HOLDOUT_FOLD).all() and set(pred["variant"]) == {"holdout"} and set(pred["label"]) == {A.MAIN_LABEL}
    assert pred[["p_stride", "p_logreg"]].notna().all().all() and pred["p_stride"].between(0, 1).all()
    both = pred.merge(held[A.ID + ["y_dropout"]], on=A.ID)
    assert (both["y"] == both["y_dropout"]).all()
    from stride.eval.metrics import auroc
    assert auroc(pred["y"].to_numpy(), pred["p_stride"].to_numpy()) > 0.85 and auroc(pred["y"].to_numpy(), pred["p_logreg"].to_numpy()) > 0.85


def test_runs_only_once(tmp_path, monkeypatch):
    marker = tmp_path / "holdout_predictions.csv"
    marker.write_text("used")
    monkeypatch.setattr(H, "PREDICTIONS", marker)
    with pytest.raises(SystemExit, match="already been used"):
        H.main()


def test_saved_results():
    if not H.PREDICTIONS.exists():
        pytest.skip("the holdout has not been evaluated")
    pred = pd.read_csv(H.PREDICTIONS)
    assert (pred["fold"] == HOLDOUT_FOLD).all() and pred["student_id"].nunique() == 885
    cv = pd.read_csv(RESULTS_DIR / "stride_cv_predictions.csv")
    assert not set(pred["student_id"]) & set(cv["student_id"])               # disjoint from every cross-validated prediction
    side = pd.read_csv(RESULTS_DIR / "holdout_vs_cv.csv")
    assert set(side["model"]) == {"stride", "logreg", "ebm", "catboost"} and set(side["layer"]) == {"real", "semi"}
    for layer in ("real", "semi"):
        assert set(pd.read_csv(RESULTS_DIR / f"accuracy_holdout_{layer}.csv")["layer"]) == {layer}
