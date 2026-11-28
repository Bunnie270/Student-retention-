"""T10: STRIDE training loop, student batches, cross-validation outputs."""
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.models import train as T

HP = dict(lr=0.005, weight_decay=1e-4, dropout=0.0, d_model=32, n_layers=1, hidden=8, residual_l2=0.01, epochs=3)


@pytest.fixture(scope="module")
def cfg():
    return T.load_config()


@pytest.fixture(scope="module")
def ws():
    """A workspace restricted to every 12th student, to keep fits fast."""
    from stride.data.loaders import load_dataset
    from stride.features.tokens import TokenDataset, build_token_store
    from stride.features.visibility import KEY_COLUMNS
    w = T.Workspace()
    keep = np.sort(w.table["student_id"].unique())[::12]
    w.table = w.table[w.table["student_id"].isin(keep)].reset_index(drop=True)
    keys = w.table[KEY_COLUMNS]
    w.dataset = TokenDataset(build_token_store(load_dataset(), keys), keys)
    return w


def test_run_data(ws):
    real, semi = ws.run("r", "real"), ws.run("s", "semi")
    assert real.n_causes == 1 and semi.n_causes == 3
    assert set(real.event.tolist()) == {0, 1} and set(semi.event.tolist()) == {0, 1, 2, 3}
    # event numbering follows CAUSES: semi 1 = academic, 2 = admin, 3 = graduation
    names = semi.rows["event"].to_numpy()
    for k, cause in enumerate(T.CAUSES["semi"], start=1):
        assert (names[semi.event.numpy() == k] == cause).all()
    assert (real.rows["sem_in_programme"] <= 2).all() and (semi.rows["sem_in_programme"] >= 3).all()
    assert (ws.table.iloc[real.position]["student_id"].to_numpy() == real.rows["student_id"].to_numpy()).all()
    no_flags = ws.run("r", "real", fee_flags=False)
    assert set(real.columns) - set(no_flags.columns) == {"flag_debtor", "flag_tuition_up_to_date"}
    assert real.dropout_positions == [0] and semi.dropout_positions == [0, 1]


def test_run_data_two_semester_label(ws):
    semi, h = ws.run("s", "semi"), ws.run("h", "semi", label=T.HORIZON_LABEL)
    assert h.causes == ["dropout_h"] and h.n_causes == 1 and h.dropout_positions == [0]
    assert len(h.rows) < len(semi.rows) and h.rows["y_dropout_h"].notna().all()
    assert (h.event.numpy() == h.rows["y_dropout_h"].to_numpy()).all() and set(h.event.tolist()) == {0, 1}
    assert (ws.table.iloc[h.position]["student_id"].to_numpy() == h.rows["student_id"].to_numpy()).all()
    real = ws.run("h", "real", label=T.HORIZON_LABEL)
    assert len(real.rows) == (ws.table["layer"] == "real").sum()             # always observed in semesters 1-2


def test_student_batches(ws):
    data = ws.run("s", "semi")
    idx = np.flatnonzero(data.fold != HOLDOUT_FOLD)
    batches = T.student_batches(data, idx, 128, np.random.default_rng(0))
    assert sorted(np.concatenate(batches).tolist()) == idx.tolist()           # every row exactly once
    sids = data.rows["student_id"].to_numpy()
    owners = [set(sids[b]) for b in batches]
    assert sum(len(o) for o in owners) == len(set(sids[idx]))                 # no student is split
    assert np.median([len(b) for b in batches]) == pytest.approx(128, rel=0.35)


@pytest.mark.parametrize("layer", ["real", "semi"])
def test_fit_learns_and_predicts(ws, cfg, layer):
    data = ws.run("t", layer)
    train = np.flatnonzero((data.fold != 0) & (data.fold != HOLDOUT_FOLD))
    valid = np.flatnonzero(data.fold == 0)
    seen = []
    model, prep, tab, history = T.fit(data, train, HP, cfg, seed=0, valid=valid,
                                      on_epoch=lambda e, v: seen.append((e, v)))
    assert len(history) == 3 and [e for e, _ in seen] == [1, 2, 3]
    assert history["train_nll"].iloc[-1] < history["train_nll"].iloc[0]
    h, logit = T.predict(model, data, tab, valid)
    assert h.shape == (len(valid), data.n_causes) and np.isfinite(logit).all()
    assert (h > 0).all() and (h.sum(axis=1) < 1).all()
    from sklearn.metrics import roc_auc_score
    y = np.isin(data.event[valid].numpy(), [i + 1 for i in data.dropout_positions])
    assert roc_auc_score(y, h[:, data.dropout_positions].sum(axis=1)) > 0.85
    # prediction does not depend on how rows are batched
    h2, _ = T.predict(model, data, tab, valid, rows_per_batch=64)
    np.testing.assert_allclose(h, h2, atol=1e-5)


def test_fit_is_reproducible(ws, cfg):
    data = ws.run("t", "real")
    train = np.flatnonzero((data.fold != 0) & (data.fold != HOLDOUT_FOLD))[:1500]
    a = T.fit(data, train, {**HP, "epochs": 1}, cfg, seed=3)[3]
    b = T.fit(data, train, {**HP, "epochs": 1}, cfg, seed=3)[3]
    assert a["train_nll"].iloc[0] == pytest.approx(b["train_nll"].iloc[0], abs=1e-6)


def test_overrides_reach_the_model(cfg):
    encoder, head = T.model_configs(cfg, HP, {"use_state_token": False, "use_residual": False})
    assert encoder["use_state_token"] is False and head["use_residual"] is False
    assert encoder["d_model"] == 32 and encoder["d_feedforward"] == 64 and head["hidden"] == 8
    assert "residual_l2" not in head


def test_cross_validate_and_collect(ws, cfg, tmp_path):
    run = {"name": "tiny", "layer": "real", "fee_flags": False}
    T.cross_validate(ws, run, cfg, hp={**HP, "epochs": 1}, seeds=[0, 1], out_dir=tmp_path)
    files = sorted(p.name for p in tmp_path.glob("*.csv"))
    assert len(files) == 10 and (tmp_path / "seed1_fold4.pt").exists()
    stamp = (tmp_path / "seed0_fold0.csv").stat().st_mtime
    T.cross_validate(ws, run, cfg, hp={**HP, "epochs": 1}, seeds=[0, 1], out_dir=tmp_path)   # resumes: nothing redone
    assert (tmp_path / "seed0_fold0.csv").stat().st_mtime == stamp
    pred = T.collect_run("tiny", "real", out_dir=tmp_path)
    data = ws.run("tiny", "real", False)
    dev = data.rows[data.fold != HOLDOUT_FOLD]
    assert len(pred) == len(dev) and not pred.duplicated(T.ID_COLUMNS).any()
    assert {"p", "p_seed0", "p_seed1", "y", "label"} <= set(pred.columns) and set(pred["label"]) == {"y_dropout"}
    np.testing.assert_allclose(pred["p"], pred[["p_seed0", "p_seed1"]].mean(axis=1), atol=1e-5)
    merged = pred.merge(dev[T.ID_COLUMNS + ["y_dropout"]], on=T.ID_COLUMNS)
    assert (merged["y"] == merged["y_dropout"]).all()
    summary = T.summarise(pred)
    assert (summary["n_seeds"] == 2).all() and summary.loc[summary["checkpoint"] == "all", "auroc"].iloc[0] > 0.8
    saved = torch.load(tmp_path / "seed0_fold0.pt", weights_only=False)
    assert saved["run"] == run and "state_dict" in saved and saved["prep"].names


def test_saved_results_are_complete(cfg):
    """The full T10 run: 5 seeds x 5 folds for every run; skipped until it has been produced."""
    path = RESULTS_DIR / "stride_cv_predictions.csv"
    if not path.exists():
        pytest.skip("run `python -m stride.models.train all` first")
    pred = pd.read_csv(path)
    assert set(pred["run"]) == {r["name"] for r in cfg["runs"]}
    seeds = [f"p_seed{s}" for s in cfg["train"]["seeds"]]
    assert pred[seeds + ["p"]].notna().all().all() and pred["p"].between(0, 1).all()
    assert not pred.duplicated(["run"] + T.ID_COLUMNS).any() and (pred["fold"] != HOLDOUT_FOLD).all()
    baseline = pd.read_csv(RESULTS_DIR / "baseline_cv_predictions.csv")
    for r in cfg["runs"]:                                    # same rows and labels as the comparison models
        label = "y_dropout" if r.get("label", "event") == "event" else r["label"]
        name = f"{r['layer']}_{'flags' if r['fee_flags'] else 'noflags'}_{label}"
        mine, theirs = pred[pred["run"] == r["name"]], baseline[baseline["run"] == name]
        a = mine.merge(theirs, on=T.ID_COLUMNS)
        assert len(a) == len(mine) == len(theirs) > 0, r["name"]
        assert (a["y_x"] == a["y_y"]).all() and set(mine["label"]) == {label}
    for layer in ["real", "semi"]:
        with open(CONFIGS_DIR / f"stride_best_{layer}.yaml") as f:
            best = yaml.safe_load(f)
        assert best["n_trials"] <= 30 and 1 <= best["hyperparameters"]["epochs"] <= cfg["train"]["max_epochs"]
