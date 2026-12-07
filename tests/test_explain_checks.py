"""T19: faithfulness (deletion of events) and stability of the top reasons."""
import numpy as np
import pandas as pd
import pytest
import torch

from stride import RESULTS_DIR
from stride.eval import accuracy as A
from stride.explain import breakdown as X
from stride.explain import checks as C
from stride.models import train as T

HP = dict(lr=0.005, weight_decay=1e-4, dropout=0.0, d_model=32, n_layers=1, hidden=8, residual_l2=0.01, epochs=1)
CFG = dict(delete=[1, 2], top_k=3, seed=7, capacity=0.10, bootstrap=dict(n=50, seed=7))


def test_pick_takes_the_highest_valid_slots():
    score = torch.tensor([[0.1, 0.9, 0.5, 0.7], [0.3, 0.2, 0.8, 0.0]])
    valid = torch.tensor([[True, True, True, False], [True, False, False, False]])
    assert C.pick(score, valid, 2).tolist() == [[False, True, True, False], [True, False, False, False]]
    assert C.pick(score, valid, 1).tolist() == [[False, True, False, False], [True, False, False, False]]


def test_agreement_measures():
    a = np.array([[5.0, -4.0, 3.0, 0.1, 0.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
    b = np.array([[4.0, -5.0, 0.2, 3.0, 0.0], [5.0, 4.0, 3.0, 2.0, 1.0]])
    assert C.jaccard_top(a, a, 3).tolist() == [1.0, 1.0]
    assert C.jaccard_top(a, b, 3).tolist() == [0.5, 0.2]              # 2 of 4 shared; 1 of 5 shared
    assert C.same_first(a, b).tolist() == [0.0, 0.0] and C.same_first(a, a).tolist() == [1.0, 1.0]
    np.testing.assert_allclose(C.spearman_rows(a, a), 1.0)
    assert C.spearman_rows(a, b)[1] == pytest.approx(-1.0)
    # centring removes an offset that every row shares
    shifted = C.centred(a + np.array([10.0, 0, 0, 0, 0]))
    np.testing.assert_allclose(shifted, C.centred(a))


def test_other_student_and_cluster_interval():
    keys = pd.DataFrame({"student_id": list("abcabc"), "time": [0, 0, 0, 1, 1, 1]})
    partner = C.other_student(keys, seed=1)
    assert (partner != np.arange(6)).all() and (keys["time"].to_numpy()[partner] == keys["time"]).all()
    values = np.array([1.0, 1.0, 3.0, 3.0, np.nan])
    lo, hi = C.cluster_ci(values, np.array(["a", "a", "b", "b", "c"]), 200, 0)
    assert 1.0 <= lo <= hi <= 3.0 and lo < 2.0 < hi


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Two seeds of a tiny real-layer run on every 12th student, its breakdown (T18) and its checks."""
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
    out = tmp_path_factory.mktemp("checks")
    breakdown = X.compute(ws, "real_flags", seeds=[0, 1], artifacts=models, out_dir=out)
    return ws, models, breakdown, C.compute(ws, "real_flags", CFG, seeds=[0, 1], artifacts=models, out_dir=out), out


def test_reasons_agree_with_the_breakdown(small):
    _, _, b, r, out = small
    assert (r["keys"] == b["keys"]).all() and list(r["causes"]) == ["dropout"]
    names = list(r["reason_names"])
    n_features = len(b["feature_names"])
    assert names[:n_features] == list(b["feature_names"]) and all(n.startswith("event:") for n in names[n_features:])
    reasons = r["reasons"].mean(axis=0)[..., 0]                               # seed average, [N, R]
    np.testing.assert_allclose(reasons[:, :n_features], b["features"][..., 0], atol=1e-5)
    # the summary features of the current term and the events by type add up to the `recent` part
    recent = [i for i, p in enumerate(b["feature_parts"]) if p == "recent"] + list(range(n_features, len(names)))
    part = b["parts"][:, list(b["part_names"]).index("recent"), 0]
    np.testing.assert_allclose(reasons[:, recent].sum(axis=1), part, atol=1e-4)
    again = C.load("real_flags", out)
    np.testing.assert_array_equal(again["reasons"], r["reasons"])


def test_deletion_effects(small):
    ws, models, _, r, _ = small
    e = r["effects"]                                                          # [seeds, N, causes, deleted, 4]
    assert e.shape[:1] + e.shape[2:] == (2, 1, 2, 4)
    for mi, m in enumerate(CFG["delete"]):
        used = ~np.isnan(e[0, :, 0, mi, 0])
        assert (used == (r["n_events"] > m)).all()                            # only rows with more than m events
        # the top events were chosen by stated size, so they state at least as much as random ones on average
        assert np.abs(e[:, used, 0, mi, 1]).mean() >= np.abs(e[:, used, 0, mi, 3]).mean()
    assert np.nanmax(np.abs(e[..., 0])) > 0                                   # hiding events changes predictions


def test_deleted_events_are_hidden_and_nothing_else_changes(small):
    ws, models, _, r, _ = small
    _, data = X.run_data(ws, "real_flags")
    rows = np.flatnonzero(data.fold == 0)[:40]
    model, prep = X.load_model(models / "seed0_fold0.pt", data.n_causes)
    batch = data.dataset.batch(data.position[rows])
    tab = {k: v[rows] for k, v in prep.transform(data.rows).items()}
    with torch.no_grad():
        out = model(batch, tab)
        contrib, valid = C.current_term(out, batch)
        assert (valid.sum(dim=1) == batch["token_mask"][torch.arange(len(rows)), batch["sem"] - 1].sum(dim=1)).all()
        np.testing.assert_allclose(contrib.sum(dim=1)[:, 0] + out["feature_contrib"][:, [p == "recent" for p in model.head.feature_parts]].sum(dim=1)[:, 0],
                                   out["parts"]["recent"][:, 0], atol=1e-5)
        nothing = model(C.delete_tokens(batch, torch.zeros_like(valid)), tab)
        np.testing.assert_allclose(nothing["logit"], out["logit"], atol=1e-6)
        drop = C.pick(contrib[:, :, 0].abs(), valid, 1)
        less = C.delete_tokens(batch, drop)
        assert (batch["token_mask"].sum() - less["token_mask"].sum()) == drop.sum() == valid.any(dim=1).sum()
        earlier = torch.arange(batch["token_mask"].shape[1])[None, :] < (batch["sem"] - 1)[:, None]
        assert (less["token_mask"][earlier] == batch["token_mask"][earlier]).all()   # earlier terms untouched
        after = model(less, tab)
        for part in ["static", "history", "momentum", "non_academic", "intercept"]:  # tabular parts do not move
            np.testing.assert_allclose(after["parts"][part], out["parts"][part], atol=1e-6)


def test_tables(small):
    _, _, _, r, _ = small
    faith = C.faithfulness_table("real_flags", r, CFG)
    assert set(faith["checkpoint"]) == {"all"} | set(A.CHECKPOINTS) and set(faith["deleted"]) == {1, 2}
    whole = faith[faith["checkpoint"] == "all"]
    assert (whole["n"] == [(r["n_events"] > m).sum() for m in CFG["delete"]]).all()
    assert (faith["difference_lo"] <= faith["difference"]).all() and (faith["difference"] <= faith["difference_hi"]).all()
    seeds = C.seed_table("real_flags", r, CFG)
    assert set(seeds["scope"]) == {"all", "flagged", "not flagged"} and seeds["top_overlap"].between(0, 1).all()
    assert seeds.loc[seeds["scope"] == "all", "n"].iloc[0] == len(r["keys"])
    assert (seeds["vs_average_top_overlap"] >= seeds["top_overlap"] - 1e-9).all()      # the average sits between the seeds
    steps = C.checkpoint_table("real_flags", r, CFG)
    keys = C.frame("real_flags", r)
    expected = keys.merge(keys.assign(time=keys["time"] - 1), on=["student_id", "time"])
    assert steps.loc[steps["scope"] == "all", "n"].iloc[0] == len(expected)
    assert steps.loc[steps["scope"] == "transition", "n"].sum() == len(expected)
    assert "sem1 exam -> sem2 seq1" in set(steps["transition"]) and not steps["transition"].str.contains("sem3").any()


def test_saved_tables():
    """The full T19 run; skipped until it has been produced."""
    if not (RESULTS_DIR / "explanation_faithfulness.csv").exists():
        pytest.skip("run `python -m stride.explain.checks all` first")
    cfg = X.load_config()
    faith = pd.read_csv(RESULTS_DIR / "explanation_faithfulness.csv")
    seeds = pd.read_csv(RESULTS_DIR / "explanation_stability_seeds.csv")
    steps = pd.read_csv(RESULTS_DIR / "explanation_stability_checkpoints.csv")
    for table in (faith, seeds, steps):
        assert set(table["run"]) == set(cfg["runs"])
    assert set(faith["deleted"]) == set(cfg["checks"]["delete"])
    real = steps[(steps["layer"] == "real") & (steps["scope"] == "transition")]
    assert not real["transition"].str.contains("sem3|sem4|sem5|sem6").any()            # hard rule 3: layers apart
    assert seeds["top_overlap"].between(0, 1).all() and steps["top_overlap"].between(0, 1).all()
