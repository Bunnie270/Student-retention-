"""T11: the ablation plan, what each ablation removes, and the ablation table."""
import numpy as np
import pandas as pd
import pytest
import torch

from stride import RESULTS_DIR
from stride.features.build import FEATURES
from stride.features.tokens import STATE_NAMES, TOKEN_TYPES, TYPE_ID
from stride.models import ablations as A
from stride.models import train as T

HP = dict(lr=0.005, weight_decay=1e-4, dropout=0.0, d_model=32, n_layers=1, hidden=8, residual_l2=0.01, epochs=1)
FAMILIES = {family for _, family, *_ in FEATURES}


@pytest.fixture(scope="module")
def cfgs():
    return A.load_config(), T.load_config()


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


def test_config_names_exist(cfgs):
    cfg, stride_cfg = cfgs
    assert len(cfg["ablations"]) == 6                                        # the six of CLAUDE.md T11
    assert set(cfg["bases"]) <= {r["name"] for r in stride_cfg["runs"]}
    for a in cfg["ablations"]:
        assert set(a.get("exclude_families", [])) <= FAMILIES
        assert set(a.get("drop_token_types", [])) <= set(TOKEN_TYPES[1:])
        assert set(a.get("drop_state", [])) <= set(STATE_NAMES)
        assert set(a.get("overrides", {})) <= {"use_residual", "use_state_token"}


def test_plan(cfgs):
    plan = pd.DataFrame(A.plan(*cfgs))
    assert len(plan) == 24 and not plan.duplicated(["base", "ablation"]).any()
    status = plan.set_index(["base", "ablation"])["status"]
    assert (status.loc["semi_flags"] == "run").all()                         # all six in the semi layer
    assert status["real_flags", "no_non_academic"] == status["real_noflags", "no_non_academic"] == "not_applicable"
    assert status["real_flags", "no_fee_flags"] == "reuse" and status["real_noflags", "no_fee_flags"] == "not_applicable"
    assert (status == "run").sum() == 20
    runs = [e["run"] for e in A.plan(*cfgs) if e["status"] == "run"]
    assert len({r["name"] for r in runs}) == 20
    for base in cfgs[0]["horizon_bases"]:                                    # two-semester label: time context only
        assert set(status.loc[base].index) == {"no_residual", "no_state_token"} and (status.loc[base] == "run").all()
    bases = {r["name"]: r for r in cfgs[1]["runs"]}
    for e in A.plan(*cfgs):
        if e["status"] == "run":                                             # same layer and label as the base
            assert e["run"]["layer"] == bases[e["base"]]["layer"]
            assert e["run"].get("label") == bases[e["base"]].get("label")
    reused = next(e for e in A.plan(*cfgs) if e["status"] == "reuse")
    assert reused["run"] == bases["real_noflags"]


def test_ablations_remove_what_they_say(ws, cfgs):
    by_name = {(e["base"], e["ablation"]): e["run"] for e in A.plan(*cfgs) if e["status"] == "run"}

    def data(base, ablation):
        r = by_name[base, ablation]
        return ws.run(r["name"], r["layer"], r["fee_flags"], r.get("exclude_families", ()),
                      drop_token_types=r.get("drop_token_types", ()), drop_state=r.get("drop_state", ()))

    full = ws.run("full", "semi")
    gone = lambda d: set(full.columns) - set(d.columns)
    assert all(c.startswith("mom_") for c in gone(data("semi_flags", "no_momentum"))) and len(gone(data("semi_flags", "no_momentum"))) == 4
    assert all(c.startswith("pm_") for c in gone(data("semi_flags", "no_persistence"))) and len(gone(data("semi_flags", "no_persistence"))) == 4
    assert all(c.startswith("na_") for c in gone(data("semi_flags", "no_non_academic"))) and len(gone(data("semi_flags", "no_non_academic"))) == 11
    assert gone(data("semi_flags", "no_fee_flags")) == {"flag_debtor", "flag_tuition_up_to_date"}
    assert gone(data("semi_flags", "no_residual")) == gone(data("semi_flags", "no_state_token")) == set()
    assert "flag_debtor" not in data("real_noflags", "no_momentum").columns   # the base's own setting is kept


def test_ablate_batch(ws):
    semi = ws.run("s", "semi")
    batch = ws.dataset.batch(semi.position[:400])
    non_academic = TOKEN_TYPES[TYPE_ID["fee_due"]:]
    ids = torch.tensor([TYPE_ID[t] for t in non_academic])
    assert torch.isin(batch["type"], ids).any()
    out = T.ablate_batch(batch, drop_token_types=non_academic, drop_state=["pm_failed_terms_total"])
    assert not torch.isin(out["type"], ids).any()
    assert out["token_mask"].sum() == batch["token_mask"].sum() - torch.isin(batch["type"], ids).sum()
    kept = out["token_mask"]
    for name in ["type", "unit", "value", "time"]:                           # other tokens are untouched
        assert torch.equal(out[name][kept], batch[name][kept]) and (out[name][~kept] == 0).all()
    col = STATE_NAMES.index("pm_failed_terms_total")
    others = [i for i in range(len(STATE_NAMES)) if i != col]
    assert (out["state"][..., col] == 0).all() and torch.equal(out["state"][..., others], batch["state"][..., others])
    assert torch.isin(batch["type"], ids).any()                               # the input batch is not modified
    # the real layer has no such tokens: the ablation changes nothing there
    real = ws.dataset.batch(ws.run("r", "real").position[:400])
    assert torch.equal(T.ablate_batch(real, drop_token_types=non_academic)["token_mask"], real["token_mask"])


def test_dropped_tokens_do_not_reach_the_model(ws, cfgs):
    """With the non-academic tokens dropped, changing their values cannot change the prediction."""
    non_academic = TOKEN_TYPES[TYPE_ID["fee_due"]:]
    data = ws.run("s", "semi", drop_token_types=non_academic)
    train = np.flatnonzero(data.fold > 0)[:2000]
    model, prep, tab, _ = T.fit(data, train, HP, cfgs[1], seed=0)
    rows = np.arange(300)
    before, _ = T.predict(model, data, tab, rows)
    store = ws.dataset.store
    is_na = store["type"] >= TYPE_ID["fee_due"]
    saved = store["value"].clone()
    try:
        store["value"][is_na] = 7.0
        after, _ = T.predict(model, data, tab, rows)
        plain = ws.run("s", "semi")
        changed, _ = T.predict(model, plain, tab, rows)
    finally:
        store["value"] = saved
    np.testing.assert_allclose(before, after, atol=1e-6)
    assert np.abs(changed - before).max() > 1e-4                              # without the drop they do matter


def test_overrides_change_the_model(ws, cfgs):
    data = ws.run("r", "real")
    train = np.flatnonzero(data.fold > 0)[:1000]
    model, _, tab, _ = T.fit(data, train, HP, cfgs[1], seed=0, overrides={"use_residual": False})
    out = T.run_model(model, data, tab, np.arange(50))
    assert (out["parts"]["residual"] == 0).all() and out["residual_penalty"] == 0
    model, _, _, _ = T.fit(data, train, HP, cfgs[1], seed=0, overrides={"use_state_token": False})
    assert model.encoder.use_state_token is False


def test_bootstrap_delta_auroc():
    rng = np.random.default_rng(0)
    students = np.repeat(np.arange(300), 3)
    y = rng.integers(0, 2, 900)
    good, noise = y + rng.normal(0, 0.5, 900), rng.normal(0, 1, 900)
    lo, hi = A.bootstrap_delta_auroc(students, y, good, noise, n=200, seed=1)
    assert hi < 0                                                             # clearly worse
    lo, hi = A.bootstrap_delta_auroc(students, y, good, good, n=50, seed=1)
    assert lo == hi == 0


def test_collect_end_to_end(ws, cfgs, tmp_path):
    cfg, stride_cfg = cfgs
    small = {**stride_cfg, "train": {**stride_cfg["train"], "seeds": [0, 1]}}
    one = {**cfg, "bases": ["real_flags"], "bootstrap": {"n": 20, "seed": 1},
           "ablations": [a for a in cfg["ablations"] if a["name"] in ("no_momentum", "no_non_academic", "no_residual")]}
    base = next(r for r in stride_cfg["runs"] if r["name"] == "real_flags")
    T.cross_validate(ws, base, small, hp=HP, out_dir=tmp_path / "real_flags")
    for e in A.plan(one, small):
        if e["status"] == "run" and e["ablation"] == "no_momentum":           # no_residual is left unfinished
            T.cross_validate(ws, e["run"], small, hp=HP, out_dir=tmp_path / e["run"]["name"])
    table, preds = A.collect(one, small, artifacts=tmp_path)
    assert set(table["ablation"]) == {"no_momentum", "no_non_academic"}
    done = table[table["ablation"] == "no_momentum"]
    assert list(done["scope"]) == ["all", "sem1_exam"] and (done["n_seeds"] == 2).all()
    np.testing.assert_allclose(done["d_auroc"], done["auroc"] - done["auroc_full"], atol=2e-4)
    assert (done["d_auroc_lo"] <= done["d_auroc_hi"]).all()
    assert table.loc[table["ablation"] == "no_non_academic", "status"].iloc[0] == "not_applicable"
    assert set(preds["ablation"]) == {"no_momentum"} and preds["p"].between(0, 1).all()
    saved = torch.load(tmp_path / "real_flags__no_momentum" / "seed0_fold0.pt", weights_only=False)
    assert saved["run"]["exclude_families"] == ["momentum"]
    assert not any(n.startswith("mom_") for n in saved["prep"].names)


def test_saved_table_is_complete(cfgs):
    """The full T11 run; skipped until every ablation has been trained."""
    path = RESULTS_DIR / "ablation_table.csv"
    if not path.exists():
        pytest.skip("run `python -m stride.models.ablations run` first")
    table = pd.read_csv(path)
    plan = pd.DataFrame(A.plan(*cfgs))
    if len(table.drop_duplicates(["base", "ablation"])) < len(plan):
        pytest.skip("ablation runs still in progress")
    assert set(zip(table["base"], table["ablation"])) == set(zip(plan["base"], plan["ablation"]))
    done = table[table["status"] != "not_applicable"]
    assert (done["n_seeds"] == len(cfgs[1]["train"]["seeds"])).all()
    assert done[["auroc", "auroc_full", "d_auroc_lo", "d_auroc_hi"]].notna().all().all()
    # the full-model column is the T10 result
    summary = pd.read_csv(RESULTS_DIR / "stride_cv_summary.csv")
    pooled = summary[summary["checkpoint"] == "all"].set_index("run")["auroc"]
    for _, row in done[done["scope"] == "all"].iterrows():
        assert row["auroc_full"] == pytest.approx(pooled[row["base"]], abs=2e-4)
