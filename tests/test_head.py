"""T9: additive hazard head. The per-part contributions sum exactly to the logit."""
import numpy as np
import pytest
import torch

from stride.features import tokens as T
from stride.features.visibility import KEY_COLUMNS
from stride.models import baselines as B
from stride.models import head as H
from stride.models.encoder import load_config

ENCODER = dict(d_model=32, n_heads=4, n_layers=1, d_feedforward=64, dropout=0.0, max_unit_slots=32)
HEAD = dict(hidden=8, token_hidden=16, residual_hidden=16, use_residual=True)


@pytest.fixture(scope="module")
def table(ds):
    full = B.modelling_table(ds)
    keep = np.sort(full["student_id"].unique())[::40]
    return ds, full[full["student_id"].isin(keep)].reset_index(drop=True)


@pytest.fixture(scope="module")
def setup(table):
    """Semi-layer rows of the sample (all parts of the head are active there), 3 causes."""
    ds, sample = table
    rows = sample[sample["layer"] == "semi"].reset_index(drop=True)
    prep = H.TabularPrep().fit(rows, H.head_feature_columns(current_features=True))
    prep.pairs = [(0, 1), (2, 5), (3, 4)]                   # both optional extensions on: every part is active
    dataset = T.TokenDataset(T.build_token_store(ds, rows[KEY_COLUMNS]), rows[KEY_COLUMNS])
    batch, tab = dataset.batch(range(len(rows))), prep.transform(rows)
    torch.manual_seed(0)
    model = H.Stride(prep, n_causes=3, encoder_cfg=ENCODER, head_cfg=HEAD).eval()
    for p in model.head.parameters():                       # non-trivial contributions everywhere
        torch.nn.init.normal_(p, std=0.5)
    return rows, prep, batch, tab, model


def test_parts_sum_exactly_to_the_logit(setup):
    """The T9 'done when'."""
    _, _, batch, tab, model = setup
    out = model(batch, tab)
    assert list(out["parts"]) == H.PARTS and out["logit"].shape == (len(batch["sem"]), 3)
    total = torch.stack([out["parts"][p] for p in H.PARTS]).sum(dim=0)
    assert torch.equal(total, out["logit"])                 # exact: same operations, same order
    in_double = sum(out["parts"][p].double() for p in H.PARTS)
    assert torch.allclose(in_double, out["logit"].double(), atol=1e-5)
    assert all(out["parts"][p].abs().sum() > 0 for p in H.PARTS)          # every part is active


def test_feature_contributions_sum_to_their_part(setup):
    _, prep, batch, tab, model = setup
    out = model(batch, tab)
    contrib, parts = out["feature_contrib"], model.head.feature_parts
    assert contrib.shape == (len(batch["sem"]), len(prep.names), 3)
    tokens = torch.zeros(int(out["token_segment"].max()) + 1, 3).index_add(0, out["token_segment"], out["token_contrib"])
    for part in H.PART_FAMILIES:
        members = [i for i, p in enumerate(parts) if p == part]
        assert members, part
        total = contrib[:, members].sum(dim=1)
        if part == "recent":                                # summary features + the event tokens of the current term
            total = total + tokens[out["current_segment"]]
        assert torch.allclose(total, out["parts"][part], atol=1e-4)
    assert not {"residual", "intercept", "interaction"} & set(parts)
    assert out["pair_contrib"].shape == (len(batch["sem"]), 3, 3) and model.head.pair_names[0] == (prep.numeric[0], prep.numeric[1])
    assert torch.allclose(out["pair_contrib"].sum(dim=1), out["parts"]["interaction"], atol=1e-5)


def test_token_contributions_sum_to_the_recent_part(setup):
    _, _, batch, tab, model = setup
    out = model(batch, tab)
    summary = [i for i, p in enumerate(model.head.feature_parts) if p == "recent"]     # current-term summary features
    for row in [0, 7, 23]:
        mine = out["token_segment"] == out["current_segment"][row]
        assert mine.any()
        from_tokens = out["parts"]["recent"][row] - out["feature_contrib"][row, summary].sum(dim=0)
        assert torch.allclose(out["token_contrib"][mine].sum(dim=0), from_tokens, atol=1e-4)
        b, s, _ = out["token_index"][mine].unbind(dim=1)
        assert (s == batch["sem"][row] - 1).all()            # only tokens of the current term


def test_recent_part_ignores_earlier_terms(setup):
    _, _, batch, tab, model = setup
    changed = {k: v.clone() for k, v in batch.items()}
    S = batch["term_mask"].shape[1]
    earlier = (torch.arange(1, S + 1)[None, :] < batch["sem"][:, None])[:, :, None] & batch["token_mask"]
    changed["value"][earlier] = torch.rand(int(earlier.sum()))
    changed.pop("term_key")                                  # contents changed, so do not share terms
    a, b = model(batch, tab), model(changed, tab)
    assert torch.allclose(a["parts"]["recent"], b["parts"]["recent"], atol=1e-5)
    assert not torch.allclose(a["parts"]["residual"], b["parts"]["residual"], atol=1e-4)    # history reaches delta


def test_tabular_parts_ignore_the_tokens(setup):
    _, _, batch, tab, model = setup
    changed = {k: v.clone() for k, v in batch.items()}
    changed["value"] = torch.rand_like(changed["value"]) * changed["token_mask"]
    changed.pop("term_key")
    a, b = model(batch, tab), model(changed, tab)
    for part in ["intercept", "static", "history", "momentum", "non_academic"]:
        assert torch.equal(a["parts"][part], b["parts"][part])


def test_missing_value_gets_its_own_contribution(setup):
    _, prep, batch, tab, model = setup
    j = prep.numeric.index("mom_prev_term_change")
    rows = tab["x_missing"][:, j]
    assert rows.any() and (~rows).any()
    out = model(batch, tab)["feature_contrib"][:, j]
    assert torch.allclose(out[rows], model.head.numeric.missing[j].expand_as(out[rows]))
    assert not torch.allclose(out[~rows][0], model.head.numeric.missing[j])


def test_residual_can_be_switched_off(setup):
    _, prep, batch, tab, _ = setup
    torch.manual_seed(1)
    model = H.Stride(prep, 3, ENCODER, {**HEAD, "use_residual": False}).eval()
    out = model(batch, tab)
    assert (out["parts"]["residual"] == 0).all() and out["residual_penalty"] == 0
    assert torch.equal(torch.stack(list(out["parts"].values())).sum(dim=0), out["logit"])


def test_time_index(setup):
    _, _, _, _, model = setup
    sem, day = torch.tensor([1, 1, 1, 2, 6, 6]), torch.tensor([45, 90, 120, 45, 90, 120])
    assert model.head.time_index(sem, day).tolist() == [0, 1, 2, 3, 16, 17]
    assert model.head.intercept.num_embeddings == H.N_TIMES == 18


def test_tabular_prep(table):
    _, sample = table
    rows = sample[sample["layer"] == "real"].reset_index(drop=True)
    train, other = rows.iloc[: len(rows) // 2], rows.iloc[len(rows) // 2:]
    prep = H.TabularPrep().fit(train, H.head_feature_columns(fee_flags=False))
    assert not [n for n in prep.names if n.startswith(("na_", "flag_", "cur_", "ck_"))]
    assert set(prep.categorical) == set(B.CATEGORICAL)
    assert {prep.part_of(n) for n in prep.names} == {"static", "history", "momentum"}
    tab = prep.transform(train)
    x = tab["x_num"][:, prep.numeric.index("st_age_at_enrollment")]
    assert abs(float(x.mean())) < 1e-5 and abs(float(x.std()) - 1) < 0.05      # fitted on these rows
    assert (tab["x_num"][tab["x_missing"]] == 0).all() and torch.isfinite(tab["x_num"]).all()
    unseen = prep.transform(other.assign(st_course=999))
    assert (unseen["x_cat"][:, prep.categorical.index("st_course")] == 0).all()
    with_flags = H.TabularPrep().fit(train, H.head_feature_columns(fee_flags=True))
    assert set(with_flags.names) - set(prep.names) == {"flag_debtor", "flag_tuition_up_to_date"}
    assert with_flags.part_of("flag_debtor") == "non_academic"
    no_momentum = H.head_feature_columns(exclude_families=["momentum"])
    assert not [n for n in no_momentum if n.startswith("mom_")]


def test_competing_risks_likelihood():
    torch.manual_seed(0)
    logit, event = torch.randn(50, 3), torch.randint(0, 4, (50,))
    h = H.hazards(logit)
    survive = 1 - h.sum(dim=1)
    assert (h > 0).all() and (survive > 0).all()
    manual = -torch.where(event == 0, survive.log(), h[torch.arange(50), (event - 1).clamp(min=0)].log()).mean()
    assert torch.allclose(H.competing_risks_nll(logit, event), manual, atol=1e-6)
    # one cause = ordinary logistic regression
    one, y = torch.randn(50, 1), torch.randint(0, 2, (50,))
    bce = torch.nn.functional.binary_cross_entropy_with_logits(one.squeeze(1), y.float())
    assert torch.allclose(H.competing_risks_nll(one, y), bce, atol=1e-6)
    assert torch.allclose(H.hazards(one).squeeze(1), torch.sigmoid(one.squeeze(1)), atol=1e-6)


def test_training_step_reduces_the_loss(setup):
    rows, prep, batch, tab, _ = setup
    cfg = load_config()
    torch.manual_seed(2)
    model = H.Stride(prep, 3, ENCODER, HEAD)
    event = torch.as_tensor((rows["event_code"] - 1).clip(lower=0).to_numpy())      # semi causes 2,3,4 -> 1,2,3
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(15):
        optimiser.zero_grad()
        out = model(batch, tab)
        loss = H.competing_risks_nll(out["logit"], event) + cfg["head"]["residual_l2"] * out["residual_penalty"]
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    assert losses[-1] < 0.6 * losses[0]
    unused = [n for n, p in model.named_parameters() if p.grad is None]
    assert unused == []


def test_real_layer_single_cause(table):
    """Semesters 1-2: one cause, no non-academic part (those features do not exist there)."""
    ds, sample = table
    rows = sample[sample["layer"] == "real"].reset_index(drop=True)
    prep = H.TabularPrep().fit(rows, H.head_feature_columns())
    dataset = T.TokenDataset(T.build_token_store(ds, rows[KEY_COLUMNS]), rows[KEY_COLUMNS])
    torch.manual_seed(3)
    model = H.Stride(prep, 1, ENCODER, HEAD).eval()
    out = model(dataset.batch(range(len(rows))), prep.transform(rows))
    assert out["logit"].shape == (len(rows), 1) and torch.isfinite(out["logit"]).all()
    assert torch.equal(torch.stack(list(out["parts"].values())).sum(dim=0), out["logit"])
    assert {n for n in prep.names if n.startswith("na_")} == set()
    assert {n for n in prep.names if n.startswith("flag_")} == {"flag_debtor", "flag_tuition_up_to_date"}
