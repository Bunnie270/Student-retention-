"""T8: STRIDE encoder shapes, causality over terms, masking, and the overfit sanity check."""
import numpy as np
import pandas as pd
import pytest
import torch

from stride import RESULTS_DIR
from stride.data import checkpoints as C
from stride.features import tokens as T
from stride.features.visibility import KEY_COLUMNS
from stride.models import encoder as E

SMALL = dict(d_model=32, n_heads=4, n_layers=2, d_feedforward=64, dropout=0.0, max_unit_slots=32)


@pytest.fixture(scope="module")
def data(ds):
    index = C.build_checkpoint_index(ds)
    keep = np.sort(index["student_id"].unique())[::60]
    index = index[index["student_id"].isin(keep)].reset_index(drop=True)
    return T.TokenDataset(T.build_token_store(ds, index[KEY_COLUMNS]), index[KEY_COLUMNS]), index


@pytest.fixture(scope="module")
def batch(data):
    dataset, index = data
    rows = np.flatnonzero((index["sem_in_programme"] >= 4).to_numpy())[:48]
    return dataset.batch(rows)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return E.StrideEncoder(**SMALL).eval()


def test_output_shapes(model, batch):
    out = model(batch)
    B, S = batch["term_mask"].shape
    L, N = batch["type"].shape[2], len(out["token_emb"])
    assert out["repr"].shape == (B, 32) and out["term_repr"].shape == (B, S, 32)
    assert out["token_weight"].shape == (B, S, L) and out["term_segment"].shape == (B, S)
    assert out["token_emb"].shape == (N, 32) and out["token_weight_flat"].shape == (N,)
    assert out["token_index"].shape == (N, 3) and out["token_segment"].shape == (N,)
    assert 0 < N <= int(batch["token_mask"].sum())                  # shared terms are embedded once
    b, s, l = out["token_index"].unbind(dim=1)
    assert batch["token_mask"][b, s, l].all()
    assert torch.equal(out["token_weight"][b, s, l], out["token_weight_flat"])
    assert torch.equal(out["term_segment"][b, s], out["token_segment"])
    assert torch.equal(out["term_segment"] >= 0, batch["term_mask"])
    assert all(torch.isfinite(v).all() for k, v in out.items() if v.dtype.is_floating_point)


def test_sharing_terms_does_not_change_the_output(data, model):
    """Embedding each distinct term once (term_key) gives the same result as embedding every slot."""
    dataset, index = data
    students = index["student_id"].unique()[:6]
    rows = np.flatnonzero(index["student_id"].isin(students).to_numpy())
    shared = dataset.batch(rows)
    separate = {k: v for k, v in shared.items() if k != "term_key"}
    a, b = model(shared), model(separate)
    assert len(a["token_emb"]) < 0.6 * len(b["token_emb"])          # the saving is real
    for name in ["repr", "term_repr", "token_weight"]:
        assert torch.allclose(a[name], b[name], atol=1e-5), name


def test_token_weights_sum_to_one_over_visible_tokens(model, batch):
    out = model(batch)
    has_tokens = out["token_mask"].any(dim=-1)
    total = out["token_weight"].sum(dim=-1)
    assert torch.allclose(total[has_tokens], torch.ones_like(total[has_tokens]), atol=1e-5)
    assert (total[~has_tokens] == 0).all() and (out["token_weight"][~out["token_mask"]] == 0).all()


def test_repr_is_the_checkpoint_semester(model, batch):
    out = model(batch)
    picked = out["term_repr"][torch.arange(len(batch["sem"])), batch["sem"] - 1]
    assert torch.equal(out["repr"], picked)
    assert (out["term_repr"][~batch["term_mask"]] == 0).all()


@pytest.mark.parametrize("use_state_token", [True, False])
def test_no_attention_to_the_future(batch, use_state_token):
    """Changing term j leaves the representations of all terms before j unchanged."""
    torch.manual_seed(1)
    model = E.StrideEncoder(**SMALL, use_state_token=use_state_token).eval()
    base = model(batch)["term_repr"]
    for j in [1, 3]:                                      # 0-based term position
        changed = {k: v.clone() for k, v in batch.items()}
        changed["value"][:, j] = torch.rand_like(changed["value"][:, j]) * changed["token_mask"][:, j]
        changed["state"][:, j] = torch.randn_like(changed["state"][:, j])
        new = model(changed)["term_repr"]
        assert torch.allclose(base[:, :j], new[:, :j], atol=1e-6)
        seen = batch["term_mask"][:, j]
        assert not torch.allclose(base[seen, j], new[seen, j], atol=1e-4)


def test_state_token_is_used_and_can_be_switched_off(batch):
    changed = {k: v.clone() for k, v in batch.items()}
    changed["state"] = torch.randn_like(changed["state"]) * batch["term_mask"].unsqueeze(-1)
    torch.manual_seed(2)
    with_state = E.StrideEncoder(**SMALL, use_state_token=True).eval()
    assert not torch.allclose(with_state(batch)["repr"], with_state(changed)["repr"], atol=1e-4)
    torch.manual_seed(2)
    without = E.StrideEncoder(**SMALL, use_state_token=False).eval()
    assert torch.allclose(without(batch)["repr"], without(changed)["repr"], atol=1e-6)


def test_masked_content_does_not_matter(model, batch):
    """Values under the masks (hidden tokens, later terms) cannot change the output."""
    changed = {k: v.clone() for k, v in batch.items()}
    hidden = ~batch["token_mask"]
    changed["value"][hidden] = 9.0
    changed["time"][hidden] = 9.0
    changed["type"][hidden] = 3
    changed["state"][~batch["term_mask"]] = 5.0
    assert torch.allclose(model(batch)["repr"], model(changed)["repr"], atol=1e-6)


def test_batch_composition_does_not_matter(model, batch):
    """A row's output is the same alone or in a batch (padding and trimming are neutral)."""
    whole = model(batch)["repr"]
    one = model({k: v[5:6] for k, v in batch.items()})["repr"]
    assert torch.allclose(whole[5:6], one, atol=1e-5)


def test_first_semester_rows_work(data, model):
    dataset, index = data
    rows = np.flatnonzero(((index["sem_in_programme"] == 1) & (index["checkpoint"] == "seq1")).to_numpy())[:16]
    out = model(dataset.batch(rows))
    assert torch.isfinite(out["repr"]).all() and out["repr"].abs().sum() > 0


def test_gradients_reach_every_parameter(batch):
    torch.manual_seed(3)
    model = E.StrideEncoder(**SMALL)
    model(batch)["repr"].sum().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert missing == []


def test_short_overfit_run_learns(data):
    """A quick version of the sanity check; the full 100-student run is checked below."""
    dataset, index = data
    history = E.overfit_sanity(dataset, index["y_dropout"].to_numpy(), SMALL, epochs=25, batch_size=128,
                               lr=0.003, seed=7)
    assert history["train_loss"].iloc[-1] < 0.5 * history["train_loss"].iloc[0]
    assert history["train_auroc"].iloc[-1] > 0.95


def test_saved_overfit_sanity_check_passed():
    """The T8 'done when': the encoder overfits a 100-student subset (python -m stride.models.encoder)."""
    path = RESULTS_DIR / "encoder_overfit_sanity.csv"
    if not path.exists():
        pytest.skip("run `python -m stride.models.encoder` first")
    history, cfg = pd.read_csv(path), E.load_config()["overfit_sanity"]
    assert cfg["n_students"] == 100 and len(history) == cfg["epochs"]
    assert history["train_loss"].iloc[-1] < cfg["target_loss"]
    assert history["train_accuracy"].iloc[-1] > 0.99
