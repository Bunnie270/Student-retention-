"""T8 STRIDE encoder.

Input: a `TokenDataset` batch (T6) for B checkpoint rows, S terms, L tokens per term.

1. Token embedding. Each token (time, type, value, unit slot) becomes
       e = E_type[type] + value * V_type[type] + W_time * time + E_unit[unit]
   so the meaning of `value` depends on the token type (a mark, a payment share, a flag).
2. Term pooling. The visible tokens of a term are combined with learned attention weights
   omega (they sum to 1 over the visible tokens of the term): events_s = sum_tau omega_tau e_tau.
   Only real tokens are embedded (about a quarter of the padded slots), which is what makes
   training fast enough on a CPU.
3. Causal transformer over terms. Each term contributes two sequence elements, its
   cumulative-state token (the record at the start of the term) and its events token:
       state_1, events_1, state_2, events_2, ...
   A causal mask stops every position from attending to later positions, so the
   representation of term s depends only on terms <= s. Terms after the checkpoint's
   semester are padding and are masked out as well.

Output: `repr` [B, d], the representation at the checkpoint's own semester; `term_repr` [B, S, d];
`token_weight` [B, S, L]; and, for the additive head (T9), the N distinct real tokens of the batch:
`token_emb` [N, d], `token_weight_flat` [N], `token_segment` [N] (which term instance a token
belongs to), `token_index` [N, 3] (row, term, position of one occurrence), and `term_segment`
[B, S] (the term instance used by each row's term, -1 for padding).

Speed: a term instance that several rows of a batch share (the completed terms of a student,
when `term_key` is in the batch) is embedded once. Batches built from whole students
(`student_batches` in features/tokens.py) make the most of this.

Run as a script for the T8 sanity check (overfit a 100-student subset):
    python -m stride.models.encoder
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from stride import CONFIGS_DIR, RESULTS_DIR
from stride.features.tokens import STATE_NAMES, TOKEN_TYPES

log = logging.getLogger(__name__)


def load_config(path=CONFIGS_DIR / "stride.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class TokenEmbedding(nn.Module):
    def __init__(self, d_model: int, max_unit_slots: int):
        super().__init__()
        n_types = len(TOKEN_TYPES)
        self.max_unit_slots = max_unit_slots
        self.type_emb = nn.Embedding(n_types, d_model, padding_idx=0)
        self.value_emb = nn.Embedding(n_types, d_model, padding_idx=0)     # direction scaled by the value
        self.unit_emb = nn.Embedding(max_unit_slots + 1, d_model, padding_idx=0)
        self.time_emb = nn.Linear(1, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, type_: torch.Tensor, value: torch.Tensor, time: torch.Tensor,
                unit: torch.Tensor) -> torch.Tensor:
        """Embeddings [N, d] of N real tokens given as flat tensors."""
        e = (self.type_emb(type_) + value.unsqueeze(-1) * self.value_emb(type_)
             + self.time_emb(time.unsqueeze(-1)) + self.unit_emb(unit.clamp(max=self.max_unit_slots)))
        return self.norm(e)


class StrideEncoder(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, d_feedforward: int = 128,
                 dropout: float = 0.1, max_unit_slots: int = 32, use_state_token: bool = True,
                 max_terms: int = 6, state_dim: int = len(STATE_NAMES)):
        super().__init__()
        self.d_model, self.use_state_token = d_model, use_state_token
        self.embed = TokenEmbedding(d_model, max_unit_slots)
        self.score = nn.Linear(d_model, 1)                             # attention pooling within a term
        self.state = nn.Sequential(nn.Linear(state_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.term_position = nn.Embedding(max_terms, d_model)
        self.kind = nn.Embedding(2, d_model)                           # 0 = state token, 1 = events token
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_feedforward, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def pool_terms(self, token_emb: torch.Tensor, segment: torch.Tensor, n_segments: int):
        """Attention weights over the tokens of each term (softmax within a segment) and the
        pooled term vectors. Only real tokens are passed in; a term without tokens pools to zero."""
        scores = self.score(token_emb).squeeze(-1)
        top = torch.full((n_segments,), float("-inf"), device=scores.device).scatter_reduce(
            0, segment, scores.detach(), reduce="amax")
        raw = (scores - top[segment]).exp()
        total = torch.zeros(n_segments, device=scores.device).index_add(0, segment, raw)
        weights = raw / total[segment]
        pooled = torch.zeros(n_segments, token_emb.shape[1], device=scores.device).index_add(
            0, segment, weights.unsqueeze(-1) * token_emb)
        return weights, pooled

    def forward(self, batch: dict) -> dict:
        mask = batch["token_mask"]
        B, S, L = mask.shape
        # Each distinct term instance (same student-term, same visibility) is embedded once per
        # batch; rows that share it (a student's later checkpoints share the completed terms) reuse it.
        key = batch["term_key"] if "term_key" in batch else             torch.arange(B * S, device=mask.device).view(B, S).masked_fill(~batch["term_mask"], -1)
        slot = (key.reshape(-1) >= 0).nonzero().squeeze(-1)             # term instances in use
        unique, inverse = torch.unique(key.reshape(-1)[slot], return_inverse=True)
        first = torch.full((len(unique),), B * S, device=mask.device).scatter_reduce(0, inverse, slot, reduce="amin")
        chosen = torch.zeros(B * S, dtype=torch.bool, device=mask.device)
        chosen[first] = True
        term_segment = torch.full((B * S,), -1, device=mask.device).index_put((slot,), inverse)
        b, s, l = (mask & chosen.view(B, S, 1)).nonzero(as_tuple=True)  # real tokens of the chosen instances
        token_segment = term_segment[b * S + s]
        token_emb = self.embed(batch["type"][b, s, l], batch["value"][b, s, l], batch["time"][b, s, l],
                               batch["unit"][b, s, l])
        flat_weights, pooled = self.pool_terms(token_emb, token_segment, len(unique))
        events = torch.zeros(B * S, pooled.shape[1], device=mask.device).index_put((slot,), pooled[inverse])
        per_instance = torch.zeros(len(unique), L, device=mask.device).index_put((token_segment, l), flat_weights)
        weights = torch.zeros(B * S, L, device=mask.device).index_put((slot,), per_instance[inverse]).view(B, S, L)
        full_terms, S = S, int(batch["sem"].max())                     # no row looks past its own semester
        events = events.view(B, full_terms, -1)[:, :S]
        term_mask, state_in = batch["term_mask"][:, :S], batch["state"][:, :S]
        position = self.term_position(torch.arange(S, device=events.device))[None]
        events = events + position + self.kind.weight[1]
        if self.use_state_token:
            state = self.state(state_in) + position + self.kind.weight[0]
            sequence = torch.stack([state, events], dim=2).reshape(B, 2 * S, -1)
            padding = (~term_mask).repeat_interleave(2, dim=1)
        else:
            sequence, padding = events, ~term_mask
        n = sequence.shape[1]
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=sequence.device), diagonal=1)
        hidden = self.norm(self.transformer(sequence, mask=causal, src_key_padding_mask=padding))
        term_repr = hidden[:, 1::2] if self.use_state_token else hidden
        term_repr = term_repr * term_mask.unsqueeze(-1)
        current = term_repr[torch.arange(B, device=term_repr.device), batch["sem"] - 1]
        term_repr = nn.functional.pad(term_repr, (0, 0, 0, full_terms - S))     # back to [B, max_terms, d]
        return {"repr": current, "term_repr": term_repr, "token_weight": weights, "token_mask": mask,
                "token_emb": token_emb, "token_weight_flat": flat_weights, "token_segment": token_segment,
                "term_segment": term_segment.view(B, full_terms), "token_index": torch.stack([b, s, l], dim=1)}


def overfit_sanity(dataset, labels: np.ndarray, encoder_cfg: dict, epochs: int, batch_size: int, lr: float,
                   seed: int) -> pd.DataFrame:
    """Train encoder + a linear probe on a small set of rows; returns the per-epoch training curve.

    Dropout is off: the point is only to show that the encoder can memorise the subset.
    """
    from sklearn.metrics import roc_auc_score
    torch.manual_seed(seed)
    encoder = StrideEncoder(**{**encoder_cfg, "dropout": 0.0})
    probe = nn.Linear(encoder.d_model, 1)
    optimiser = torch.optim.Adam(list(encoder.parameters()) + list(probe.parameters()), lr=lr)
    y = torch.as_tensor(labels, dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(1, epochs + 1):
        encoder.train()
        for idx in torch.randperm(len(dataset), generator=generator).split(batch_size):
            optimiser.zero_grad()
            logit = probe(encoder(dataset.batch(idx))["repr"]).squeeze(-1)
            nn.functional.binary_cross_entropy_with_logits(logit, y[idx]).backward()
            optimiser.step()
        encoder.eval()
        with torch.no_grad():
            logit = torch.cat([probe(encoder(dataset.batch(idx))["repr"]).squeeze(-1)
                               for idx in torch.arange(len(dataset)).split(512)])
        loss = nn.functional.binary_cross_entropy_with_logits(logit, y).item()
        history.append(dict(epoch=epoch, train_loss=loss, train_auroc=roc_auc_score(labels, logit.numpy()),
                            train_accuracy=((logit > 0).float() == y).float().mean().item()))
    return pd.DataFrame(history)


def sanity_subset(n_students: int, seed: int):
    """Checkpoint rows and tokens of `n_students` random development students."""
    from stride.data.checkpoints import HOLDOUT_FOLD, build_checkpoint_index, load_config as data_config, \
        make_splits, student_table
    from stride.data.loaders import load_dataset
    from stride.features.tokens import TokenDataset, build_token_store
    from stride.features.visibility import KEY_COLUMNS
    ds, cfg = load_dataset(), data_config()
    splits = make_splits(student_table(ds), cfg["seed"], cfg["holdout_fraction"], cfg["n_folds"])
    dev = np.sort(splits.loc[splits["fold"] != HOLDOUT_FOLD, "student_id"].to_numpy())
    chosen = np.random.default_rng(seed).choice(dev, size=n_students, replace=False)
    index = build_checkpoint_index(ds)
    index = index[index["student_id"].isin(set(chosen))].reset_index(drop=True)
    return TokenDataset(build_token_store(ds, index[KEY_COLUMNS]), index[KEY_COLUMNS]), index


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    s = cfg["overfit_sanity"]
    dataset, index = sanity_subset(s["n_students"], s["seed"])
    labels = index["y_dropout"].to_numpy()
    history = overfit_sanity(dataset, labels, cfg["encoder"], s["epochs"], s["batch_size"], s["lr"], s["seed"])
    RESULTS_DIR.mkdir(exist_ok=True)
    history.round(6).to_csv(RESULTS_DIR / "encoder_overfit_sanity.csv", index=False)
    last = history.iloc[-1]
    n_params = sum(p.numel() for p in StrideEncoder(**cfg["encoder"]).parameters())
    log.info("encoder parameters: %d", n_params)
    log.info("subset: %d students, %d checkpoint rows, %d dropout events", s["n_students"], len(index), labels.sum())
    log.info("%s", history.iloc[[0, 9, 49, 99, len(history) - 1]].round(4).to_string(index=False))
    ok = last["train_loss"] < s["target_loss"]
    log.info("overfit check %s: final train loss %.4f (target < %.2f), accuracy %.4f",
             "PASSED" if ok else "FAILED", last["train_loss"], s["target_loss"], last["train_accuracy"])
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
