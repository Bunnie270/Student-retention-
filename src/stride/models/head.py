"""T9 STRIDE additive hazard head.

For checkpoint row l, cause k and time index h (semester and checkpoint position):

    eta_k(l) = alpha_{k,h}                         intercept
             + sum_j f_{k,j}(s_j)                  static        one shape function per static feature
             + sum_m q_{k,m}(c_m(l))               history       cumulative, pass-mark persistence, recovery
             + sum_tau omega_tau g_k(x_tau)        recent        the visible tokens of the current term
             + sum_i r_{k,i}(Delta_i(l))           momentum      momentum and own-baseline deviation
             + sum_z n_{k,z}(z(l))                 non_academic  dated fee / discipline / admin features, fee flags
             + sum_p i_{k,p}(a_p, b_p)             interaction   optional: a few two-feature surfaces
             + delta_k(l)                          residual      small network on the encoder representation

Every term is returned separately and the logit is DEFINED as their sum, so the breakdown is
exact. Shape functions are small one-input networks (categorical features use a lookup table);
a missing value gets its own learned contribution. g is applied to each token on its own, and
omega are the encoder's attention weights over the current term's tokens (they sum to 1).

Hazards: discrete-time competing risks with "no event" as the reference outcome,
    P(event k at this row) = exp(eta_k) / (1 + sum_j exp(eta_j)),
and the loss is the negative log-likelihood over the risk-set rows. With one cause this is
ordinary logistic regression on the logit. delta is penalised by mean(delta^2) (weight
`residual_l2`, applied in training).

Two optional extensions (off unless switched on in configs/stride.yaml: head):
  current_features  the current-term summary features (mean mark so far, share absent, share not
                    passing, units enrolled, ...) get shape functions as well; they are added to
                    the `recent` part next to the event tokens.
  n_interactions    that many pairs of numeric features get a small two-input function each
                    (as in GA2M / EBM). The pairs are chosen on the training rows only
                    (`select_pairs`) and stored with the fitted `TabularPrep`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from stride.features.build import FEATURES
from stride.features.leakage import check_feature_names
from stride.features.visibility import ASSESSMENT_DAYS
from stride.models.encoder import StrideEncoder

# feature families (T5) behind each tabular part of the head
PART_FAMILIES = {
    "static": ["static"],
    "history": ["cumulative", "pass_mark_persistence", "recovery_history"],
    "recent": ["current_term"],                   # only with head.current_features; tokens are added to it
    "momentum": ["momentum", "own_baseline_deviation"],
    "non_academic": ["non_academic", "real_fee_flags"],
}
PARTS = ["intercept", "static", "history", "recent", "momentum", "non_academic", "interaction", "residual"]
N_TIMES = 6 * len(ASSESSMENT_DAYS)        # time index h: semester x checkpoint position
FAMILY = {name: family for name, family, *_ in FEATURES}
KIND = {name: kind for name, _, kind, *_ in FEATURES}


def head_feature_columns(exclude_families=(), fee_flags: bool = True, current_features: bool = False) -> list[str]:
    """Tabular columns the head uses. Current-term marks enter as tokens; their summary features
    are added only with `current_features`."""
    skip = set(exclude_families) | (set() if fee_flags else {"real_fee_flags"})
    skip |= set() if current_features else {"current_term"}
    wanted = {family for families in PART_FAMILIES.values() for family in families} - skip
    return [name for name, family, *_ in FEATURES if family in wanted]


class TabularPrep:
    """Standardisation and category vocabularies, fitted on training rows only."""

    def fit(self, train: pd.DataFrame, columns: list[str]) -> "TabularPrep":
        columns = [c for c in columns if train[c].notna().any()]      # no value at all -> not usable
        check_feature_names(columns)
        self.numeric = [c for c in columns if KIND[c] != "categorical"]
        self.categorical = [c for c in columns if KIND[c] == "categorical"]
        values = train[self.numeric].to_numpy(dtype="float64")
        self.mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0)
        self.std = np.where(std > 1e-8, std, 1.0)
        self.vocab = {c: {code: i + 1 for i, code in enumerate(sorted(train[c].dropna().unique()))}
                      for c in self.categorical}                      # index 0 = code not seen in training
        return self

    @property
    def names(self) -> list[str]:
        return self.numeric + self.categorical

    def part_of(self, name: str) -> str:
        return next(part for part, families in PART_FAMILIES.items() if FAMILY[name] in families)

    def transform(self, rows: pd.DataFrame) -> dict[str, torch.Tensor]:
        x = (rows[self.numeric].to_numpy(dtype="float64") - self.mean) / self.std
        missing = np.isnan(x)
        cat = np.stack([rows[c].map(self.vocab[c]).fillna(0).to_numpy(dtype="int64")
                        for c in self.categorical], axis=1) if self.categorical else \
            np.zeros((len(rows), 0), dtype="int64")
        return {"x_num": torch.from_numpy(np.nan_to_num(x).clip(-8, 8)).float(),
                "x_missing": torch.from_numpy(missing), "x_cat": torch.from_numpy(cat)}


class ShapeFunctions(nn.Module):
    """One small network per numeric feature, evaluated together: [B, F] -> [B, F, K]."""

    def __init__(self, n_features: int, hidden: int, n_causes: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(n_features, hidden))
        self.b1 = nn.Parameter(torch.randn(n_features, hidden))
        self.w2 = nn.Parameter(torch.randn(n_features, hidden, n_causes) * 0.1 / hidden ** 0.5)
        self.b2 = nn.Parameter(torch.zeros(n_features, n_causes))
        self.missing = nn.Parameter(torch.zeros(n_features, n_causes))   # contribution of a missing value

    def forward(self, x: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(x.unsqueeze(-1) * self.w1 + self.b1)             # [B, F, H]
        out = torch.einsum("bfh,fhk->bfk", h, self.w2) + self.b2
        return torch.where(missing.unsqueeze(-1), self.missing.expand_as(out), out)


def select_pairs(x: np.ndarray, y: np.ndarray, n_pairs: int) -> list[tuple[int, int]]:
    """The n strongest pairwise interactions among numeric features (FAST, as used by EBM).

    x: standardised numeric matrix with NaN for missing values, TRAINING rows only; y: 0 / 1.
    """
    from interpret.utils import measure_interactions
    ranked = measure_interactions(x, y, interactions=n_pairs)
    return [(int(i), int(j)) for (i, j), _ in list(ranked)[:n_pairs]]


class PairFunctions(nn.Module):
    """One small two-input network per feature pair: [B, P, 2 values + 2 missing flags] -> [B, P, K]."""

    def __init__(self, n_pairs: int, hidden: int, n_causes: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(n_pairs, 4, hidden) * 0.5)
        self.b1 = nn.Parameter(torch.zeros(n_pairs, hidden))
        self.w2 = nn.Parameter(torch.randn(n_pairs, hidden, n_causes) * 0.1 / hidden ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(torch.einsum("bpi,pih->bph", x, self.w1) + self.b1)
        return torch.einsum("bph,phk->bpk", h, self.w2)


class AdditiveHazardHead(nn.Module):
    def __init__(self, prep: TabularPrep, d_model: int, n_causes: int, hidden: int = 16,
                 token_hidden: int = 32, residual_hidden: int = 32, use_residual: bool = True, **_):
        super().__init__()
        self.n_causes, self.use_residual = n_causes, use_residual
        self.feature_names = prep.names
        self.feature_parts = [prep.part_of(n) for n in prep.names]
        part_matrix = torch.tensor([[p == part for p in self.feature_parts] for part in PART_FAMILIES],
                                   dtype=torch.float32)
        self.register_buffer("part_matrix", part_matrix)                # [n tabular parts, F]
        self.register_buffer("cutoffs", torch.tensor(sorted(ASSESSMENT_DAYS.values())))
        self.intercept = nn.Embedding(N_TIMES, n_causes)
        nn.init.zeros_(self.intercept.weight)
        self.numeric = ShapeFunctions(len(prep.numeric), hidden, n_causes)
        sizes = [len(prep.vocab[c]) + 1 for c in prep.categorical]
        self.register_buffer("cat_offset", torch.tensor([0] + sizes[:-1], dtype=torch.long).cumsum(0))
        self.categorical = nn.Embedding(max(sum(sizes), 1), n_causes)   # one lookup table, offset per feature
        nn.init.zeros_(self.categorical.weight)
        pairs = list(getattr(prep, "pairs", []))                         # chosen on training rows (see fit)
        self.pair_names = [(prep.numeric[i], prep.numeric[j]) for i, j in pairs]
        self.register_buffer("pair_index", torch.tensor(pairs, dtype=torch.long).reshape(-1, 2))
        self.pair = PairFunctions(len(pairs), hidden, n_causes) if pairs else None
        self.token = nn.Sequential(nn.Linear(d_model, token_hidden), nn.GELU(), nn.Linear(token_hidden, n_causes))
        self.residual = nn.Sequential(nn.Linear(d_model, residual_hidden), nn.GELU(),
                                      nn.Linear(residual_hidden, n_causes))

    def time_index(self, sem: torch.Tensor, day: torch.Tensor) -> torch.Tensor:
        return (sem - 1) * len(self.cutoffs) + torch.bucketize(day, self.cutoffs)

    def forward(self, tab: dict, enc: dict, sem: torch.Tensor, day: torch.Tensor) -> dict:
        B, K = len(sem), self.n_causes
        rows = torch.arange(B, device=sem.device)
        # tabular features: one contribution per feature and cause
        feature = torch.cat([self.numeric(tab["x_num"], tab["x_missing"]),
                             self.categorical(tab["x_cat"] + self.cat_offset)], dim=1)       # [B, F, K]
        tabular = torch.einsum("pf,bfk->pbk", self.part_matrix, feature)
        # recent events: omega_tau * g(x_tau), summed over the tokens of the row's current term
        token = enc["token_weight_flat"].unsqueeze(-1) * self.token(enc["token_emb"])        # [N, K]
        per_term = torch.zeros(int(enc["term_segment"].max()) + 1, K, device=sem.device).index_add(
            0, enc["token_segment"], token)
        current = enc["term_segment"][rows, sem - 1]
        delta = self.residual(enc["repr"]) if self.use_residual else torch.zeros(B, K, device=sem.device)
        if self.pair is not None:
            pair_in = torch.cat([tab["x_num"][:, self.pair_index], tab["x_missing"][:, self.pair_index].float()], dim=-1)
            pair = self.pair(pair_in)                                    # [B, P, K]
        else:
            pair = torch.zeros(B, 0, K, device=sem.device)
        parts = {part: tabular[i] for i, part in enumerate(PART_FAMILIES)}
        parts["recent"] = parts["recent"] + per_term[current]           # summary features (if any) + event tokens
        parts.update(intercept=self.intercept(self.time_index(sem, day)), interaction=pair.sum(dim=1), residual=delta)
        parts = {name: parts[name] for name in PARTS}
        logit = torch.stack(list(parts.values())).sum(dim=0)            # the logit IS the sum of the parts
        return {"logit": logit, "parts": parts, "feature_contrib": feature, "token_contrib": token, "pair_contrib": pair,
                "current_segment": current, "residual_penalty": (delta ** 2).mean()}


def competing_risks_nll(logit: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Mean negative log-likelihood over risk-set rows. event: 0 = no event, k = cause k (1..K)."""
    with_reference = torch.cat([torch.zeros(len(logit), 1, device=logit.device), logit], dim=1)
    return nn.functional.cross_entropy(with_reference, event.long())


def hazards(logit: torch.Tensor) -> torch.Tensor:
    """Cause-specific discrete hazards [B, K]; 1 - their sum is the probability of no event."""
    with_reference = torch.cat([torch.zeros(len(logit), 1, device=logit.device), logit], dim=1)
    return torch.softmax(with_reference, dim=1)[:, 1:]


class Stride(nn.Module):
    """Encoder (T8) + additive hazard head (T9)."""

    def __init__(self, prep: TabularPrep, n_causes: int, encoder_cfg: dict, head_cfg: dict):
        super().__init__()
        self.encoder = StrideEncoder(**encoder_cfg)
        self.head = AdditiveHazardHead(prep, self.encoder.d_model, n_causes, **head_cfg)

    def forward(self, batch: dict, tab: dict) -> dict:
        enc = self.encoder(batch)
        out = self.head(tab, enc, batch["sem"], batch["day"])
        out.update(repr=enc["repr"], token_index=enc["token_index"], token_segment=enc["token_segment"])
        return out
