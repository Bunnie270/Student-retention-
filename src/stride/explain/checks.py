"""T19 faithfulness and stability checks of STRIDE's explanations.

Faithfulness (deletion test on events)
  The head states a contribution omega_tau * g_k(x_tau) for every visible event of the current
  term. For each out-of-fold prediction the m events with the largest stated |contribution| are
  hidden from the model and the logit is recomputed; the same is done with m random events of
  the same term. The explanation is faithful if hiding the top events moves the prediction more
  than hiding random ones, and in the direction the stated contributions say.
  Only rows with more than m visible events are used. The tabular features are not part of this
  test: their contributions are exact by construction (the logit is their sum, T9).

Stability (rank stability of the top reasons)
  A reason is a head feature or an event type of the current term (the events' contributions
  summed by type). Reasons are measured against the average student: every reason is centred on
  its mean over the run's development rows, so that a constant offset is not counted as a reason.
  The top reasons of a prediction are the `top_k` largest in absolute value.
    across seeds        the five training seeds explain the same prediction;
    across checkpoints  the seed-averaged explanation of a student at consecutive checkpoints
                        (progression: does the story change smoothly as the semesters go by?).
  Measures: overlap of the top reasons (Jaccard), same first reason, Spearman correlation over
  all reasons. Reference: the same measures between two different students at the same
  checkpoint (what agreement looks like without stability).

    python -m stride.explain.checks compute | tables | all

Outputs
  results/explanation_faithfulness.csv            deletion test per run, cause, checkpoint, m
  results/explanation_stability_seeds.csv         agreement between seeds
  results/explanation_stability_checkpoints.csv   agreement between consecutive checkpoints
"""
from __future__ import annotations

import argparse
import logging
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from stride import RESULTS_DIR, ROOT
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.explain import breakdown as X
from stride.features.tokens import TOKEN_TYPES
from stride.models import train as T
from stride.models.head import hazards

log = logging.getLogger(__name__)
CHECK_DIR = ROOT / "artifacts" / "explain_checks"
EFFECTS = ["change_top", "stated_top", "change_random", "stated_random"]     # last axis of `effects`


# ------------------------------------------------------------------------------- deletion
def current_term(out: dict, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Stated contributions [B, L, K] of each row's current-term events, and which slots hold one."""
    b, _, l = out["token_index"].T
    B, _, L = batch["token_mask"].shape
    own = out["token_segment"] == out["current_segment"][b]          # a row's current term is its own instance
    contrib = torch.zeros(B, L, out["token_contrib"].shape[1])
    valid = torch.zeros(B, L, dtype=torch.bool)
    contrib[b[own], l[own]] = out["token_contrib"][own]
    valid[b[own], l[own]] = True
    return contrib, valid


def pick(score: torch.Tensor, valid: torch.Tensor, m: int) -> torch.Tensor:
    """The m valid slots with the highest score in each row, as a mask [B, L]."""
    order = score.masked_fill(~valid, float("-inf")).argsort(dim=1, descending=True)[:, :m]
    return torch.zeros_like(valid).scatter(1, order, True) & valid


def delete_tokens(batch: dict, drop: torch.Tensor) -> dict:
    """A new batch without the current-term events marked in drop [B, L]."""
    full = torch.zeros_like(batch["token_mask"])
    full[torch.arange(len(drop)), batch["sem"] - 1] = drop
    batch = dict(batch)
    batch["token_mask"] = batch["token_mask"] & ~full
    for name in ["type", "unit", "value", "time"]:
        batch[name] = batch[name] * ~full
    return batch


def compute(ws: T.Workspace, name: str, cfg: dict, seeds=None, artifacts=None, out_dir=None) -> dict:
    """Per seed and development row: deletion effects and the contribution of every reason."""
    run, data = X.run_data(ws, name)
    seeds = seeds if seeds is not None else T.load_config()["train"]["seeds"]
    artifacts = artifacts or T.ARTIFACTS / name
    dev = np.flatnonzero(data.fold != HOLDOUT_FOLD)
    position = np.full(len(data.rows), -1)
    position[dev] = np.arange(len(dev))
    causes, deleted = data.dropout_positions, list(cfg["delete"])
    effects = np.full((len(seeds), len(dev), len(causes), len(deleted), len(EFFECTS)), np.nan, dtype="float32")
    n_events, risk = np.zeros(len(dev), dtype="int64"), np.zeros(len(dev))
    reasons, names = None, None
    generator = torch.Generator().manual_seed(cfg["seed"])
    for si, seed in enumerate(seeds):
        for f in sorted(set(data.fold) - {HOLDOUT_FOLD}):
            model, prep = X.load_model(artifacts / f"seed{seed}_fold{f}.pt", data.n_causes)
            tab = prep.transform(data.rows)
            if names is None:
                names = list(model.head.feature_names) + [f"event:{t}" for t in TOKEN_TYPES[1:]]
                reasons = np.zeros((len(seeds), len(dev), len(names), len(causes)), dtype="float32")
            with torch.no_grad():
                for rows in T.student_batches(data, np.flatnonzero(data.fold == f), 512):
                    at = position[rows]
                    batch = data.dataset.batch(data.position[rows])
                    tab_rows = {k: v[rows] for k, v in tab.items()}
                    out = model(batch, tab_rows)
                    contrib, valid = current_term(out, batch)
                    types = batch["type"][torch.arange(len(rows)), batch["sem"] - 1]              # [B, L]
                    by_type = torch.zeros(len(rows), len(TOKEN_TYPES), contrib.shape[2]).scatter_add(
                        1, types[:, :, None].expand_as(contrib), contrib)
                    reasons[si, at] = torch.cat([out["feature_contrib"], by_type[:, 1:]], dim=1)[:, :, causes].numpy()
                    n_events[at] = valid.sum(dim=1).numpy()
                    risk[at] += hazards(out["logit"])[:, causes].sum(dim=1).numpy() / len(seeds)
                    noise = torch.rand(valid.shape, generator=generator)
                    for ci, k in enumerate(causes):
                        for mi, m in enumerate(deleted):
                            enough = (valid.sum(dim=1) > m).numpy()
                            for j, score in ((0, contrib[:, :, k].abs()), (2, noise)):
                                drop = pick(score, valid, m)
                                changed = model(delete_tokens(batch, drop), tab_rows)["logit"][:, k]
                                effects[si, at, ci, mi, j] = np.where(enough, (changed - out["logit"][:, k]).numpy(), np.nan)
                                effects[si, at, ci, mi, j + 1] = np.where(
                                    enough, -(contrib[:, :, k] * drop).sum(dim=1).numpy(), np.nan)
        log.info("%s seed %d done", name, seed)
    result = dict(effects=effects, reasons=reasons, reason_names=np.array(names), n_events=n_events, risk=risk,
                  causes=np.array([data.causes[k] for k in causes]), deleted=np.array(deleted),
                  keys=data.rows.iloc[dev][A.ID].to_numpy(dtype=str), layer=run["layer"], label=data.label)
    out_dir = out_dir or CHECK_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}.npz", **result)
    return result


def load(name: str, out_dir=None) -> dict:
    with np.load((out_dir or CHECK_DIR) / f"{name}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------- small statistics
def cluster_ci(values: np.ndarray, students: np.ndarray, n: int, seed: int) -> tuple[float, float]:
    """95% percentile interval of the mean of row values, resampling students."""
    keep = ~np.isnan(values)
    codes, _ = pd.factorize(students[keep])
    if len(codes) == 0:
        return np.nan, np.nan
    sums, counts = np.bincount(codes, values[keep]), np.bincount(codes)
    draw = np.random.default_rng(seed).integers(0, len(sums), size=(n, len(sums)))
    means = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def top_mask(x: np.ndarray, k: int) -> np.ndarray:
    """The k entries with the largest absolute value in each row of x [N, R]."""
    mask = np.zeros(x.shape, dtype=bool)
    np.put_along_axis(mask, np.argsort(-np.abs(x), axis=1, kind="stable")[:, :k], True, axis=1)
    return mask


def jaccard_top(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """Per row: overlap of the top-k reasons of two explanations (1 = the same set)."""
    shared = (top_mask(a, k) & top_mask(b, k)).sum(axis=1)
    return shared / (2 * k - shared)


def same_first(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.abs(a).argmax(axis=1) == np.abs(b).argmax(axis=1)).astype(float)


def spearman_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per row: Spearman correlation between two explanations over all reasons."""
    ra, rb = (x.argsort(axis=1).argsort(axis=1).astype(float) for x in (a, b))
    ra, rb = ra - ra.mean(axis=1, keepdims=True), rb - rb.mean(axis=1, keepdims=True)
    return (ra * rb).sum(axis=1) / np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))


def agreement(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """[N, 3]: top-k overlap, same first reason, Spearman."""
    return np.stack([jaccard_top(a, b, k), same_first(a, b), spearman_rows(a, b)], axis=1)


MEASURES = ["top_overlap", "same_first", "spearman"]


def frame(name: str, r: dict) -> pd.DataFrame:
    """Row keys of a run with the checkpoint's position in time and the capacity flag."""
    keys = pd.DataFrame(r["keys"], columns=A.ID).astype({"sem_in_programme": int})
    keys["time"] = (keys["sem_in_programme"] - 1) * len(A.CHECKPOINTS) + keys["checkpoint"].map(A.CHECKPOINTS.index)
    keys["risk"] = r["risk"]
    return keys


def head_columns(name: str, r: dict, cause: str) -> dict:
    return dict(run=name, layer=str(r["layer"]), label=A.MAIN_LABEL if str(r["label"]) == T.MAIN_LABEL else str(r["label"]),
                cause=cause)


def centred(reasons: np.ndarray) -> np.ndarray:
    """Reasons relative to the average development row (per seed and cause). reasons: [..., N, R]."""
    return reasons - reasons.mean(axis=-2, keepdims=True)


# ------------------------------------------------------------------------------- tables
def faithfulness_table(name: str, r: dict, cfg: dict) -> pd.DataFrame:
    keys, boot = frame(name, r), cfg["bootstrap"]
    students = keys["student_id"].to_numpy()
    scopes = [("all", np.ones(len(keys), dtype=bool))] + [(c, (keys["checkpoint"] == c).to_numpy()) for c in A.CHECKPOINTS]
    rows = []
    for ci, cause in enumerate(r["causes"]):
        for scope, keep in scopes:
            for mi, m in enumerate(r["deleted"]):
                e = r["effects"][:, keep, ci, mi, :].astype("float64")           # [seeds, rows, 4]
                used = ~np.isnan(e[0, :, 0])
                if not used.any():
                    continue
                e = e[:, used]
                top, random = np.abs(e[..., 0]).mean(axis=0), np.abs(e[..., 2]).mean(axis=0)   # per row, over seeds
                lo, hi = cluster_ci(top - random, students[keep][used], boot["n"], boot["seed"])
                clear = np.abs(e[..., 1]) > 1e-4                                 # a stated contribution to speak of
                rows.append(dict(**head_columns(name, r, str(cause)), checkpoint=scope, deleted=int(m), n=int(used.sum()),
                                 events_visible=r["n_events"][keep][used].mean(),
                                 change_top=top.mean(), change_random=random.mean(), ratio=top.mean() / random.mean(),
                                 difference=(top - random).mean(), difference_lo=lo, difference_hi=hi,
                                 top_larger=(np.abs(e[..., 0]) > np.abs(e[..., 2])).mean(),
                                 stated_top=np.abs(e[..., 1]).mean(),
                                 corr_stated_change=np.corrcoef(e[..., 1].ravel(), e[..., 0].ravel())[0, 1],
                                 same_direction=(np.sign(e[..., 0]) == np.sign(e[..., 1]))[clear].mean()))
    return pd.DataFrame(rows)


def other_student(keys: pd.DataFrame, seed: int) -> np.ndarray:
    """For each row, the row of another student at the same checkpoint (a random cycle within it)."""
    rng = np.random.default_rng(seed)
    partner = np.arange(len(keys))
    for idx in keys.groupby("time").indices.values():
        order = rng.permutation(idx)
        partner[order] = np.roll(order, 1)
    return partner


def summarise(values: np.ndarray, students: np.ndarray, boot: dict, prefix: str = "") -> dict:
    """Means of the three agreement measures; an interval for the top-k overlap."""
    out = {f"{prefix}{m}": np.nanmean(values[:, j]) for j, m in enumerate(MEASURES)}
    if not prefix:
        out["top_overlap_lo"], out["top_overlap_hi"] = cluster_ci(values[:, 0], students, boot["n"], boot["seed"])
    return out


def seed_table(name: str, r: dict, cfg: dict) -> pd.DataFrame:
    keys, k, boot = frame(name, r), cfg["top_k"], cfg["bootstrap"]
    students = keys["student_id"].to_numpy()
    flagged = M.flag_top(keys["risk"].to_numpy(), keys["time"].to_numpy(), cfg["capacity"])
    partner = other_student(keys, cfg["seed"])
    rows = []
    for ci, cause in enumerate(r["causes"]):
        each = centred(r["reasons"][..., ci].astype("float64"))                  # [seeds, N, R]
        mean = each.mean(axis=0)
        pairs = np.mean([agreement(each[a], each[b], k) for a, b in combinations(range(len(each)), 2)], axis=0)
        shown = np.mean([agreement(e, mean, k) for e in each], axis=0)           # one seed against what the DSS shows
        reference = agreement(mean, mean[partner], k)
        for scope, keep in (("all", np.ones(len(keys), dtype=bool)), ("flagged", flagged), ("not flagged", ~flagged)):
            rows.append(dict(**head_columns(name, r, str(cause)), scope=scope, n=int(keep.sum()), top_k=k,
                             n_seeds=len(each), n_reasons=each.shape[2],
                             **summarise(pairs[keep], students[keep], boot),
                             **summarise(shown[keep], students[keep], boot, "vs_average_"),
                             **summarise(reference[keep], students[keep], boot, "other_student_")))
    return pd.DataFrame(rows)


def checkpoint_table(name: str, r: dict, cfg: dict) -> pd.DataFrame:
    keys, k, boot = frame(name, r), cfg["top_k"], cfg["bootstrap"]
    students = keys["student_id"].to_numpy()
    flagged = M.flag_top(keys["risk"].to_numpy(), keys["time"].to_numpy(), cfg["capacity"])
    row_of = pd.Series(np.arange(len(keys)), index=pd.MultiIndex.from_frame(keys[["student_id", "time"]]))
    nxt = row_of.reindex(pd.MultiIndex.from_arrays([keys["student_id"], keys["time"] + 1])).to_numpy()
    first = np.flatnonzero(~np.isnan(nxt))                                       # rows with a next checkpoint
    second = nxt[first].astype(int)
    partner = other_student(keys, cfg["seed"])[second]                           # another student at the next checkpoint
    time = keys["time"].to_numpy()[first]
    names = [f"sem{t // 3 + 1} {A.CHECKPOINTS[t % 3]} -> " + (A.CHECKPOINTS[t % 3 + 1] if t % 3 < 2 else f"sem{t // 3 + 2} seq1")
             for t in time]
    kind = np.where(time % 3 < 2, "within a semester", "into the next semester")
    scopes = [("all", "all", np.ones(len(first), dtype=bool))]
    scopes += [("kind", v, kind == v) for v in pd.unique(kind)]
    scopes += [("transition", v, np.array(names) == v) for v in pd.unique(np.array(names)[np.argsort(time, kind="stable")])]
    scopes += [("flagged before", v, flagged[first] == f) for v, f in (("flagged", True), ("not flagged", False))]
    rows = []
    for ci, cause in enumerate(r["causes"]):
        mean = centred(r["reasons"][..., ci].astype("float64")).mean(axis=0)
        own, reference = agreement(mean[first], mean[second], k), agreement(mean[first], mean[partner], k)
        risk = np.clip(r["risk"], 1e-7, 1 - 1e-7)                                # logit change of the risk between the two
        change = np.abs(np.log(risk[second] / (1 - risk[second])) - np.log(risk[first] / (1 - risk[first])))
        for scope, value, keep in scopes:
            if keep.any():
                rows.append(dict(**head_columns(name, r, str(cause)), scope=scope, transition=value, n=int(keep.sum()),
                                 top_k=k, risk_change=change[keep].mean(),
                                 **summarise(own[keep], students[first][keep], boot),
                                 **summarise(reference[keep], students[first][keep], boot, "other_student_")))
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["compute", "tables", "all"])
    step = parser.parse_args().step
    full = X.load_config()
    cfg = {**full["checks"], "capacity": full["capacity"]}
    if step in ("compute", "all"):
        ws = T.Workspace()
        for name in full["runs"]:
            compute(ws, name, cfg)
    if step in ("tables", "all"):
        loaded = [(name, load(name)) for name in full["runs"]]
        for file, table in (("explanation_faithfulness", faithfulness_table), ("explanation_stability_seeds", seed_table),
                            ("explanation_stability_checkpoints", checkpoint_table)):
            out = pd.concat([table(name, r, cfg) for name, r in loaded], ignore_index=True).round(4)
            out.to_csv(RESULTS_DIR / f"{file}.csv", index=False)
            log.info("%s: %d rows", file, len(out))


if __name__ == "__main__":
    main()
