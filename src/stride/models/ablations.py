"""T11 ablations of STRIDE.

Each ablation retrains STRIDE with one thing removed and everything else as in its base run
(configs/stride.yaml): same label, folds, seeds and tuned settings. Because the folds and seeds
are the same, every difference below is paired: ablated minus full, on identical rows.

What is removed is listed in configs/ablations.yaml. Two points to keep in mind when reading:
  * removing a tabular feature family does not remove the raw events: the encoder still sees the
    marks, so it can partly rebuild a derived feature such as momentum;
  * the transformer output reaches the logit only through the residual, so "no_residual" removes
    the whole contribution of the transformer and of the cumulative-state token.

    python -m stride.models.ablations run [--layer real|semi]
    python -m stride.models.ablations collect

Outputs
  results/ablation_table.csv         one row per base run, ablation and scope
  results/ablation_predictions.csv   seed-averaged out-of-fold predictions of every ablated run
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from stride import CONFIGS_DIR, RESULTS_DIR
from stride.data.checkpoints import MAIN_CHECKPOINT
from stride.models import train as T

log = logging.getLogger(__name__)
SETTINGS = ["exclude_families", "drop_token_types", "drop_state", "overrides"]
METRICS = ["auroc", "auprc", "brier"]


def load_config(path=CONFIGS_DIR / "ablations.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def plan(cfg: dict, stride_cfg: dict) -> list[dict]:
    """One entry per (base run, ablation). status: run / reuse (trained already) / not_applicable."""
    bases = {r["name"]: r for r in stride_cfg["runs"]}
    out = []
    on_horizon = [a for a in cfg["ablations"] if a["name"] in cfg.get("horizon_ablations", [])]
    for base_name in cfg["bases"] + cfg.get("horizon_bases", []):
        base = bases[base_name]
        for a in (cfg["ablations"] if base_name in cfg["bases"] else on_horizon):
            entry = dict(base=base_name, ablation=a["name"], layer=base["layer"], removes=a["removes"])
            run = {**base, "name": f"{base_name}__{a['name']}", **{k: a[k] for k in SETTINGS if k in a}}
            if "fee_flags" in a:
                run["fee_flags"] = a["fee_flags"]
            if base["layer"] not in a.get("layers", ["real", "semi"]):
                entry.update(status="not_applicable", run=None, note="nothing to remove in this layer")
            elif base_name in a.get("same_as", {}):
                same = a["same_as"][base_name]
                entry.update(status="reuse", run=bases[same], note=f"same model as {same}")
            elif run["fee_flags"] == base["fee_flags"] and not any(k in a for k in SETTINGS):
                entry.update(status="not_applicable", run=None, note="the base run already has this removed")
            else:
                entry.update(status="run", run=run, note="")
            out.append(entry)
    return out


def run(ws: T.Workspace, cfg: dict, stride_cfg: dict, layer: str | None = None) -> None:
    for entry in plan(cfg, stride_cfg):
        if entry["status"] == "run" and layer in (None, entry["layer"]):
            T.cross_validate(ws, entry["run"], stride_cfg)


def scopes(layer: str) -> dict:
    """Row filters reported per run: all checkpoints, and for the real layer the headline checkpoint."""
    out = {"all": lambda d: np.ones(len(d), dtype=bool)}
    if layer == "real":
        sem, ck = MAIN_CHECKPOINT
        out[f"sem{sem}_{ck}"] = lambda d: ((d["sem_in_programme"] == sem) & (d["checkpoint"] == ck)).to_numpy()
    return out


def bootstrap_delta_auroc(students: np.ndarray, y: np.ndarray, p_full: np.ndarray, p_ablated: np.ndarray,
                          n: int, seed: int) -> tuple[float, float]:
    """95% interval of AUROC(ablated) - AUROC(full), resampling students with replacement."""
    rng = np.random.default_rng(seed)
    groups = list(pd.Series(np.arange(len(students))).groupby(students).indices.values())
    deltas = []
    for _ in range(n):
        rows = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        if len(set(y[rows])) == 2:
            deltas.append(roc_auc_score(y[rows], p_ablated[rows]) - roc_auc_score(y[rows], p_full[rows]))
    return tuple(np.percentile(deltas, [2.5, 97.5]))


def compare(full: pd.DataFrame, ablated: pd.DataFrame, layer: str, boot: dict) -> list[dict]:
    """Metrics of the ablated run against its base, per scope. Both frames come from T.collect_run."""
    m = full.merge(ablated, on=T.ID_COLUMNS, suffixes=("_full", ""))
    assert len(m) == len(full) == len(ablated) and (m["y"] == m["y_full"]).all(), "runs are not on the same rows"
    seeds = [c for c in ablated.columns if c.startswith("p_seed") and f"{c}_full" in m.columns]
    rows = []
    for scope, keep in scopes(layer).items():
        g = m[keep(m)]
        y = g["y"].to_numpy()
        a, f = T.metrics(y, g["p"]), T.metrics(y, g["p_full"])
        row = dict(scope=scope, n=a["n"], events=a["events"])
        for name in METRICS:
            row[f"{name}_full"], row[name], row[f"d_{name}"] = f[name], a[name], a[name] - f[name]
        row["d_auroc_lo"], row["d_auroc_hi"] = bootstrap_delta_auroc(
            g["student_id"].to_numpy(), y, g["p_full"].to_numpy(), g["p"].to_numpy(), boot["n"], boot["seed"])
        per_seed = [roc_auc_score(y, g[c]) - roc_auc_score(y, g[f"{c}_full"]) for c in seeds]
        row.update(n_seeds=len(seeds), d_auroc_seed_mean=np.mean(per_seed),
                   d_auroc_seed_sd=np.std(per_seed, ddof=1) if len(seeds) > 1 else np.nan)
        rows.append(row)
    return rows


def collect(cfg: dict, stride_cfg: dict, artifacts=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ablation table and the ablated predictions, for every run that is complete on disk."""
    artifacts = artifacts or T.ARTIFACTS
    n_files = len(stride_cfg["train"]["seeds"]) * 5
    done = lambda name: len(list((artifacts / name).glob("seed*_fold*.csv"))) >= n_files
    table, preds, cache = [], [], {}

    def load(run):
        if run["name"] not in cache:
            cache[run["name"]] = T.collect_run(run["name"], run["layer"], artifacts / run["name"],
                                               run.get("label", T.MAIN_LABEL))
        return cache[run["name"]]

    bases = {r["name"]: r for r in stride_cfg["runs"]}
    for e in plan(cfg, stride_cfg):
        head = {k: e[k] for k in ["layer", "base", "ablation", "removes", "status", "note"]}
        if e["status"] == "not_applicable":
            table.append(head)
            continue
        if not (done(e["base"]) and done(e["run"]["name"])):
            log.info("%s / %s: not finished yet, left out", e["base"], e["ablation"])
            continue
        ablated = load(e["run"])
        table += [{**head, **row} for row in compare(load(bases[e["base"]]), ablated, e["layer"], cfg["bootstrap"])]
        p = ablated[T.ID_COLUMNS + ["fold", "y", "p"]].copy()
        p.insert(0, "base", e["base"])
        p.insert(1, "ablation", e["ablation"])
        preds.append(p)
    return pd.DataFrame(table).round(4), pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["run", "collect"])
    parser.add_argument("--layer", choices=["real", "semi"])
    args = parser.parse_args()
    cfg, stride_cfg = load_config(), T.load_config()
    if args.step == "run":
        run(T.Workspace(), cfg, stride_cfg, args.layer)
    table, preds = collect(cfg, stride_cfg)
    table.to_csv(RESULTS_DIR / "ablation_table.csv", index=False)
    preds.to_csv(RESULTS_DIR / "ablation_predictions.csv", index=False, float_format="%.6f")
    pd.set_option("display.width", 250)
    cols = ["base", "ablation", "scope", "status", "auroc_full", "auroc", "d_auroc", "d_auroc_lo", "d_auroc_hi",
            "d_auprc", "d_brier"]
    log.info("\n%s", table[[c for c in cols if c in table.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
