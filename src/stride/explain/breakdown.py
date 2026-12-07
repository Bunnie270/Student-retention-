"""T18 explanation breakdown per prediction.

STRIDE's logit is the exact sum of the head's parts (T9):
    intercept + static + history + recent + momentum + non_academic + residual
For every out-of-fold prediction the parts are computed with the model that did not train on
that student, and averaged over the training seeds (the average of exact sums is again exact).

  static        entry profile (one shape function per static feature)
  history       cumulative record, pass-mark persistence, recovery history
  recent        the visible events of the current semester (marks, absences, payments, ...)
  momentum      recent change and own-baseline deviation
  non_academic  dated fee / sanction / admin features and the real fee flags
  residual      the unexplained remainder (a small network on the encoder output)

residual_share = |residual| / sum of |part| over the six parts above (the intercept is the
baseline, not an explanation of the individual). A prediction whose residual_share is above the
fixed threshold in configs/explain.yaml is marked explanation_incomplete.

In the semi layer there is one breakdown per dropout cause (academic, admin).

    python -m stride.explain.breakdown compute    parts from the saved models -> artifacts/explain/
    python -m stride.explain.breakdown tables     results tables from those parts
    python -m stride.explain.breakdown all

Outputs
  results/explanation_parts.csv      one row per prediction and dropout cause
  results/explanation_summary.csv    composition and incomplete share per run, semester, checkpoint
  results/explanation_groups.csv     the same split by flagged / not flagged and by outcome
  results/explanation_quality.csv    accuracy of the full score and of the score without the residual
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import torch
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR, ROOT
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.models import train as T
from stride.models.head import PARTS, Stride

log = logging.getLogger(__name__)
EXPLAIN_DIR = ROOT / "artifacts" / "explain"
EXPLAINED = [p for p in PARTS if p not in ("intercept", "residual")]
SHARED = [p for p in PARTS if p != "intercept"]                    # parts that enter the residual share
# breakdowns saved before the `interaction` part existed have these seven parts, in this order
LEGACY_PARTS = ["intercept", "static", "history", "recent", "momentum", "non_academic", "residual"]


def load_config(path=CONFIGS_DIR / "explain.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_data(ws: T.Workspace, name: str):
    run = next(r for r in T.load_config()["runs"] if r["name"] == name)
    return run, ws.run(run["name"], run["layer"], run["fee_flags"], label=run.get("label", T.MAIN_LABEL))


def load_model(path, n_causes: int):
    saved = torch.load(path, weights_only=False)
    model = Stride(saved["prep"], n_causes, *T.model_configs(T.load_config(), saved["hp"], saved["overrides"]))
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved["prep"]


def compute(ws: T.Workspace, name: str, seeds=None, artifacts=None, out_dir=None, base: str | None = None) -> dict:
    """Seed-averaged out-of-fold contributions of a run.

    Returns (and saves) parts [N, len(PARTS), K], features [N, F, K], the feature names and the
    row keys, for the N development rows of the run. `base`: the T10 run whose rows and label a
    variant run (models saved under `name`) shares.
    """
    run, data = run_data(ws, base or name)
    seeds = seeds if seeds is not None else T.load_config()["train"]["seeds"]
    artifacts = artifacts or T.ARTIFACTS / name
    dev = np.flatnonzero(data.fold != HOLDOUT_FOLD)
    position = np.full(len(data.rows), -1)
    position[dev] = np.arange(len(dev))
    parts = np.zeros((len(dev), len(PARTS), data.n_causes), dtype="float64")
    features, names = None, None
    for seed in seeds:
        for f in sorted(set(data.fold) - {HOLDOUT_FOLD}):
            model, prep = load_model(artifacts / f"seed{seed}_fold{f}.pt", data.n_causes)
            tab = prep.transform(data.rows)
            if names is None:
                names = list(model.head.feature_names)
                features = np.zeros((len(dev), len(names), data.n_causes), dtype="float64")
            assert list(model.head.feature_names) == names, "feature list differs between models of a run"
            with torch.no_grad():
                for rows in T.student_batches(data, np.flatnonzero(data.fold == f), 512):
                    out = T.run_model(model, data, tab, rows)
                    parts[position[rows]] += torch.stack([out["parts"][p] for p in PARTS], dim=1).numpy()
                    features[position[rows]] += out["feature_contrib"].numpy()
        log.info("%s seed %d done", name, seed)
    parts, features = parts / len(seeds), features / len(seeds)
    result = dict(parts=parts.astype("float32"), features=features.astype("float32"), feature_names=np.array(names),
                  feature_parts=np.array(model.head.feature_parts), causes=np.array(data.causes), part_names=np.array(PARTS),
                  event=data.event.numpy()[dev], keys=data.rows.iloc[dev][A.ID].to_numpy(dtype=str),
                  fold=data.fold[dev], layer=run["layer"], label=data.label, n_seeds=len(seeds))
    out_dir = out_dir or EXPLAIN_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}.npz", **result)
    return result


def load(name: str, out_dir=None) -> dict:
    with np.load((out_dir or EXPLAIN_DIR) / f"{name}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def residual_share(parts: pd.DataFrame) -> pd.Series:
    """|residual| as a share of the total absolute contribution of the non-intercept parts."""
    total = parts[SHARED].abs().sum(axis=1)
    return (parts["residual"].abs() / total.where(total > 0)).fillna(0.0)


def parts_table(name: str, r: dict, threshold: float) -> pd.DataFrame:
    """One row per prediction and dropout cause, with the parts, the logit and the residual share."""
    causes = [str(c) for c in r["causes"]]
    keys = pd.DataFrame(r["keys"], columns=A.ID).astype({"sem_in_programme": int})
    saved = [str(p) for p in r["part_names"]] if "part_names" in r else LEGACY_PARTS
    assert r["parts"].shape[1] == len(saved)
    logits = r["parts"].sum(axis=1)                                         # [N, K]
    hazard = np.exp(logits) / (1 + np.exp(logits).sum(axis=1, keepdims=True))
    frames = []
    for k, cause in enumerate(causes):
        if not cause.startswith("dropout"):
            continue
        t = keys.copy()
        t.insert(0, "run", name)
        t.insert(1, "layer", str(r["layer"]))
        t.insert(2, "label", A.MAIN_LABEL if str(r["label"]) == T.MAIN_LABEL else str(r["label"]))
        t["fold"], t["cause"] = r["fold"], cause
        t["y"] = (r["event"] == k + 1).astype(int)
        for part in PARTS:                                                  # a part the saved model did not have is 0
            t[part] = r["parts"][:, saved.index(part), k] if part in saved else 0.0
        t["logit"], t["hazard"] = logits[:, k], hazard[:, k]
        t["residual_share"] = residual_share(t)
        t["explanation_incomplete"] = (t["residual_share"] > threshold).astype(int)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def composition(g: pd.DataFrame) -> dict:
    """Mean absolute contribution of each part, its share of the total, and the residual statistics."""
    absolute = g[SHARED].abs().mean()
    out = {"n": len(g), "events": int(g["y"].sum())}
    out.update({f"abs_{p}": absolute[p] for p in SHARED})
    out.update({f"share_{p}": absolute[p] / absolute.sum() for p in SHARED})
    out.update(residual_share_mean=g["residual_share"].mean(), residual_share_median=g["residual_share"].median(),
               residual_share_p90=g["residual_share"].quantile(0.9), incomplete_share=g["explanation_incomplete"].mean())
    return out


def add_flags(parts: pd.DataFrame, capacity: float) -> pd.DataFrame:
    """flagged = top share by the run's dropout risk at each checkpoint (risk = sum over dropout causes)."""
    risk = parts.groupby(["run"] + A.ID)["hazard"].transform("sum")
    ck = parts["sem_in_programme"] * 10 + parts["checkpoint"].map(A.CHECKPOINTS.index)
    flagged = np.zeros(len(parts), dtype=bool)
    for _, g in parts.groupby(["run", "cause"]):
        flagged[g.index] = M.flag_top(risk[g.index].to_numpy(), ck[g.index].to_numpy(), capacity)
    return parts.assign(risk=risk, flagged=flagged.astype(int))


def summary_tables(parts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    head = ["run", "layer", "label", "cause"]
    scopes = [(parts.assign(sem_in_programme=0, checkpoint="all"), "pooled"),
              (parts.assign(checkpoint="all"), "semester"), (parts, "checkpoint")]
    summary = pd.DataFrame([dict(zip(head + ["sem_in_programme", "checkpoint"], key), scope=scope, **composition(g))
                            for frame, scope in scopes
                            for key, g in frame.groupby(head + ["sem_in_programme", "checkpoint"], sort=False)])
    groups = []
    for column, labels in (("flagged", {1: "flagged", 0: "not flagged"}), ("y", {1: "drops out", 0: "does not drop out"})):
        for key, g in parts.groupby(head + [column], sort=False):
            groups.append(dict(zip(head, key[:-1]), split=column, group=labels[key[-1]], **composition(g)))
    quality = []
    for key, g in parts.groupby(head, sort=False):
        y = g["y"].to_numpy()
        explained = g["logit"] - g["residual"]
        complete = g["explanation_incomplete"] == 0
        quality.append(dict(zip(head, key), n=len(g), events=int(y.sum()),
                            auroc_full=M.auroc(y, g["logit"].to_numpy()), auroc_without_residual=M.auroc(y, explained.to_numpy()),
                            auroc_complete=M.auroc(y[complete], g.loc[complete, "logit"].to_numpy()),
                            auroc_incomplete=M.auroc(y[~complete], g.loc[~complete, "logit"].to_numpy()),
                            events_incomplete=int(y[~complete].sum()),
                            corr_full_explained=float(np.corrcoef(g["logit"], explained)[0, 1])))
    return summary.round(4), pd.DataFrame(groups).round(4), pd.DataFrame(quality).round(4)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["compute", "tables", "all"])
    step = parser.parse_args().step
    cfg = load_config()
    if step in ("compute", "all"):
        ws = T.Workspace()
        for name in cfg["runs"]:
            compute(ws, name)
    if step in ("tables", "all"):
        parts = add_flags(pd.concat([parts_table(n, load(n), cfg["incomplete_threshold"]) for n in cfg["runs"]],
                                    ignore_index=True), cfg["capacity"])
        summary, groups, quality = summary_tables(parts)
        parts.drop(columns="risk").to_csv(RESULTS_DIR / "explanation_parts.csv", index=False, float_format="%.4f")
        summary.to_csv(RESULTS_DIR / "explanation_summary.csv", index=False)
        groups.to_csv(RESULTS_DIR / "explanation_groups.csv", index=False)
        quality.to_csv(RESULTS_DIR / "explanation_quality.csv", index=False)
        log.info("wrote %d prediction rows", len(parts))


if __name__ == "__main__":
    main()
