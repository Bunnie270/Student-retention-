"""T16 proxy leakage probe.

The audit attributes are never model inputs (hard rule 2), but the inputs can still reveal them.
A small classifier (the probe) is trained to recover each audit attribute from:

  features                 the feature matrix the comparison models use
  features_no_fee          the same without the fee features (real fee flags and dated fee features)
  static / academic / fee  parts of the feature matrix, to locate where a proxy comes from
  risk_score               STRIDE's predicted dropout risk alone
  representation           STRIDE's internal representation of the student at the checkpoint
  representation_no_fee    the same from the model trained without fee information
                           (real layer: no fee flags; semi layer: no fee, sanction or admin
                           tokens and no dated non-academic features)

One row per student: the exam checkpoint of each semester. Probes: logistic regression and a
small gradient-boosted model, cross-validated on the project's folds (grouped by student).
Reported: the probe's out-of-fold AUROC with a 95% bootstrap interval over students.
0.5 = the attribute cannot be recovered; 1.0 = it can be read off exactly.

Representations: the five fold models of seed 0 give five different representation spaces, so
each is probed separately and the AUROCs are averaged (`auroc_sd_models` is their spread).
In the real layer the encoder never sees the fee flags (they enter the head only), so the two
real-layer representations differ only in what training pushed into them.

    python -m stride.fairness.proxy            everything
    python -m stride.fairness.proxy static     only the single-feature table

Outputs: results/proxy_probe_{real,semi}.csv, and results/proxy_probe_static_features.csv
(the boosted probe on each static feature alone, to show where a proxy comes from)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stride import RESULTS_DIR
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.data.loaders import AUDIT_COLUMNS, REAL_SEMESTERS, load_dataset
from stride.eval import metrics as M
from stride.fairness.groups import load_config, student_groups
from stride.features.build import FEATURES, feature_columns
from stride.models import ablations
from stride.models import baselines as B
from stride.models import train as T
from stride.models.head import Stride, hazards

log = logging.getLogger(__name__)
TARGETS = {"gender": "male", "international": "international", "special_needs": "yes", "marital": "other"}
FAMILY = {name: family for name, family, *_ in FEATURES}
PROBES = ["logreg", "gbm"]


def feature_sets(rows: pd.DataFrame, cfg: dict) -> dict[str, list[str]]:
    """Columns of each probed part of the feature matrix (constant or empty columns dropped)."""
    p = cfg["proxy"]
    usable = [c for c in feature_columns(fee_flags=True) if rows[c].nunique(dropna=True) > 1]
    assert not set(usable) & set(AUDIT_COLUMNS)
    fee = [c for c in usable if c in p["fee_features"]]
    return {"features": usable, "features_no_fee": [c for c in usable if c not in fee],
            "static": [c for c in usable if FAMILY[c] == "static"],
            "academic": [c for c in usable if FAMILY[c] in p["academic_families"]], "fee": fee}


def probe(X, y: np.ndarray, fold: np.ndarray, kind: str, cfg: dict, columns: list[str] | None = None) -> np.ndarray:
    """Out-of-fold probability of the attribute. X: feature rows (with `columns`) or an array."""
    p = cfg["proxy"]
    out = np.full(len(y), np.nan)
    for f in np.unique(fold):
        train, test = fold != f, fold == f
        if kind == "gbm":
            data = X[columns].astype("float64").to_numpy() if columns else X
            model = HistGradientBoostingClassifier(**p["gbm"], random_state=p["seed"])
        elif columns:
            data = B.design(X, columns)
            model = B.make_model("logreg", columns, B.load_config(), p["seed"])
        else:
            data, model = X, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        fit = lambda rows: data[rows] if isinstance(data, np.ndarray) else data.loc[rows]
        out[test] = model.fit(fit(train), y[train]).predict_proba(fit(test))[:, 1]
    return out


def auroc_with_interval(y: np.ndarray, predictions: list[np.ndarray], n: int, seed: int) -> dict:
    """Mean AUROC over the prediction vectors (one, or one per representation space), with a bootstrap interval."""
    point = [M.auroc(y, p) for p in predictions]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        rows = rng.integers(0, len(y), len(y))
        draws.append(np.mean([M.auroc(y[rows], p[rows]) for p in predictions]))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return dict(auroc=float(np.mean(point)), ci_lo=lo, ci_hi=hi,
                auroc_sd_models=float(np.std(point, ddof=1)) if len(point) > 1 else np.nan)


def run_settings(name: str) -> dict:
    """The run dictionary of a T10 run or of a T11 ablation run."""
    cfg = T.load_config()
    known = {r["name"]: r for r in cfg["runs"]}
    known.update({e["run"]["name"]: e["run"] for e in ablations.plan(ablations.load_config(), cfg) if e["status"] == "run"})
    return known[name]


def representations(ws: T.Workspace, run_name: str, checkpoint: str, seed: int = 0) -> tuple[pd.DataFrame, list[np.ndarray], np.ndarray]:
    """Rows (development students at `checkpoint`), one representation matrix per fold model, and the
    out-of-fold dropout risk of those rows."""
    run = run_settings(run_name)
    data = ws.run(run["name"], run["layer"], run["fee_flags"], run.get("exclude_families", ()), run.get("label", T.MAIN_LABEL),
                  run.get("drop_token_types", ()), run.get("drop_state", ()))
    cfg = T.load_config()
    idx = np.flatnonzero(((data.rows["checkpoint"] == checkpoint) & (data.fold != HOLDOUT_FOLD)).to_numpy())
    position = {row: i for i, row in enumerate(idx)}
    spaces, risk = [], np.full(len(idx), np.nan)
    for f in sorted(set(data.fold) - {HOLDOUT_FOLD}):
        saved = torch.load(T.ARTIFACTS / run_name / f"seed{seed}_fold{f}.pt", weights_only=False)
        model = Stride(saved["prep"], data.n_causes, *T.model_configs(cfg, saved["hp"], saved["overrides"]))
        model.load_state_dict(saved["state_dict"])
        model.eval()
        tab = saved["prep"].transform(data.rows)
        space = np.zeros((len(idx), model.encoder.d_model), dtype="float32")
        with torch.no_grad():
            for rows in T.student_batches(data, idx, 512):
                out = T.run_model(model, data, tab, rows)
                where = [position[r] for r in rows]
                space[where] = out["repr"].numpy()
                held_out = data.fold[rows] == f
                p = hazards(out["logit"])[:, data.dropout_positions].sum(dim=1).numpy()
                risk[np.array(where)[held_out]] = p[held_out]
        spaces.append(space)
    return data.rows.iloc[idx].reset_index(drop=True), spaces, risk


def evaluate(rows: pd.DataFrame, target: np.ndarray, inputs: dict, cfg: dict) -> list[dict]:
    """One output row per input and probe. inputs: name -> list of columns, or list of arrays."""
    p, fold, out = cfg["proxy"], rows["fold"].to_numpy(), []
    for name, value in inputs.items():
        for kind in PROBES:
            if isinstance(value[0], str):
                predictions = [probe(rows, target, fold, kind, cfg, value)]
            else:
                predictions = [probe(x, target, fold, kind, cfg) for x in value]
            out.append(dict(input=name, probe=kind, n_inputs=len(value) if isinstance(value[0], str) else value[0].shape[1],
                            **auroc_with_interval(target, predictions, p["bootstrap_n"], p["seed"])))
    return out


def run_all(cfg: dict) -> pd.DataFrame:
    ws = T.Workspace()
    groups = student_groups(load_dataset(), cfg).set_index("student_id")
    p, out = cfg["proxy"], []
    for layer, runs in p["representation_runs"].items():
        with_fee, spaces, risk = representations(ws, runs["with_fee"], p["checkpoint"])
        _, spaces_no_fee, _ = representations(ws, runs["without_fee"], p["checkpoint"])
        for sem, rows in with_fee.groupby("sem_in_programme"):
            at = rows.index.to_numpy()
            rows = rows.reset_index(drop=True)
            inputs = dict(feature_sets(rows, cfg))
            inputs = {k: v for k, v in inputs.items() if v}
            inputs["risk_score"] = [risk[at].reshape(-1, 1)]
            inputs["representation"] = [s[at] for s in spaces]
            inputs["representation_no_fee"] = [s[at] for s in spaces_no_fee]
            for attribute, positive in TARGETS.items():
                target = (groups[attribute].reindex(rows["student_id"]).to_numpy() == positive).astype(int)
                head = dict(layer=layer, sem_in_programme=int(sem), checkpoint=p["checkpoint"], attribute=attribute,
                            positive=positive, students=len(rows), positives=int(target.sum()))
                out += [{**head, **row} for row in evaluate(rows, target, inputs, cfg)]
            log.info("%s semester %d done", layer, sem)
    return pd.DataFrame(out).round(4)


def static_feature_probe(cfg: dict) -> pd.DataFrame:
    """Which static feature reveals which attribute: the boosted probe on one feature at a time,
    for the students at the semester-1 exam checkpoint (static features do not change afterwards)."""
    table = B.modelling_table()
    rows = table[(table["sem_in_programme"] == 1) & (table["checkpoint"] == cfg["proxy"]["checkpoint"])
                 & (table["fold"] != HOLDOUT_FOLD)].reset_index(drop=True)
    groups = student_groups(load_dataset(), cfg).set_index("student_id")
    out = []
    for attribute, positive in TARGETS.items():
        target = (groups[attribute].reindex(rows["student_id"]).to_numpy() == positive).astype(int)
        for feature in feature_sets(rows, cfg)["static"]:
            prediction = probe(rows, target, rows["fold"].to_numpy(), "gbm", cfg, [feature])
            out.append(dict(attribute=attribute, positive=positive, feature=feature, students=len(rows),
                            positives=int(target.sum()),
                            **auroc_with_interval(target, [prediction], cfg["proxy"]["bootstrap_n"], cfg["proxy"]["seed"])))
    return pd.DataFrame(out).drop(columns="auroc_sd_models").round(4)


def main() -> None:
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    static = static_feature_probe(load_config())
    static.to_csv(RESULTS_DIR / "proxy_probe_static_features.csv", index=False)
    log.info("wrote %d single-feature rows", len(static))
    if sys.argv[1:] == ["static"]:                    # only the single-feature table
        return
    table = run_all(load_config())
    for layer in ["real", "semi"]:
        table[table["layer"] == layer].to_csv(RESULTS_DIR / f"proxy_probe_{layer}.csv", index=False)
    assert set(table.loc[table["layer"] == "real", "sem_in_programme"]) == set(REAL_SEMESTERS)
    log.info("wrote %d rows", len(table))


if __name__ == "__main__":
    main()
