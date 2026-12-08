"""Final test on the holdout students (hard rule 6: touched once).

The 20% of students set aside in T3 (fold -1) were never used for training, tuning, feature
choices or any reported number. Here every model is trained once on ALL development students
with the settings as they stand in configs/, predicts the holdout students, and is evaluated
with the metrics and bootstrap of T12.

  STRIDE              5 seeds (hard rule 7), hazards averaged, settings from configs/stride.yaml
  logreg, EBM, CatBoost   settings from configs/baselines.yaml
Runs: real layer with and without the fee flags, semi layer; both labels.

    python -m stride.eval.holdout

The script refuses to run when results/holdout_predictions.csv exists: the holdout has then been
used. Nothing may be changed in the models on the strength of these results.

Outputs
  results/holdout_predictions.csv                 one row per run and holdout risk-set row
  results/accuracy_holdout_{real,semi}.csv        as results/accuracy_{real,semi}.csv
  results/accuracy_differences_holdout_{real,semi}.csv
  results/holdout_vs_cv.csv                       holdout next to cross-validation, STRIDE and comparison models
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from stride import RESULTS_DIR
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.eval import accuracy as A
from stride.models import baselines as B
from stride.models import train as T

log = logging.getLogger(__name__)
PREDICTIONS = RESULTS_DIR / "holdout_predictions.csv"
COMPARED = ["auroc", "auprc", "recall_top10", "recall_top20", "ece"]


def stride_holdout(ws: T.Workspace, run: dict, cfg: dict, seeds=None) -> pd.DataFrame:
    """STRIDE trained on every development row of the run; seed-averaged dropout risk of the holdout rows."""
    data = ws.run(run["name"], run["layer"], run["fee_flags"], label=run.get("label", T.MAIN_LABEL))
    train, test = np.flatnonzero(data.fold != HOLDOUT_FOLD), np.flatnonzero(data.fold == HOLDOUT_FOLD)
    assert not set(data.rows["student_id"].iloc[train]) & set(data.rows["student_id"].iloc[test])
    hp, seeds = T.tuned(run["layer"], cfg), (seeds if seeds is not None else cfg["train"]["seeds"])
    total = np.zeros(len(test))
    for seed in seeds:
        start = time.time()
        model, _, tab, _ = T.fit(data, train, hp, cfg, seed=1000 * seed + 99)
        hazard, _ = T.predict(model, data, tab, test)
        total += hazard[:, data.dropout_positions].sum(axis=1)
        log.info("%-14s seed %d trained on %d rows, %3.0fs", run["name"], seed, len(train), time.time() - start)
    out = data.rows.iloc[test][A.ID].copy()
    out["y"] = np.isin(data.event[test].numpy(), [i + 1 for i in data.dropout_positions]).astype(int)
    out["p_stride"] = total / len(seeds)
    return out


def baseline_holdout(table: pd.DataFrame, layer: str, fee_flags: bool, label: str, cfg: dict, models=B.MODEL_NAMES) -> pd.DataFrame:
    """The comparison models trained on every development row; their risk for the holdout rows."""
    rows = B.select_rows(table, layer, label)
    columns = B.select_columns(rows, fee_flags)
    X_, y, fold = B.design(rows, columns), rows[label].astype(int).to_numpy(), rows["fold"].to_numpy()
    train, test = fold != HOLDOUT_FOLD, fold == HOLDOUT_FOLD
    out = rows.loc[test, A.ID].copy()
    out["y"] = y[test]
    for name in models:
        out[f"p_{name}"] = B.make_model(name, columns, cfg, cfg["seed"]).fit(X_[train], y[train]).predict_proba(X_[test])[:, 1]
    return out


def predict_all(ws: T.Workspace, cfg: dict, base: dict, runs=None, seeds=None, models=B.MODEL_NAMES) -> pd.DataFrame:
    frames = []
    for run in (runs if runs is not None else cfg["runs"]):
        label = A.MAIN_LABEL if run.get("label", T.MAIN_LABEL) == T.MAIN_LABEL else run["label"]
        s = stride_holdout(ws, run, cfg, seeds)
        b = baseline_holdout(ws.table, run["layer"], run["fee_flags"], label, base, models)
        both = b.merge(s, on=A.ID, validate="one_to_one", suffixes=("", "_stride"))
        assert len(both) == len(b) == len(s) and (both["y"] == both["y_stride"]).all()
        both = both.drop(columns="y_stride")
        for position, (column, value) in enumerate([("variant", "holdout"), ("layer", run["layer"]), ("fee_flags", int(run["fee_flags"])),
                                                    ("label", label)]):
            both.insert(position, column, value)
        both["fold"] = HOLDOUT_FOLD
        frames.append(both)
        log.info("%s (%s): %d holdout rows, %d students, %d events", run["name"], label, len(both), both["student_id"].nunique(),
                 int(both["y"].sum()))
    return pd.concat(frames, ignore_index=True)


def side_by_side(holdout: pd.DataFrame) -> pd.DataFrame:
    """Holdout against cross-validation: every model, pooled and at the semester-1 exam."""
    cv = pd.concat([pd.read_csv(RESULTS_DIR / f"accuracy_{layer}.csv") for layer in ("real", "semi")])
    cv = cv[cv["variant"] == "default"]
    keys = ["layer", "fee_flags", "label", "scope", "sem_in_programme", "checkpoint", "model", "metric"]
    pick = lambda t: t[t["metric"].isin(COMPARED) & ((t["scope"] == "pooled") | ((t["sem_in_programme"] == 1) & (t["checkpoint"] == "exam")
                                                                                 & (t["scope"] == "checkpoint")))]
    both = pick(holdout)[keys + ["n", "events", "value", "ci_lo", "ci_hi"]].merge(
        pick(cv)[keys + ["value", "ci_lo", "ci_hi"]], on=keys, suffixes=("_holdout", "_cv"))
    both["difference"] = both["value_holdout"] - both["value_cv"]
    both["cv_inside_holdout_interval"] = ((both["value_cv"] >= both["ci_lo_holdout"]) & (both["value_cv"] <= both["ci_hi_holdout"])).astype(int)
    return both.round(4)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if PREDICTIONS.exists():
        raise SystemExit(f"{PREDICTIONS} exists: the holdout has already been used (hard rule 6). Not running again.")
    cfg, base, evaluation = T.load_config(), B.load_config(), A.load_config()
    pred = predict_all(T.Workspace(), cfg, base)
    pred.to_csv(PREDICTIONS, index=False, float_format="%.6f")
    table, diffs = A.evaluate(pred, evaluation)
    for layer in ("real", "semi"):
        table[table["layer"] == layer].to_csv(RESULTS_DIR / f"accuracy_holdout_{layer}.csv", index=False)
        diffs[diffs["layer"] == layer].to_csv(RESULTS_DIR / f"accuracy_differences_holdout_{layer}.csv", index=False)
    side_by_side(table).to_csv(RESULTS_DIR / "holdout_vs_cv.csv", index=False)
    log.info("holdout evaluated: %d prediction rows, %d accuracy rows", len(pred), len(table))


if __name__ == "__main__":
    main()
