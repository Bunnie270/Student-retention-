"""T7 comparison models: logistic regression, EBM and CatBoost.

Each model is a pooled discrete-time hazard: one row per (student, semester, checkpoint) in the
risk set, the label is the event at that row's horizon, and the semester and checkpoint
position are features (`ck_semester`, `ck_position`).

Runs (configs/baselines.yaml)
  * real layer (semesters 1-2) and semi layer (semesters 3-6) are trained and reported
    separately (hard rule 3); the semi layer is a method demonstration;
  * the real layer is run with and without the undated fee flags (hard rule 4);
  * labels: y_dropout (end of this semester) and y_dropout_h (by semester k + 2; rows whose
    window is not observed are left out).
Cross-validation: the 5 folds of results/splits.csv, grouped by student. Holdout students
(fold -1) are never used here; they are touched once, in T12.

Run as a script to write results/baseline_cv_predictions.csv and results/baseline_cv_summary.csv:
    python -m stride.models.baselines
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from stride import CONFIGS_DIR, RESULTS_DIR
from stride.data.checkpoints import HOLDOUT_FOLD, build_checkpoint_index, load_config as load_data_config, \
    make_splits, student_table
from stride.data.loaders import load_dataset
from stride.features.build import FEATURES, build_features, feature_columns
from stride.features.leakage import check_feature_names
from stride.features.visibility import KEY_COLUMNS

log = logging.getLogger(__name__)
ID_COLUMNS = KEY_COLUMNS[:3]
CATEGORICAL = [name for name, _, kind, *_ in FEATURES if kind == "categorical"]
MODEL_NAMES = ["logreg", "ebm", "catboost"]


def load_config(path=CONFIGS_DIR / "baselines.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_name(layer: str, fee_flags: bool, label: str) -> str:
    return f"{layer}_{'flags' if fee_flags else 'noflags'}_{label}"


def modelling_table(ds=None) -> pd.DataFrame:
    """Checkpoint index + features + fold, one row per risk-set row."""
    ds = ds or load_dataset()
    cfg = load_data_config()
    index = build_checkpoint_index(ds, cfg["horizon_semesters"])
    splits = make_splits(student_table(ds), cfg["seed"], cfg["holdout_fraction"], cfg["n_folds"])
    features = build_features(ds, index[KEY_COLUMNS])
    return index.merge(features, on=ID_COLUMNS, validate="one_to_one").merge(
        splits[["student_id", "fold"]], on="student_id", validate="many_to_one")


def select_rows(table: pd.DataFrame, layer: str, label: str) -> pd.DataFrame:
    """Rows of one layer with a known label."""
    rows = table[(table["layer"] == layer) & table[label].notna()]
    return rows.reset_index(drop=True)


def select_columns(rows: pd.DataFrame, fee_flags: bool, exclude_families=()) -> list[str]:
    """Feature columns for a run; columns with no value at all in these rows are dropped."""
    columns = [c for c in feature_columns(exclude_families, fee_flags) if rows[c].notna().any()]
    check_feature_names(columns)
    return columns


def design(rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Model matrix: numeric columns as float, categorical codes as strings."""
    X = rows[columns].copy()
    for c in columns:
        X[c] = X[c].astype("int64").astype(str) if c in CATEGORICAL else X[c].astype("float64")
    return X


def make_model(name: str, columns: list[str], cfg: dict, seed: int):
    """An unfitted estimator with fit(X, y) and predict_proba(X) on `design` frames."""
    categorical = [c for c in columns if c in CATEGORICAL]
    numeric = [c for c in columns if c not in CATEGORICAL]
    p = cfg["models"][name]
    if name == "logreg":
        prepare = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=p["min_category_frequency"]), categorical)])
        return Pipeline([("prepare", prepare),
                         ("model", LogisticRegression(C=p["C"], max_iter=p["max_iter"]))])
    if name == "ebm":
        types = ["nominal" if c in CATEGORICAL else "continuous" for c in columns]
        return ExplainableBoostingClassifier(feature_names=columns, feature_types=types,
                                             interactions=p["interactions"], max_rounds=p["max_rounds"],
                                             outer_bags=p["outer_bags"], random_state=seed, n_jobs=-1)
    if name == "catboost":
        return CatBoostClassifier(iterations=p["iterations"], learning_rate=p["learning_rate"],
                                  depth=p["depth"], cat_features=categorical, random_seed=seed,
                                  verbose=0, allow_writing_files=False)
    raise ValueError(f"unknown model {name}")


def cross_validate(rows: pd.DataFrame, columns: list[str], label: str, name: str, cfg: dict) -> np.ndarray:
    """Out-of-fold probabilities for the development rows (NaN for holdout rows)."""
    X, y, fold = design(rows, columns), rows[label].astype(int).to_numpy(), rows["fold"].to_numpy()
    out = np.full(len(rows), np.nan)
    for f in sorted(set(fold) - {HOLDOUT_FOLD}):
        train, val = (fold != f) & (fold != HOLDOUT_FOLD), fold == f
        assert not set(rows.loc[train, "student_id"]) & set(rows.loc[val, "student_id"])
        model = make_model(name, columns, cfg, cfg["seed"] + int(f)).fit(X[train], y[train])
        out[val] = model.predict_proba(X[val])[:, 1]
    return out


def summarise(pred: pd.DataFrame) -> pd.DataFrame:
    """Sanity summary of out-of-fold predictions (the full evaluation with CIs is T12)."""
    out = []
    groups = [("all", pred.assign(sem_in_programme=0, checkpoint="all"))] + [("checkpoint", pred)]
    for _, frame in groups:
        for (run, sem, ck), g in frame.groupby(["run", "sem_in_programme", "checkpoint"], sort=False):
            for m in MODEL_NAMES:
                y, p = g["y"].to_numpy(), g[f"p_{m}"].to_numpy()
                both = len(set(y)) == 2
                out.append(dict(
                    run=run, layer=g["layer"].iloc[0], fee_flags=g["fee_flags"].iloc[0], label=g["label"].iloc[0],
                    sem_in_programme=sem, checkpoint=ck, model=m, n=len(g), events=int(y.sum()),
                    auroc=round(roc_auc_score(y, p), 4) if both else np.nan,
                    auprc=round(average_precision_score(y, p), 4) if both else np.nan,
                    brier=round(brier_score_loss(y, p), 4)))
    return pd.DataFrame(out)


def run_all(table: pd.DataFrame, cfg: dict, models=MODEL_NAMES) -> pd.DataFrame:
    """Out-of-fold predictions of every model for every run, one row per (run, risk-set row)."""
    parts = []
    for run in cfg["runs"]:
        for label in cfg["labels"]:
            rows = select_rows(table, run["layer"], label)
            columns = select_columns(rows, run["fee_flags"])
            dev = rows["fold"] != HOLDOUT_FOLD
            out = rows.loc[dev, ID_COLUMNS + ["fold"]].copy()
            out.insert(0, "run", run_name(run["layer"], run["fee_flags"], label))
            out["layer"], out["fee_flags"], out["label"] = run["layer"], int(run["fee_flags"]), label
            out["y"] = rows.loc[dev, label].astype(int)
            for m in models:
                start = time.time()
                out[f"p_{m}"] = cross_validate(rows, columns, label, m, cfg)[dev.to_numpy()]
                log.info("%-28s %-9s %5d features %6d rows  %5.0fs", out["run"].iloc[0], m,
                         len(columns), int(dev.sum()), time.time() - start)
            parts.append(out)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    pred = run_all(modelling_table(), cfg)
    summary = summarise(pred)
    RESULTS_DIR.mkdir(exist_ok=True)
    pred.to_csv(RESULTS_DIR / "baseline_cv_predictions.csv", index=False, float_format="%.6f")
    summary.to_csv(RESULTS_DIR / "baseline_cv_summary.csv", index=False)
    pd.set_option("display.width", 200)
    log.info("%s", summary[summary["checkpoint"] == "all"].drop(
        columns=["sem_in_programme", "checkpoint", "layer", "fee_flags", "label"]).to_string(index=False))


if __name__ == "__main__":
    main()
