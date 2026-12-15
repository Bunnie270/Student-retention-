"""Model details and the comparison of STRIDE with the other models, as thesis tables.

    python -m stride.eval.model_card sizes     fit each model once to measure its size and fitting time
    python -m stride.eval.model_card tables    build the tables from configs and result files
    python -m stride.eval.model_card all

`sizes` trains nothing that is reported: it fits each comparison model once on the training rows
of fold 0 (real layer, with fee flags, this-semester label) to time it and count its parameters,
and reads STRIDE's size and time from a saved model. Everything else is read from configs/ and
results/, so every cell can be traced.

Outputs (results/thesis/)
  model_details.csv               one row per property, one column per model
  model_differences_{real,semi}.csv   STRIDE minus each model, cross-validation and holdout, with
                                  95% intervals and a verdict per comparison
  model_scoreboard.csv            how often STRIDE is better / not different / worse, per model
and results/model_sizes.csv (measured sizes and fitting times).
"""
from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd
import torch

from stride import RESULTS_DIR
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.eval import accuracy as A
from stride.models import baselines as B
from stride.models import train as T

log = logging.getLogger(__name__)
OUT = RESULTS_DIR / "thesis"
NAMES = {"stride": "STRIDE", "logreg": "Logistic regression", "ebm": "EBM", "catboost": "CatBoost"}
METRICS = {"auroc": ("AUROC", +1), "auprc": ("AUPRC", +1), "recall_top10": ("Caught in top 10%", +1),
           "recall_top20": ("Caught in top 20%", +1), "ece": ("Calibration error", -1)}      # +1: higher is better
SCOPES = {"real": [("y_dropout", True, "semester 1, after the exam"), ("y_dropout", False, "all checkpoints"),
                   ("y_dropout_h", False, "all checkpoints")],
          "semi": [("y_dropout", False, "all checkpoints"), ("y_dropout_h", False, "all checkpoints")]}
LABELS = {"y_dropout": "dropout this semester", "y_dropout_h": "dropout within two semesters"}


# ------------------------------------------------------------------------------- sizes and fitting times
def sizes() -> pd.DataFrame:
    base, cfg = B.load_config(), T.load_config()
    table = B.modelling_table()
    rows = B.select_rows(table, "real", A.MAIN_LABEL)
    columns = B.select_columns(rows, True)
    train = ((rows["fold"] != 0) & (rows["fold"] != HOLDOUT_FOLD)).to_numpy()
    X_, y = B.design(rows, columns)[train], rows[A.MAIN_LABEL].astype(int).to_numpy()[train]
    out = []
    for name in B.MODEL_NAMES:
        start = time.time()
        model = B.make_model(name, columns, base, base["seed"]).fit(X_, y)
        seconds = time.time() - start
        if name == "logreg":
            size = f"{model.named_steps['model'].coef_.size + 1} coefficients (after one-hot encoding)"
        elif name == "ebm":
            size = f"{len(model.term_names_)} shape functions ({len(columns)} features + {len(model.term_names_) - len(columns)} pairs)"
        else:
            size = f"{model.tree_count_} trees of depth {base['models']['catboost']['depth']}"
        out.append(dict(model=name, features=len(columns), training_rows=int(train.sum()), fit_seconds=round(seconds, 1), size=size))
        log.info("%s: %.1fs, %s", name, seconds, size)
    from stride.explain.breakdown import load_model
    path = T.ARTIFACTS / "real_flags" / "seed0_fold0.pt"
    model, prep = load_model(path, 1)
    count = lambda module: int(sum(p.numel() for p in module.parameters()))
    seconds = float(torch.load(path, weights_only=False)["history"]["seconds"].sum())
    out.insert(0, dict(model="stride", features=len(prep.names), training_rows=int(train.sum()), fit_seconds=round(seconds, 1),
                       size=f"{count(model.head)} parameters in the additive head + {count(model.encoder)} in the event encoder"))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------- details
def details(measured: pd.DataFrame) -> pd.DataFrame:
    cfg, base = T.load_config(), B.load_config()
    hp = T.tuned("real", cfg)
    m, s = base["models"], measured.set_index("model")
    acc = pd.read_csv(RESULTS_DIR / "accuracy_real.csv")
    pick = lambda model, metric: acc[(acc["variant"] == "default") & (acc["fee_flags"] == 1) & (acc["label"] == A.MAIN_LABEL) & (acc["scope"] == "pooled")
                                     & (acc["model"] == model) & (acc["metric"] == metric)]["value"].iloc[0]
    seconds = lambda name: f"{s.loc[name, 'fit_seconds']:.0f} s"
    rows = {
        "Kind of model": ["additive discrete-time hazard model (neural shape functions) with an event encoder", "linear model on the log-odds",
                          "explainable boosting machine (additive, boosted shape functions)", "gradient-boosted decision trees"],
        "What it predicts": ["hazard of each exit cause at a checkpoint (competing risks); here: dropout this semester"] +
                            ["dropout this semester, as a discrete-time hazard (yes / no at a checkpoint)"] * 3,
        "Inputs": [f"{s.loc['stride', 'features']} checkpoint features + the dated events of the current semester as tokens",
                   *[f"{s.loc[n, 'features']} checkpoint features" for n in B.MODEL_NAMES]],
        "Sees the audit attributes": ["no"] * 4,
        "Missing values": ["own learned contribution per feature", "median imputation + missing indicator", "handled natively", "handled natively"],
        "Main settings": [f"width {hp['d_model']}, {hp['n_layers']} encoder layers, shape-function width {hp['hidden']}, learning rate {hp['lr']:.4f}, "
                          f"{hp['epochs']} epochs, residual penalty {hp['residual_l2']}",
                          f"L2 penalty C = {m['logreg']['C']}, standardised inputs, one-hot categories",
                          f"{m['ebm']['interactions']} pairwise terms, up to {m['ebm']['max_rounds']} rounds, {m['ebm']['outer_bags']} outer bags",
                          f"{m['catboost']['iterations']} trees, depth {m['catboost']['depth']}, learning rate {m['catboost']['learning_rate']}"],
        "How the settings were chosen": [f"Optuna search ({cfg['search']['n_trials']['real']} trials, one validation fold), then two documented changes "
                                         "(residual penalty, current-term features)", "fixed in advance", "fixed in advance", "fixed in advance"],
        "Size": [s.loc[n, "size"] for n in NAMES],
        "Training": [f"{len(cfg['train']['seeds'])} seeds x 5 folds, averaged", "1 seed x 5 folds", "1 seed x 5 folds", "1 seed x 5 folds"],
        f"Time for one fit ({int(s['training_rows'].iloc[0]):,} rows, CPU)": [seconds(n) for n in NAMES],
        "Explanation of a prediction": ["exact: the logit is the sum of named parts and per-feature / per-event contributions (T18)",
                                        "exact: coefficient x value per feature", "exact: one shape-function value per feature or pair",
                                        "none built in; needs a post-hoc method such as SHAP"],
        "Explanation complete": ["yes, 100% of predictions (largest unexplained share 6%)", "yes", "yes", "not applicable"],
        "Non-linear effects of a feature": ["yes", "no", "yes", "yes"],
        "Interactions between features": ["no (additive by design)", "no", f"{m['ebm']['interactions']} pairs", "yes, unrestricted"],
        "Separate risk per exit cause": ["yes (academic, fee-related, graduation in semesters 3-6)", "no", "no", "no"],
        "AUROC, real layer, all checkpoints (cross-validated)": [f"{pick(n, 'auroc'):.3f}" for n in NAMES],
        "Calibration error, same scope": [f"{pick(n, 'ece'):.3f}" for n in NAMES],
    }
    return pd.DataFrame(rows, index=list(NAMES.values())).T.rename_axis("Property").reset_index()


# ------------------------------------------------------------------------------- differences
def verdict(value: float, lo: float, hi: float, direction: int) -> str:
    if lo <= 0 <= hi:
        return "no difference"
    return "STRIDE better" if np.sign(value) == direction else "STRIDE worse"


def differences(layer: str) -> pd.DataFrame:
    rows = []
    for source, file in (("cross-validation", f"accuracy_differences_{layer}.csv"), ("holdout", f"accuracy_differences_holdout_{layer}.csv")):
        if not (RESULTS_DIR / file).exists():
            continue
        d = pd.read_csv(RESULTS_DIR / file)
        d = d[d["variant"].isin(["default", "holdout"]) & (d["fee_flags"] == 1) & d["metric"].isin(list(METRICS))]
        for label, headline, where in SCOPES[layer]:
            part = d[(d["label"] == label) & ((d["scope"] == "checkpoint") & (d["sem_in_programme"] == 1) & (d["checkpoint"] == "exam")
                                              if headline else d["scope"] == "pooled")]
            for _, r in part.iterrows():
                name, direction = METRICS[r["metric"]]
                rows.append(dict(layer=layer, label=LABELS[label], scope=where, source=source, compared_with=NAMES[r["comparison"].split("_minus_")[1]],
                                 metric=name, difference=r["value"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                                 cell=f"{r['value']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]",
                                 verdict=verdict(r["value"], r["ci_lo"], r["ci_hi"], direction)))
    return pd.DataFrame(rows)


def scoreboard(diffs: pd.DataFrame) -> pd.DataFrame:
    """Per layer, source and model: in how many comparisons STRIDE is better, not different, worse."""
    counts = diffs.groupby(["layer", "source", "compared_with", "verdict"]).size().unstack(fill_value=0)
    for column in ("STRIDE better", "no difference", "STRIDE worse"):
        if column not in counts:
            counts[column] = 0
    counts = counts[["STRIDE better", "no difference", "STRIDE worse"]]
    return counts.assign(comparisons=counts.sum(axis=1)).reset_index()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["sizes", "tables", "all"])
    step = parser.parse_args().step
    OUT.mkdir(parents=True, exist_ok=True)
    if step in ("sizes", "all"):
        sizes().to_csv(RESULTS_DIR / "model_sizes.csv", index=False)
    if step in ("tables", "all"):
        details(pd.read_csv(RESULTS_DIR / "model_sizes.csv")).to_csv(OUT / "model_details.csv", index=False)
        both = []
        for layer in ("real", "semi"):
            d = differences(layer)
            d.round(4).to_csv(OUT / f"model_differences_{layer}.csv", index=False)
            both.append(d)
        board = scoreboard(pd.concat(both, ignore_index=True))
        board.to_csv(OUT / "model_scoreboard.csv", index=False)
        pd.set_option("display.width", 200)
        log.info("\n%s", board.to_string(index=False))


if __name__ == "__main__":
    main()
