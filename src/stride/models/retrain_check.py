"""Does retraining STRIDE from nothing reproduce the saved models?

The end-to-end pipeline run reused the saved STRIDE models. This check retrains the runs of
configs/stride.yaml from scratch (same code, settings, folds and seeds) into a separate folder
and compares each fit with the saved one:

  weights       largest absolute difference over all parameters of the model
  predictions   largest absolute difference of the out-of-fold dropout probabilities
and, per run, the seed-averaged predictions and their AUROC / AUPRC.

The saved models in artifacts/stride/ are read only. Training uses several CPU threads, so
floating-point sums may be ordered differently between runs: "identical to many decimals" is a
possible outcome, and the table says which it is.

    python -m stride.models.retrain_check train | compare | all      [--runs real_flags ...]

Outputs: results/retrain_check_fits.csv (one row per fit), results/retrain_check_runs.csv
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import torch

from stride import RESULTS_DIR, ROOT
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.models import train as T

log = logging.getLogger(__name__)
FRESH = ROOT / "artifacts" / "retrain_check"


def train(runs: list[str]) -> None:
    cfg = T.load_config()
    ws = T.Workspace()
    for run in cfg["runs"]:
        if run["name"] in runs:
            T.cross_validate(ws, run, cfg, out_dir=FRESH / run["name"])


def compare_fit(saved_dir, fresh_dir, stem: str) -> dict:
    old, new = (torch.load(d / f"{stem}.pt", weights_only=False)["state_dict"] for d in (saved_dir, fresh_dir))
    assert old.keys() == new.keys()
    weights = max(float((old[k].double() - new[k].double()).abs().max()) for k in old if old[k].numel())
    a, b = pd.read_csv(saved_dir / f"{stem}.csv"), pd.read_csv(fresh_dir / f"{stem}.csv")
    assert (a[T.ID_COLUMNS].to_numpy() == b[T.ID_COLUMNS].to_numpy()).all()
    columns = [c for c in a.columns if c.startswith("p_")]
    return dict(fit=stem, weights_max_abs_diff=weights, weights_identical=int(weights == 0.0),
                predictions_max_abs_diff=float((a[columns] - b[columns]).abs().to_numpy().max()),
                prediction_files_identical=int((saved_dir / f"{stem}.csv").read_bytes() == (fresh_dir / f"{stem}.csv").read_bytes()))


def compare(runs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = T.load_config()
    fits, summary = [], []
    for run in cfg["runs"]:
        name = run["name"]
        if name not in runs or not (FRESH / name).exists():
            continue
        stems = sorted(f.stem for f in (FRESH / name).glob("seed*_fold*.pt"))
        rows = [dict(run=name, **compare_fit(T.ARTIFACTS / name, FRESH / name, stem)) for stem in stems]
        fits += rows
        label = run.get("label", T.MAIN_LABEL)
        old = T.collect_run(name, run["layer"], label=label).sort_values(A.ID).reset_index(drop=True)
        new = T.collect_run(name, run["layer"], out_dir=FRESH / name, label=label).sort_values(A.ID).reset_index(drop=True)
        y = old["y"].to_numpy()
        summary.append(dict(run=name, fits=len(rows), fits_with_identical_weights=sum(r["weights_identical"] for r in rows),
                            weights_max_abs_diff=max(r["weights_max_abs_diff"] for r in rows),
                            averaged_prediction_max_abs_diff=float((old["p"] - new["p"]).abs().max()),
                            auroc_saved=M.auroc(y, old["p"].to_numpy()), auroc_retrained=M.auroc(y, new["p"].to_numpy()),
                            auprc_saved=M.auprc(y, old["p"].to_numpy()), auprc_retrained=M.auprc(y, new["p"].to_numpy())))
    return pd.DataFrame(fits), pd.DataFrame(summary)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "compare", "all"])
    parser.add_argument("--runs", nargs="*")
    args = parser.parse_args()
    runs = args.runs or [r["name"] for r in T.load_config()["runs"]]
    if args.step in ("train", "all"):
        train(runs)
    if args.step in ("compare", "all"):
        fits, summary = compare(runs)
        fits.to_csv(RESULTS_DIR / "retrain_check_fits.csv", index=False)
        summary.to_csv(RESULTS_DIR / "retrain_check_runs.csv", index=False)
        pd.set_option("display.width", 220)
        log.info("\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
