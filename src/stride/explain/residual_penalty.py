"""T18 follow-up: the residual penalty against explanation completeness.

T18 found that in the real layer almost half of the flagged predictions are "explanation
incomplete" (the residual is more than a quarter of the contribution). The residual is
penalised in training by `residual_l2 * mean(residual^2)`; the tuned weight was chosen for
likelihood only. Here the real-layer models are retrained with stronger penalties, everything
else unchanged (same folds, seeds and other settings), and compared with:
  tuned         the T10 model
  no_residual   the T11 ablation without a residual (the limit of an infinite penalty)

Per variant: accuracy (AUROC pooled and at the semester-1 exam, with the paired difference to
the tuned model and its 95% bootstrap interval over students) and explanation completeness
(mean residual share; share of incomplete explanations overall, in semester 1, among flagged
predictions).

    python -m stride.explain.residual_penalty train | evaluate | all

Output: results/residual_penalty.csv

This experiment led to residual_l2 = 0.25 being adopted (configs/stride.yaml: train.overrides).
Its models, including the searched-setting baseline, live in artifacts/stride_l2_tuned/ so that
they are not confused with the adopted models in artifacts/stride/.
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from stride import RESULTS_DIR, ROOT
from stride.data.checkpoints import MAIN_CHECKPOINT
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.explain import breakdown as X
from stride.models import train as T
from stride.models.ablations import bootstrap_delta_auroc

log = logging.getLogger(__name__)
MODELS = ROOT / "artifacts" / "stride_l2_tuned"                    # models of this experiment
EXPLAINED = ROOT / "artifacts" / "explain_l2_tuned"                # their breakdowns


def variants(base: str, cfg: dict) -> list[tuple[str, str, float]]:
    """(variant label, run name, residual_l2) from the weakest to the strongest penalty."""
    tuned = T.searched("real", T.load_config())["residual_l2"]         # the value the search chose
    out = [("tuned", base, tuned)]
    out += [(f"l2_{v}", f"{base}__l2_{v}", v) for v in cfg["residual_penalty"]["values"]]
    return out + [("no_residual", f"{base}__no_residual", np.inf)]


def train(cfg: dict) -> None:
    stride_cfg = T.load_config()
    ws = T.Workspace()
    for base in cfg["residual_penalty"]["bases"]:
        run = next(r for r in stride_cfg["runs"] if r["name"] == base)
        for label, name, value in variants(base, cfg):
            hp = {**T.searched(run["layer"], stride_cfg), "residual_l2": 0.0 if label == "no_residual" else value}
            overrides = {"use_residual": False} if label == "no_residual" else None
            # the experiment predates the current-term features in the head, so they stay off here
            T.cross_validate(ws, {**run, "name": name, "current_features": False}, stride_cfg, hp=hp, overrides=overrides,
                             out_dir=MODELS / name)
            if not (EXPLAINED / f"{name}.npz").exists():
                X.compute(ws, name, base=base, artifacts=MODELS / name, out_dir=EXPLAINED)


def evaluate(cfg: dict) -> pd.DataFrame:
    stride_cfg, boot = T.load_config(), cfg["residual_penalty"]["bootstrap"]
    sem, ck = MAIN_CHECKPOINT
    rows = []
    for base in cfg["residual_penalty"]["bases"]:
        run = next(r for r in stride_cfg["runs"] if r["name"] == base)
        label = run.get("label", T.MAIN_LABEL)
        reference = None
        for variant, name, value in variants(base, cfg):
            pred = T.collect_run(name, run["layer"], out_dir=MODELS / name, label=label).sort_values(A.ID).reset_index(drop=True)
            parts = X.add_flags(X.parts_table(name, X.load(name, EXPLAINED), cfg["incomplete_threshold"]), cfg["capacity"])
            reference = pred if reference is None else reference
            assert (pred[A.ID].to_numpy() == reference[A.ID].to_numpy()).all()
            headline = ((pred["sem_in_programme"] == sem) & (pred["checkpoint"] == ck)).to_numpy()
            y, p, p_ref, students = pred["y"].to_numpy(), pred["p"].to_numpy(), reference["p"].to_numpy(), pred["student_id"].to_numpy()
            row = dict(base=base, label=A.MAIN_LABEL if label == T.MAIN_LABEL else label, variant=variant, residual_l2=value,
                       auroc=M.auroc(y, p), auprc=M.auprc(y, p), auroc_sem1_exam=M.auroc(y[headline], p[headline]))
            for scope, keep in (("", np.ones(len(y), dtype=bool)), ("_sem1_exam", headline)):
                row[f"d_auroc{scope}"] = M.auroc(y[keep], p[keep]) - M.auroc(y[keep], p_ref[keep])
                row[f"d_auroc{scope}_lo"], row[f"d_auroc{scope}_hi"] = (0.0, 0.0) if variant == "tuned" else bootstrap_delta_auroc(
                    students[keep], y[keep], p_ref[keep], p[keep], boot["n"], boot["seed"])
            first, flagged = parts["sem_in_programme"] == 1, parts["flagged"] == 1
            row.update(residual_share_mean=parts["residual_share"].mean(),
                       incomplete=parts["explanation_incomplete"].mean(),
                       incomplete_sem1=parts.loc[first, "explanation_incomplete"].mean(),
                       incomplete_flagged=parts.loc[flagged, "explanation_incomplete"].mean(),
                       incomplete_flagged_sem1=parts.loc[flagged & first, "explanation_incomplete"].mean(),
                       mean_abs_residual=parts["residual"].abs().mean())
            rows.append(row)
    return pd.DataFrame(rows).round(4)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "evaluate", "all"])
    step = parser.parse_args().step
    cfg = X.load_config()
    if step in ("train", "all"):
        train(cfg)
    if step in ("evaluate", "all"):
        table = evaluate(cfg)
        table.to_csv(RESULTS_DIR / "residual_penalty.csv", index=False)
        pd.set_option("display.width", 250)
        log.info("\n%s", table.to_string(index=False))


if __name__ == "__main__":
    main()
