"""Experiment: does the sequence encoder add anything when it is allowed to?

In the final STRIDE the causal transformer reaches the prediction only through the residual,
and the residual is penalised to near zero (residual_l2 = 0.25), so "the encoder contributes
nothing" (T11) could mean "it has nothing to add" or "it was not allowed to". Here the final
model is retrained with everything unchanged (same folds, seeds, features, current-term
features in the head) except the residual penalty, which is set back to the weak value the
hyperparameter search chose. That is the "free encoder" variant.

Compared, per run:
  final         the adopted model (artifacts/stride/<run>)
  free encoder  this experiment (artifacts/stride_encoder_value/<run>)
  no residual   the T11 ablation without any residual (results/ablation_predictions.csv), where run
Reported: AUROC and AUPRC of each, the paired difference free encoder minus final with a 95%
bootstrap interval over students, overall, at the semester-1 exam and for each semester (a
sequence model should matter more the more terms there are), and what the free encoder costs
in explanation completeness (T18's residual share and "explanation incomplete" mark).

This is an experiment only. The final model is not changed: the holdout has been used.

    python -m stride.models.encoder_value train | evaluate | all

Output: results/encoder_value.csv
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR, ROOT
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.explain import breakdown as X
from stride.models import train as T

log = logging.getLogger(__name__)
MODELS = ROOT / "artifacts" / "stride_encoder_value"
EXPLAINED = ROOT / "artifacts" / "explain_encoder_value"


def load_config(path=CONFIGS_DIR / "encoder_value.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def free_settings(layer: str, stride_cfg: dict) -> dict:
    """The final settings with the residual penalty of the search instead of the adopted one."""
    return {**T.tuned(layer, stride_cfg), "residual_l2": T.searched(layer, stride_cfg)["residual_l2"]}


def train(cfg: dict) -> None:
    stride_cfg = T.load_config()
    ws = T.Workspace()
    for name in cfg["runs"]:
        run = next(r for r in stride_cfg["runs"] if r["name"] == name)
        T.cross_validate(ws, run, stride_cfg, hp=free_settings(run["layer"], stride_cfg), out_dir=MODELS / name)
        if not (EXPLAINED / f"{name}.npz").exists():
            X.compute(ws, name, artifacts=MODELS / name, out_dir=EXPLAINED)


def paired_difference(students, y, p_reference, p, n: int, seed: int) -> dict:
    """AUROC and AUPRC of p minus those of p_reference, with 95% intervals resampling students."""
    rng = np.random.default_rng(seed)
    groups = list(pd.Series(np.arange(len(students))).groupby(students).indices.values())
    draws = []
    for _ in range(n):
        rows = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        if len(set(y[rows])) == 2:
            draws.append([M.auroc(y[rows], p[rows]) - M.auroc(y[rows], p_reference[rows]),
                          M.auprc(y[rows], p[rows]) - M.auprc(y[rows], p_reference[rows])])
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    return dict(d_auroc=M.auroc(y, p) - M.auroc(y, p_reference), d_auroc_lo=lo[0], d_auroc_hi=hi[0],
                d_auprc=M.auprc(y, p) - M.auprc(y, p_reference), d_auprc_lo=lo[1], d_auprc_hi=hi[1])


def scopes(frame: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    out = [("all checkpoints", np.ones(len(frame), dtype=bool))]
    if (frame["sem_in_programme"] == 1).any():
        out.append(("semester 1, after the exam", ((frame["sem_in_programme"] == 1) & (frame["checkpoint"] == "exam")).to_numpy()))
    return out + [(f"semester {s}", (frame["sem_in_programme"] == s).to_numpy()) for s in sorted(frame["sem_in_programme"].unique())]


def completeness(name: str, directory, threshold: float, capacity: float) -> dict:
    parts = X.add_flags(X.parts_table(name, X.load(name, directory), threshold), capacity)
    flagged = parts["flagged"] == 1
    return dict(residual_share=parts["residual_share"].mean(), incomplete=parts["explanation_incomplete"].mean(),
                incomplete_flagged=parts.loc[flagged, "explanation_incomplete"].mean())


def evaluate(cfg: dict) -> pd.DataFrame:
    stride_cfg, explain = T.load_config(), X.load_config()
    ablated = pd.read_csv(RESULTS_DIR / "ablation_predictions.csv")
    ablated = ablated[ablated["ablation"] == "no_residual"]
    rows = []
    for name in cfg["runs"]:
        run = next(r for r in stride_cfg["runs"] if r["name"] == name)
        label = run.get("label", T.MAIN_LABEL)
        order = lambda t: t.sort_values(A.ID).reset_index(drop=True)
        final = order(T.collect_run(name, run["layer"], label=label))
        free = order(T.collect_run(name, run["layer"], out_dir=MODELS / name, label=label))
        assert (final[A.ID].to_numpy() == free[A.ID].to_numpy()).all() and (final["y"] == free["y"]).all()
        none = ablated[ablated["base"] == name]
        none = order(none) if len(none) == len(final) else None
        shares = {"final": completeness(name, None, explain["incomplete_threshold"], explain["capacity"]),
                  "free": completeness(name, EXPLAINED, explain["incomplete_threshold"], explain["capacity"])}
        y, students = final["y"].to_numpy(), final["student_id"].to_numpy()
        for scope, keep in scopes(final):
            if len(set(y[keep])) < 2:
                continue
            row = dict(run=name, layer=run["layer"], label=A.MAIN_LABEL if label == T.MAIN_LABEL else label, scope=scope,
                       n=int(keep.sum()), events=int(y[keep].sum()),
                       residual_l2_final=T.tuned(run["layer"], stride_cfg)["residual_l2"],
                       residual_l2_free=free_settings(run["layer"], stride_cfg)["residual_l2"])
            for variant, frame in (("final", final), ("free", free), ("no_residual", none)):
                if frame is not None:
                    row[f"auroc_{variant}"] = M.auroc(y[keep], frame["p"].to_numpy()[keep])
                    row[f"auprc_{variant}"] = M.auprc(y[keep], frame["p"].to_numpy()[keep])
            row.update(paired_difference(students[keep], y[keep], final["p"].to_numpy()[keep], free["p"].to_numpy()[keep],
                                         cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"]))
            if scope == "all checkpoints":
                row.update({f"{k}_{v}": value for v, share in shares.items() for k, value in share.items()})
            rows.append(row)
        log.info("%s evaluated", name)
    return pd.DataFrame(rows).round(4)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "evaluate", "all"])
    step = parser.parse_args().step
    cfg = load_config()
    if step in ("train", "all"):
        train(cfg)
    if step in ("evaluate", "all"):
        table = evaluate(cfg)
        table.to_csv(RESULTS_DIR / "encoder_value.csv", index=False)
        pd.set_option("display.width", 250)
        log.info("\n%s", table[["run", "scope", "events", "auroc_final", "auroc_free", "d_auroc", "d_auroc_lo", "d_auroc_hi",
                                "d_auprc", "d_auprc_lo", "d_auprc_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
