"""A result that needs no exit-timing rule: predicting the student's real final outcome.

Why. The source data record each student's final status (dropout / graduate / still enrolled),
not the semester in which a dropout left. The project's main label places real-layer exits with
a rule on semester-2 activity (simulate_semi.py: exit after semester 1 = dropout with no
evaluations and no passes in semester 2). No semester-1 checkpoint sees semester-2 data, so that
label is not built from its own inputs, but it is still an inferred timing. This module adds the
label that involves no rule at all.

Label y_final_dropout = 1 for students whose final status is dropout, 0 for graduates; students
still enrolled at the end of the data (censored) are left out. It is used as a label only. Same
STRIDE settings, features, folds and seeds as the final model, and the same three comparison
models; real layer only, with and without the undated fee flags. Cross-validated only: the
holdout has been used and is not touched.

    python -m stride.models.final_outcome train | evaluate | all

Outputs
  results/final_outcome_cv_predictions.csv   out-of-fold probability of every model per checkpoint row
  results/final_outcome_accuracy.csv         metrics with 95% intervals: semester-1 checkpoints and all checkpoints
  results/final_outcome_differences.csv      STRIDE minus each comparison model
  results/final_outcome_rankers.csv          single visible features and the existing STRIDE scores as rankers,
                                             for the final outcome and for the timing label (semester-1 exam)
  results/final_outcome_gender.csv           gender audit at the semester-1 exam: ranking and missed dropouts
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR, ROOT
from stride.data.checkpoints import MAIN_CHECKPOINT
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.fairness import gender_gap as GG
from stride.fairness import groups as G
from stride.models import baselines as B
from stride.models import train as T

log = logging.getLogger(__name__)
MODELS = ROOT / "artifacts" / "final_outcome"
LABEL = "y_final_dropout"
T.SINGLE_CAUSES.setdefault(LABEL, "dropout_final")


def load_config(path=CONFIGS_DIR / "final_outcome.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def add_label(table: pd.DataFrame) -> pd.DataFrame:
    """y_final_dropout per row: 1 dropout, 0 graduated, missing for students still enrolled (censored)."""
    return table.assign(**{LABEL: table["status"].map({"dropout": 1.0, "graduated": 0.0})})


def outcome_run(base: dict) -> dict:
    return {**base, "name": f"{base['name']}__final", "label": LABEL}


def base_runs(cfg: dict) -> list[dict]:
    runs = {r["name"]: r for r in T.load_config()["runs"]}
    assert all(runs[name]["layer"] == "real" for name in cfg["runs"]), "the final outcome is a real-layer result"
    return [runs[name] for name in cfg["runs"]]


# ------------------------------------------------------------------------------- training
def train(cfg: dict) -> None:
    stride_cfg, base_cfg = T.load_config(), B.load_config()
    ws = T.Workspace(load_dataset())
    ws.table = add_label(ws.table)
    MODELS.mkdir(parents=True, exist_ok=True)
    for base in base_runs(cfg):
        run = outcome_run(base)
        path = MODELS / f"baselines_{run['name']}.csv"
        if not path.exists():
            rows = B.select_rows(ws.table, "real", LABEL)
            columns = B.select_columns(rows, base["fee_flags"])
            dev = (rows["fold"] != B.HOLDOUT_FOLD).to_numpy()
            out = rows.loc[dev, B.ID_COLUMNS + ["fold"]].copy()
            out["y"] = rows.loc[dev, LABEL].astype(int)
            for m in B.MODEL_NAMES:
                out[f"p_{m}"] = B.cross_validate(rows, columns, LABEL, m, base_cfg)[dev]
                log.info("%-22s %-9s %d features %d rows", run["name"], m, len(columns), int(dev.sum()))
            out.to_csv(path, index=False, float_format="%.6f")
        T.cross_validate(ws, run, stride_cfg, out_dir=MODELS / run["name"])


def collect(cfg: dict) -> pd.DataFrame:
    """One row per run and development row: y and p_<model> for the four models."""
    frames = []
    for base in base_runs(cfg):
        name = outcome_run(base)["name"]
        stride = T.collect_run(name, "real", out_dir=MODELS / name, label=LABEL)[A.ID + ["fold", "y", "p"]].rename(columns={"p": "p_stride"})
        others = pd.read_csv(MODELS / f"baselines_{name}.csv")
        one = stride.merge(others.rename(columns={"y": "y_other"}).drop(columns="fold"), on=A.ID, validate="one_to_one")
        assert len(one) == len(stride) == len(others) and (one["y"] == one["y_other"]).all()
        one.insert(0, "run", base["name"])
        one.insert(1, "fee_flags", int(base["fee_flags"]))
        frames.append(one.drop(columns="y_other"))
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------------------- evaluation
def scopes(g: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    sem, checkpoint = MAIN_CHECKPOINT
    first = g[g["sem_in_programme"] == sem]
    names = {"seq1": "semester 1, after Seq1", "seq2": "semester 1, after Seq2", "exam": "semester 1, after the exam"}
    order = [checkpoint] + [c for c in A.CHECKPOINTS if c != checkpoint]
    return [(names[c], first[first["checkpoint"] == c]) for c in order] + [("all checkpoints", g)]


def accuracy(pred: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    eval_cfg = A.load_config()
    tasks = [dict(fee_flags=flags, label=LABEL, scope=scope, frame=frame)
             for flags, g in pred.groupby("fee_flags", sort=False) for scope, frame in scopes(g)]
    seeds = np.random.SeedSequence(eval_cfg["bootstrap"]["seed"]).spawn(len(tasks))
    table, diffs = [], []
    for task, seed in zip(tasks, seeds):
        t, d = A.evaluate_scope(task, eval_cfg["models"], eval_cfg, seed)
        table, diffs = table + t, diffs + d
    return pd.DataFrame(table).round(5), pd.DataFrame(diffs).round(5)


def interval(y: np.ndarray, score: np.ndarray, n: int, seed: int) -> tuple[float, float, float]:
    """AUROC with a 95% interval; one row per student."""
    rng = np.random.default_rng(seed)
    draws = [M.auroc(y[i], score[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return (M.auroc(y, score), *np.nanpercentile(draws, [2.5, 97.5]))


def headline_frame(pred: pd.DataFrame, table: pd.DataFrame, fee_flags: int = 1) -> pd.DataFrame:
    """The headline checkpoint, every development student: both labels, features and the existing scores."""
    sem, checkpoint = MAIN_CHECKPOINT
    at = lambda t: t[(t["sem_in_programme"] == sem) & (t["checkpoint"] == checkpoint)]
    text = lambda t: t.assign(student_id=t["student_id"].astype(str))
    rows = at(text(table))
    rows = rows[rows["fold"] != B.HOLDOUT_FOLD][["student_id", "y_dropout", LABEL, "cur_not_passing_share", "cur_avg"]]
    old = at(text(A.default_predictions()))
    old = old[(old["layer"] == "real") & (old["fee_flags"] == fee_flags)]
    for label, column in ((A.MAIN_LABEL, "stride_this_semester"), (T.HORIZON_LABEL, "stride_two_semesters")):
        rows = rows.merge(old.loc[old["label"] == label, ["student_id", "p_stride"]].rename(columns={"p_stride": column}),
                          on="student_id", validate="one_to_one")
    new = at(text(pred[pred["fee_flags"] == fee_flags]))[["student_id", "p_stride"]].rename(columns={"p_stride": "stride_final_outcome"})
    return rows.merge(new, on="student_id", how="left", validate="one_to_one")


def rankers(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """How well single visible features and each STRIDE score rank each label at the headline checkpoint."""
    scores = {"share of units not passing (one feature)": frame["cur_not_passing_share"],
              "mean mark so far, reversed (one feature)": -frame["cur_avg"],
              "STRIDE trained on leaving this semester": frame["stride_this_semester"],
              "STRIDE trained on leaving within two semesters": frame["stride_two_semesters"],
              "STRIDE trained on the final outcome": frame["stride_final_outcome"]}
    targets = {"leaves after semester 1 (timing label)": frame["y_dropout"].astype(float), "final outcome: dropout against graduate": frame[LABEL]}
    rows = []
    for target, y in targets.items():
        for name, score in scores.items():
            keep = (y.notna() & score.notna()).to_numpy()
            value, lo, hi = interval(y.to_numpy()[keep].astype(int), score.to_numpy(dtype=float)[keep], cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
            rows.append(dict(target=target, score=name, students=int(keep.sum()), events=int(y.to_numpy()[keep].sum()),
                             auroc=value, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def gender_measures(frame: pd.DataFrame, model: str, cfg: dict) -> dict[str, tuple[float, float]]:
    """{measure: (female, male)}. Flags are set over all evaluated students, then read per gender."""
    y, p, male = frame["y"].to_numpy(), frame[model].to_numpy(), (frame["gender"] == "male").to_numpy()
    flags = {f"p >= {cfg['threshold']}": p >= cfg["threshold"],
             f"top {cfg['capacity']:.0%}": M.flag_top(p, np.zeros(len(p), dtype=int), cfg["capacity"])}
    out = {"dropout_rate": (y[~male].mean(), y[male].mean()),
           "auroc": (GG.auc(y[~male], p[~male]), GG.auc(y[male], p[male])),
           "auroc_adjusted": (GG.auc(y[~male], p[~male]), GG.auc(y[male], p[male], GG.mix_weights(frame)[male]))}
    for name, flag in flags.items():
        out[f"fnr, {name}"] = tuple(1 - flag[side & (y == 1)].mean() for side in (~male, male))
        out[f"fpr, {name}"] = tuple(flag[side & (y == 0)].mean() for side in (~male, male))
        out[f"flag_rate, {name}"] = tuple(flag[side].mean() for side in (~male, male))
    return out


def gender(pred: pd.DataFrame, table: pd.DataFrame, groups: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    sem, checkpoint = MAIN_CHECKPOINT
    text = lambda t: t.assign(student_id=t["student_id"].astype(str))
    rows = []
    for flags, g in text(pred).groupby("fee_flags", sort=False):
        frame = g[(g["sem_in_programme"] == sem) & (g["checkpoint"] == checkpoint)]
        frame = frame.merge(text(table)[A.ID + ["cur_avg"]], on=A.ID, validate="one_to_one").merge(groups[["student_id", "gender"]], on="student_id", validate="one_to_one")
        frame = frame.assign(band=GG.band(frame["cur_avg"])).reset_index(drop=True)
        rng = np.random.default_rng(cfg["bootstrap"]["seed"])
        draws = [frame.iloc[rng.integers(0, len(frame), len(frame))].reset_index(drop=True) for _ in range(cfg["bootstrap"]["n"])]
        for model in A.load_config()["models"]:
            point, boot = gender_measures(frame, f"p_{model}", cfg), [gender_measures(d, f"p_{model}", cfg) for d in draws]
            for name, (female, male) in point.items():
                lo, hi = np.nanpercentile([b[name][1] - b[name][0] for b in boot], [2.5, 97.5])
                rows.append(dict(fee_flags=flags, model=model, measure=name, female=female, male=male, gap=male - female, ci_lo=lo, ci_hi=hi,
                                 female_students=int((frame["gender"] == "female").sum()), male_students=int((frame["gender"] == "male").sum())))
    return pd.DataFrame(rows)


def evaluate(cfg: dict) -> None:
    pred = collect(cfg)
    pred.to_csv(RESULTS_DIR / "final_outcome_cv_predictions.csv", index=False, float_format="%.6f")
    table, diffs = accuracy(pred, cfg)
    table.to_csv(RESULTS_DIR / "final_outcome_accuracy.csv", index=False)
    diffs.to_csv(RESULTS_DIR / "final_outcome_differences.csv", index=False)
    ds = load_dataset()
    features = add_label(B.modelling_table(ds))
    rank = rankers(headline_frame(pred, features), cfg).round(4)
    rank.to_csv(RESULTS_DIR / "final_outcome_rankers.csv", index=False)
    by_gender = gender(pred, features, G.student_groups(ds, G.load_config()), cfg).round(4)
    by_gender.to_csv(RESULTS_DIR / "final_outcome_gender.csv", index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    wide = table[table["metric"].isin(["auroc", "auprc"])]
    log.info("\n%s\n%s\n%s", wide.to_string(index=False), rank.to_string(index=False),
             by_gender[(by_gender["model"] == "stride") & (by_gender["fee_flags"] == 1)].to_string(index=False))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["train", "evaluate", "all"])
    step = parser.parse_args().step
    cfg = load_config()
    if step in ("train", "all"):
        train(cfg)
    if step in ("evaluate", "all"):
        evaluate(cfg)


if __name__ == "__main__":
    main()
