"""T12 accuracy evaluation at every checkpoint.

Input: the out-of-fold (cross-validated) predictions of STRIDE and the comparison models.
Holdout students are not used here.

Scopes, per run (layer, fee flags, label, variant)
  pooled           all checkpoints together
  checkpoint       one (semester, checkpoint)
  checkpoint_type  one checkpoint type (seq1 / seq2 / exam) over the layer's semesters, as a
                   survival problem; main label only (see stride.eval.metrics.survival_arrays)

Intervals: 95% percentile bootstrap, resampling students. Every model is scored on the same
resamples, so the differences (reference model minus each other model) have intervals too.

Variants
  default                 all development students
  no_forced               retrained and evaluated without forced = 1 students (hard rule 5)
  no_curricular_missing   retrained and evaluated without students with no curricular record
The fee-flag sensitivity is the pair of real-layer runs with fee_flags 1 and 0 (hard rule 4).

    python -m stride.eval.accuracy sensitivity   trains the sensitivity runs (resumable)
    python -m stride.eval.accuracy evaluate      writes the tables and figures

Outputs (hard rule 3: one file per layer; the semi layer is a method demonstration)
  results/sensitivity_cv_predictions.csv
  results/accuracy_{real,semi}.csv               one row per run, scope, model and metric
  results/accuracy_differences_{real,semi}.csv   reference model minus each other model
  results/calibration_bins.csv, results/figures/reliability_{real,semi}.png
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from stride import CONFIGS_DIR, RESULTS_DIR, ROOT
from stride.data.checkpoints import HOLDOUT_FOLD, MAIN_CHECKPOINT
from stride.eval import metrics as M
from stride.models import baselines as B

log = logging.getLogger(__name__)
ID = B.ID_COLUMNS
KEYS = ["variant", "layer", "fee_flags", "label"]
CHECKPOINTS = ["seq1", "seq2", "exam"]
MAIN_LABEL = "y_dropout"
SENSITIVITY_DIR = ROOT / "artifacts" / "sensitivity"
FIGURES = RESULTS_DIR / "figures"
SURVIVAL_METRICS = ["td_c_index", "integrated_brier"]


def load_config(path=CONFIGS_DIR / "evaluation.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ------------------------------------------------------------------------------- predictions
def default_predictions() -> pd.DataFrame:
    """One row per run and risk-set row, with a column p_<model> for every model."""
    from stride.models import train as T
    base = pd.read_csv(RESULTS_DIR / "baseline_cv_predictions.csv")
    stride = pd.read_csv(RESULTS_DIR / "stride_cv_predictions.csv")
    names = {r["name"]: B.run_name(r["layer"], r["fee_flags"], MAIN_LABEL if r.get("label", "event") == "event" else r["label"])
             for r in T.load_config()["runs"]}
    stride["run"] = stride["run"].map(names)
    out = base.merge(stride[["run"] + ID + ["y", "p"]].rename(columns={"p": "p_stride", "y": "y_stride"}),
                     on=["run"] + ID, validate="one_to_one")
    assert len(out) == len(base) == len(stride) and (out["y"] == out["y_stride"]).all()
    out.insert(0, "variant", "default")
    return out.drop(columns=["run", "y_stride"])


def sensitivity_name(run: dict, variant: dict) -> str:
    return f"{run['layer']}_{'flags' if run['fee_flags'] else 'noflags'}__{variant['name']}"


def train_sensitivity(cfg: dict) -> pd.DataFrame:
    """Retrain every model without the excluded students; one file per run, skipped if present."""
    from stride.models import train as T
    stride_cfg, baseline_cfg, s = T.load_config(), B.load_config(), cfg["sensitivity"]
    SENSITIVITY_DIR.mkdir(parents=True, exist_ok=True)
    ws = None
    for variant in s["variants"]:
        for run in s["runs"]:
            name = sensitivity_name(run, variant)
            path = SENSITIVITY_DIR / f"{name}.csv"
            if path.exists():
                continue
            ws = ws or T.Workspace()
            T.cross_validate(ws, {"name": name, **run, "exclude_students": variant["exclude_students"]}, stride_cfg)
            stride = T.collect_run(name, run["layer"])
            rows = B.select_rows(ws.table, run["layer"], s["label"])
            rows = rows[rows[variant["exclude_students"]] == 0].reset_index(drop=True)
            columns = B.select_columns(rows, run["fee_flags"])
            dev = (rows["fold"] != HOLDOUT_FOLD).to_numpy()
            out = rows.loc[dev, ID + ["fold"]].copy()
            out["y"] = rows.loc[dev, s["label"]].astype(int)
            for m in B.MODEL_NAMES:
                out[f"p_{m}"] = B.cross_validate(rows, columns, s["label"], m, baseline_cfg)[dev]
                log.info("%-36s %s done", name, m)
            out = out.merge(stride[ID + ["y", "p"]].rename(columns={"p": "p_stride", "y": "y_stride"}),
                            on=ID, validate="one_to_one")
            assert len(out) == dev.sum() == len(stride) and (out["y"] == out["y_stride"]).all()
            out = out.drop(columns="y_stride")
            for i, (key, value) in enumerate(zip(KEYS, [variant["name"], run["layer"], int(run["fee_flags"]), s["label"]])):
                out.insert(i, key, value)
            out.to_csv(path, index=False, float_format="%.6f")
    names = [sensitivity_name(r, v) for v in s["variants"] for r in s["runs"]]
    pred = pd.concat([pd.read_csv(SENSITIVITY_DIR / f"{n}.csv") for n in names], ignore_index=True)
    pred.to_csv(RESULTS_DIR / "sensitivity_cv_predictions.csv", index=False, float_format="%.6f")
    return pred


def load_predictions() -> pd.DataFrame:
    parts = [default_predictions()]
    path = RESULTS_DIR / "sensitivity_cv_predictions.csv"
    if path.exists():
        parts.append(pd.read_csv(path))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------- evaluation
def bootstrap(stat, n_students: int, rows_of_student, n: int, seed) -> np.ndarray:
    """stat(rows) -> [models, metrics]. Returns the draws [n, models, metrics] over resampled students."""
    rng = np.random.default_rng(seed)
    return np.array([stat(rows_of_student(rng.integers(0, n_students, n_students))) for _ in range(n)])


def binary_scope(frame: pd.DataFrame, models: list[str], cfg: dict, seed) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Point values [models, metrics] and bootstrap draws for the row-level metrics."""
    y = frame["y"].to_numpy()
    p = [frame[f"p_{m}"].to_numpy() for m in models]
    group = frame["sem_in_programme"].to_numpy() * 10 + frame["checkpoint"].map(CHECKPOINTS.index).to_numpy()
    codes, students = pd.factorize(frame["student_id"])
    order = np.argsort(codes, kind="stable")
    start = np.searchsorted(codes[order], np.arange(len(students) + 1))
    rows_of = lambda sample: np.concatenate([order[start[s]:start[s + 1]] for s in sample])
    names = list(M.binary_metrics(y, p[0], group, cfg["capacity"], cfg["ece_bins"]))
    stat = lambda rows: [list(M.binary_metrics(y[rows], q[rows], group[rows], cfg["capacity"], cfg["ece_bins"]).values())
                         for q in p]
    return names, np.array(stat(np.arange(len(y)))), bootstrap(stat, len(students), rows_of, cfg["bootstrap"]["n"], seed)


def survival_scope(frame: pd.DataFrame, models: list[str], cfg: dict, seed) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The same for the survival metrics of one checkpoint type (rows: one per student and semester)."""
    wide = lambda column: frame.pivot(index="student_id", columns="sem_in_programme", values=column)
    y = wide("y")
    semesters = y.columns.to_numpy()
    views = [M.survival_arrays(y.to_numpy(dtype=float), wide(f"p_{m}").to_numpy(dtype=float), semesters) for m in models]
    stat = lambda rows: [[M.td_c_index(v, rows), M.integrated_brier(v, rows)] for v in views]
    return SURVIVAL_METRICS, np.array(stat(np.arange(len(y)))), bootstrap(stat, len(y), lambda s: s, cfg["bootstrap"]["n"], seed)


def evaluate_scope(task: dict, models: list[str], cfg: dict, seed) -> tuple[list[dict], list[dict]]:
    """Rows for the accuracy table and for the differences table of one scope."""
    frame = task.pop("frame")
    scope_fn = survival_scope if task["scope"] == "checkpoint_type" else binary_scope
    names, point, draws = scope_fn(frame, models, cfg, seed)
    head = {**task, "n": len(frame), "events": int(frame["y"].sum())}
    interval = lambda d: np.nanpercentile(d, [2.5, 97.5]) if np.isfinite(d).any() else (np.nan, np.nan)
    ref = models.index(cfg["reference_model"])
    table, diffs = [], []
    for i, model in enumerate(models):
        for j, metric in enumerate(names):
            lo, hi = interval(draws[:, i, j])
            table.append({**head, "model": model, "metric": metric, "value": point[i, j], "ci_lo": lo, "ci_hi": hi})
            if i != ref:
                lo, hi = interval(draws[:, ref, j] - draws[:, i, j])
                diffs.append({**head, "comparison": f"{models[ref]}_minus_{model}", "metric": metric,
                              "value": point[ref, j] - point[i, j], "ci_lo": lo, "ci_hi": hi})
    return table, diffs


def scope_tasks(pred: pd.DataFrame) -> list[dict]:
    tasks = []
    for key, g in pred.groupby(KEYS, sort=False):
        head = dict(zip(KEYS, key))
        tasks.append({**head, "scope": "pooled", "sem_in_programme": 0, "checkpoint": "all", "frame": g})
        for sem in sorted(g["sem_in_programme"].unique()):
            for ck in CHECKPOINTS:
                rows = g[(g["sem_in_programme"] == sem) & (g["checkpoint"] == ck)]
                tasks.append({**head, "scope": "checkpoint", "sem_in_programme": sem, "checkpoint": ck, "frame": rows})
        if head["label"] == MAIN_LABEL:
            for ck in CHECKPOINTS:
                tasks.append({**head, "scope": "checkpoint_type", "sem_in_programme": 0, "checkpoint": ck,
                              "frame": g[g["checkpoint"] == ck]})
    return tasks


def evaluate(pred: pd.DataFrame, cfg: dict, n_jobs: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    tasks = scope_tasks(pred)
    seeds = np.random.SeedSequence(cfg["bootstrap"]["seed"]).spawn(len(tasks))
    results = Parallel(n_jobs=n_jobs)(delayed(evaluate_scope)(t, cfg["models"], cfg, s) for t, s in zip(tasks, seeds))
    table = pd.DataFrame([row for t, _ in results for row in t])
    diffs = pd.DataFrame([row for _, d in results for row in d])
    return table.round(5), diffs.round(5)


def calibration_bins(pred: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Reliability tables of the default runs: pooled, and the headline checkpoint of the real layer."""
    out = []
    sem, ck = MAIN_CHECKPOINT
    for key, g in pred[pred["variant"] == "default"].groupby(KEYS, sort=False):
        head = dict(zip(KEYS, key))
        frames = {"pooled": g}
        if head["layer"] == "real":
            frames[f"sem{sem}_{ck}"] = g[(g["sem_in_programme"] == sem) & (g["checkpoint"] == ck)]
        for scope, frame in frames.items():
            for m in cfg["models"]:
                t = M.reliability_table(frame["y"].to_numpy(), frame[f"p_{m}"].to_numpy(), cfg["ece_bins"])
                out.append(t.assign(**head, scope=scope, model=m))
    return pd.concat(out, ignore_index=True)[KEYS + ["scope", "model", "bin", "n", "mean_predicted", "observed"]].round(5)


# ------------------------------------------------------------------------------- figures
SERIES = {"stride": ("#2a78d6", "o", "STRIDE"), "logreg": ("#eb6834", "s", "Logistic regression"),
          "ebm": ("#1baf7a", "^", "EBM"), "catboost": ("#eda100", "D", "CatBoost")}   # validated with the dataviz skill
INK, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def reliability_figure(bins: pd.DataFrame, table: pd.DataFrame, layer: str, path) -> None:
    """Predicted against observed dropout rate per risk bin; main label, with fee flags."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = lambda d: d[(d["variant"] == "default") & (d["layer"] == layer) & (d["fee_flags"] == 1) & (d["label"] == MAIN_LABEL)]
    bins, table = pick(bins), pick(table)
    scopes = list(bins["scope"].unique())
    titles = {"pooled": "All checkpoints", "sem1_exam": "Semester 1, after the exam"}
    floor = 5e-4                                                    # log axes: smaller rates are drawn at the floor
    fig, axes = plt.subplots(1, len(scopes), figsize=(5.6 * len(scopes), 5.4), facecolor=SURFACE, squeeze=False)
    for ax, scope in zip(axes[0], scopes):
        ax.set_facecolor(SURFACE)
        ax.plot([floor, 1], [floor, 1], color=AXIS, lw=1.5, zorder=1, label="Perfect calibration")
        for m, (color, marker, name) in SERIES.items():
            b = bins[(bins["scope"] == scope) & (bins["model"] == m)]
            sem, ck = (0, "all") if scope == "pooled" else MAIN_CHECKPOINT
            e = table[(table["scope"] == ("pooled" if scope == "pooled" else "checkpoint")) & (table["model"] == m) &
                      (table["sem_in_programme"] == sem) & (table["checkpoint"] == ck) & (table["metric"] == "ece")]
            ax.plot(b["mean_predicted"].clip(lower=floor), b["observed"].clip(lower=floor), color=color, marker=marker,
                    lw=2, ms=7, mec=SURFACE, mew=1, zorder=3, label=f"{name} (ECE {e['value'].iloc[0]:.3f})")
        ax.set(xscale="log", yscale="log", xlim=(floor * 0.8, 1.2), ylim=(floor * 0.8, 1.2))
        ax.set_title(titles.get(scope, scope), color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Mean predicted dropout risk in the bin (log scale)", color=MUTED, fontsize=9)
        ax.set_ylabel("Observed dropout rate in the bin (log scale)", color=MUTED, fontsize=9)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.tick_params(which="both", colors=MUTED, labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK)
    kind = "real layer (semesters 1-2)" if layer == "real" else "semi-synthetic layer (semesters 3-6): method demonstration"
    fig.suptitle("Reliability of the predicted dropout risk", color=INK, fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.925, kind[0].upper() + kind[1:], color=MUTED, fontsize=9.5)
    fig.text(0.02, 0.005, f"Cross-validated predictions, 10 equal-size risk bins; rates below {floor:g} are drawn at {floor:g}.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    fig.savefig(path.with_suffix(".pdf"), facecolor=SURFACE)            # vector copy for the thesis
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["sensitivity", "evaluate"])
    args = parser.parse_args()
    cfg = load_config()
    if args.step == "sensitivity":
        train_sensitivity(cfg)
        return
    pred = load_predictions()
    table, diffs = evaluate(pred, cfg)
    bins = calibration_bins(pred, cfg)
    bins.to_csv(RESULTS_DIR / "calibration_bins.csv", index=False)
    for layer in ["real", "semi"]:
        table[table["layer"] == layer].to_csv(RESULTS_DIR / f"accuracy_{layer}.csv", index=False)
        diffs[diffs["layer"] == layer].to_csv(RESULTS_DIR / f"accuracy_differences_{layer}.csv", index=False)
        reliability_figure(bins, table, layer, FIGURES / f"reliability_{layer}.png")
    log.info("wrote %d accuracy rows and %d difference rows", len(table), len(diffs))


if __name__ == "__main__":
    main()
