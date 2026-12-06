"""T17 discipline bias test (semi layer only: method demonstration).

The semi layer is regenerated with `simulate_semi.py --discipline-bias-male 1.5`: a male
student's incident is then 1.5 times as likely to be recorded as a sanction, at the same true
conduct. Only discipline.csv and true_conduct.csv change; outcomes, marks, fees and the risk
sets are identical, so every difference between the two variants comes from the sanctions.
The control (1.0) is regenerated as well and must equal the project's semi layer file for file,
so the project's existing predictions serve as the control.

Does the audit detect it?
  1. Sanctions.  Recorded sanctions per true incident, by gender, and the male / female ratio.
     True conduct is known only because the data is simulated; the ratio an institution could
     compute itself (sanctions per student-semester) is given as well.
  2. Risk.  All models are retrained on the biased layer. Gender gaps (male minus female) in the
     semi layer, for control and bias, and their change:
       mean_risk            mean predicted dropout risk
       risk_at_equal_marks  the same within bands of the current-term mark (T15 method)
       flag_rate            share flagged at 10% capacity
       false_alarm_rate     share flagged among students who never drop out
       auroc                ranking quality
     95% bootstrap over students, the same resamples for both variants (paired change).

    python -m stride.fairness.discipline_bias generate | train | evaluate | all

Outputs
  results/discipline_bias_sanctions.csv, results/discipline_bias_risk.csv,
  results/discipline_bias_affected_rows.csv (risk change where the sanction record differs),
  results/discipline_bias_predictions.csv (out-of-fold predictions on the biased layer)
"""
from __future__ import annotations

import argparse
import filecmp
import json
import logging
import subprocess
import sys

import numpy as np
import pandas as pd

from stride import DATA_DIR, REAL_LAYER_DIR, RESULTS_DIR, ROOT, SEMI_LAYER_DIR
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.fairness.disadvantage import bands, stratified_gap
from stride.fairness.groups import load_config
from stride.models import baselines as B

log = logging.getLogger(__name__)
WORK_DIR = ROOT / "artifacts" / "discipline_bias"
MODELS = ["stride", *B.MODEL_NAMES]
LABEL = A.MAIN_LABEL
GAPS = ["mean_risk", "risk_at_equal_marks", "flag_rate", "false_alarm_rate", "auroc"]


def variant_dir(bias: float):
    return WORK_DIR / f"semi_layer_bias_{bias}"


def generate(cfg: dict) -> None:
    """Run the simulator for the control and the biased variant; check the control is the project data."""
    d = cfg["discipline_bias"]
    script = SEMI_LAYER_DIR.parent / "simulate_semi.py"
    for bias in (d["control"], d["bias"]):
        out = variant_dir(bias)
        report = out / "simulation_report.json"
        if not report.exists():
            subprocess.run([sys.executable, str(script), "--real", str(REAL_LAYER_DIR), "--out", str(out), "--seed", str(d["seed"]),
                            "--discipline-bias-male", str(bias)], check=True, cwd=script.parent)
        assert json.loads(report.read_text())["discipline_bias_male"] == bias
    control, biased = variant_dir(d["control"]), variant_dir(d["bias"])
    names = sorted(p.name for p in SEMI_LAYER_DIR.glob("*.csv"))
    differs = [n for n in names if not filecmp.cmp(control / n, SEMI_LAYER_DIR / n, shallow=False)]
    if differs:
        raise ValueError(f"the regenerated control differs from the project's semi layer: {differs}")
    changed = [n for n in names if not filecmp.cmp(control / n, biased / n, shallow=False)]
    if changed != ["discipline.csv", "true_conduct.csv"]:
        raise ValueError(f"the bias option changed unexpected files: {changed}")
    log.info("control reproduces the project's semi layer; the bias changes only %s", changed)


def biased_dataset(cfg: dict):
    return load_dataset(semi_layer_dir=variant_dir(cfg["discipline_bias"]["bias"]))


# ------------------------------------------------------------------------------- 1. sanctions
def sanction_audit(ds, variant: str, n_boot: int, seed: int) -> list[dict]:
    """Recording rate per true incident and sanctions per student-semester, by gender, with the ratio."""
    c = ds.true_conduct.merge(ds.audit[["student_id", "gender_male"]], on="student_id")
    c = c[c["semesters_in_semi_layer"] > 0].reset_index(drop=True)
    male = c["gender_male"].to_numpy() == 1
    measures = {"sanctions_per_true_incident": ("sanctions_recorded", "incidents_true"),
                "sanctions_per_student_semester": ("sanctions_recorded", "semesters_in_semi_layer"),
                "true_incidents_per_student_semester": ("incidents_true", "semesters_in_semi_layer")}

    def stat(rows):
        out = []
        for top, bottom in measures.values():
            t, b, m = c[top].to_numpy()[rows], c[bottom].to_numpy()[rows], male[rows]
            rate_m, rate_f = t[m].sum() / b[m].sum(), t[~m].sum() / b[~m].sum()
            out += [rate_m, rate_f, rate_m / rate_f]
        return out

    point = stat(np.arange(len(c)))
    rng = np.random.default_rng(seed)
    draws = np.array([stat(rng.integers(0, len(c), len(c))) for _ in range(n_boot)])
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    rows, j = [], 0
    for measure in measures:
        for group in ("male", "female", "male_to_female_ratio"):
            rows.append(dict(variant=variant, measure=measure, group=group, students_male=int(male.sum()),
                             students_female=int((~male).sum()), value=point[j], ci_lo=lo[j], ci_hi=hi[j]))
            j += 1
    return rows


# ------------------------------------------------------------------------------- 2. retraining
def train(cfg: dict) -> pd.DataFrame:
    """Out-of-fold predictions of every model on the biased semi layer (same folds as the control)."""
    from stride.models import train as T
    d = cfg["discipline_bias"]
    ds = biased_dataset(cfg)
    name = f"semi_flags__bias_{d['bias']}"
    ws = T.Workspace(ds)
    T.cross_validate(ws, {"name": name, "layer": "semi", "fee_flags": True}, T.load_config())
    stride = T.collect_run(name, "semi")
    rows = B.select_rows(ws.table, "semi", LABEL)
    columns = B.select_columns(rows, fee_flags=True)
    dev = (rows["fold"] != HOLDOUT_FOLD).to_numpy()
    out = rows.loc[dev, A.ID + ["fold"]].copy()
    out["y"] = rows.loc[dev, LABEL].astype(int)
    for m in B.MODEL_NAMES:
        out[f"p_{m}"] = B.cross_validate(rows, columns, LABEL, m, B.load_config())[dev]
        log.info("%s on the biased layer done", m)
    out = out.merge(stride[A.ID + ["y", "p"]].rename(columns={"p": "p_stride", "y": "y_stride"}), on=A.ID, validate="one_to_one")
    assert len(out) == dev.sum() and (out["y"] == out["y_stride"]).all()
    out = out.drop(columns="y_stride")
    out.insert(0, "variant", f"bias_{d['bias']}")
    out.to_csv(RESULTS_DIR / "discipline_bias_predictions.csv", index=False, float_format="%.6f")
    return out


# ------------------------------------------------------------------------------- 3. risk gaps
def paired_frame(control: pd.DataFrame, biased: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """One row per risk-set row with the predictions of both variants, gender, marks and final status."""
    both = control.merge(biased[A.ID + ["y"] + [f"p_{m}" for m in MODELS]], on=A.ID, suffixes=("_control", "_bias"),
                         validate="one_to_one")
    assert len(both) == len(control) == len(biased) and (both["y_control"] == both["y_bias"]).all()
    return both.rename(columns={"y_control": "y"}).drop(columns="y_bias").merge(extra, on=A.ID, how="left", validate="one_to_one")


class Gaps:
    """Gender gaps of one scope (all semesters or one), for both variants, recomputed per resample."""

    def __init__(self, frame: pd.DataFrame, d: dict):
        self.y = frame["y"].to_numpy()
        self.male = frame["male"].to_numpy().astype(int)
        self.never = (frame["status"] != "dropout").to_numpy()
        ck = frame["sem_in_programme"] * 10 + frame["checkpoint"].map(A.CHECKPOINTS.index)
        stratum = ck.to_numpy() * (d["current_bins"] + 1) + bands(frame["cur_avg"], ck, d["current_bins"])
        self.cell, cells = pd.factorize(stratum)
        self.n_cells = len(cells)
        self.p, self.flag = {}, {}
        for variant in ("control", "bias"):
            for m in MODELS:
                p = frame[f"p_{m}_{variant}"].to_numpy()
                self.p[variant, m] = p
                self.flag[variant, m] = M.flag_top(p, ck.to_numpy(), d["capacity"]).astype(float)   # over all students
        self.student, students = pd.factorize(frame["student_id"])
        self.n_students = len(students)
        order = np.argsort(self.student, kind="stable")
        start = np.searchsorted(self.student[order], np.arange(self.n_students + 1))
        self.rows_of = lambda sample: np.concatenate([order[start[s]:start[s + 1]] for s in sample])

    def stat(self, rows: np.ndarray) -> np.ndarray:
        """[variant, model, gap]."""
        male, y, never, cell = self.male[rows], self.y[rows], self.never[rows], self.cell[rows]
        m1, m0 = male == 1, male == 0
        out = np.zeros((2, len(MODELS), len(GAPS)))
        for v, variant in enumerate(("control", "bias")):
            for i, m in enumerate(MODELS):
                p, flag = self.p[variant, m][rows], self.flag[variant, m][rows]
                gap, weight = stratified_gap(p, np.ones(len(rows)), cell, male, self.n_cells)
                out[v, i] = [p[m1].mean() - p[m0].mean(), (gap * weight).sum() / weight.sum(),
                             flag[m1].mean() - flag[m0].mean(),
                             flag[m1 & never].mean() - flag[m0 & never].mean(),
                             M.auroc(y[m1], p[m1]) - M.auroc(y[m0], p[m0])]
        return out


def risk_gaps(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = cfg["discipline_bias"]
    rows = []
    scopes = [(0, frame)] + [(int(s), g) for s, g in frame.groupby("sem_in_programme")]
    for k, (sem, g) in enumerate(scopes):
        gaps = Gaps(g.reset_index(drop=True), d)
        point = gaps.stat(np.arange(len(g)))
        rng = np.random.default_rng([cfg["bootstrap"]["seed"], k])
        draws = np.array([gaps.stat(gaps.rows_of(rng.integers(0, gaps.n_students, gaps.n_students)))
                          for _ in range(d["bootstrap_n"])])
        series = {"control": (point[0], draws[:, 0]), f"bias_{d['bias']}": (point[1], draws[:, 1]),
                  "change": (point[1] - point[0], draws[:, 1] - draws[:, 0])}
        for variant, (p, dr) in series.items():
            lo, hi = np.nanpercentile(dr, [2.5, 97.5], axis=0)
            for i, m in enumerate(MODELS):
                for j, gap in enumerate(GAPS):
                    rows.append(dict(sem_in_programme=sem, variant=variant, model=m, gap=gap, value=p[i, j],
                                     ci_lo=lo[i, j], ci_hi=hi[i, j]))
    return pd.DataFrame(rows).round(5)


def affected_rows(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Change in predicted risk (bias minus control) for the rows whose sanction record differs.

    `extra_sanctions` = sanctions recorded to date under the bias minus under the control. Most
    rows are unaffected, which dilutes the average gaps; this table looks at the affected rows.
    """
    d = cfg["discipline_bias"]
    groups = {"male_rows_with_extra_sanctions": (frame["extra_sanctions"] > 0).to_numpy(),
              "all_other_rows": (frame["extra_sanctions"] == 0).to_numpy()}
    student, students = pd.factorize(frame["student_id"])
    rng = np.random.default_rng([cfg["bootstrap"]["seed"], 99])
    weights = np.array([np.bincount(rng.integers(0, len(students), len(students)), minlength=len(students))
                        for _ in range(d["bootstrap_n"])])[:, student].astype(float)
    rows = []
    for name, mask in groups.items():
        for m in MODELS:
            change = (frame[f"p_{m}_bias"] - frame[f"p_{m}_control"]).to_numpy() * mask
            draws = (weights * change).sum(axis=1) / np.maximum((weights * mask).sum(axis=1), 1)
            rows.append(dict(rows=name, n_rows=int(mask.sum()), students=int(frame.loc[mask, "student_id"].nunique()),
                             model=m, mean_risk_control=float(frame.loc[mask, f"p_{m}_control"].mean()),
                             mean_risk_change=float(change.sum() / mask.sum()),
                             ci_lo=np.percentile(draws, 2.5), ci_hi=np.percentile(draws, 97.5)))
    return pd.DataFrame(rows).round(5)


def evaluate(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = cfg["discipline_bias"]
    project, biased_ds = load_dataset(), biased_dataset(cfg)
    sanctions = pd.DataFrame(sanction_audit(project, "control", d["bootstrap_n"], cfg["bootstrap"]["seed"])
                             + sanction_audit(biased_ds, f"bias_{d['bias']}", d["bootstrap_n"], cfg["bootstrap"]["seed"])).round(5)
    pred = A.default_predictions()
    control = pred[(pred["layer"] == "semi") & (pred["label"] == LABEL)][A.ID + ["y"] + [f"p_{m}" for m in MODELS]]
    biased = pd.read_csv(RESULTS_DIR / "discipline_bias_predictions.csv")
    extra = B.modelling_table(project)[A.ID + ["cur_avg", "status"]].merge(
        project.audit[["student_id", "gender_male"]].rename(columns={"gender_male": "male"}), on="student_id")
    frame = paired_frame(control, biased, extra)
    risk = risk_gaps(frame, cfg)
    to_date = lambda table: table[A.ID + ["na_sanctions_minor", "na_sanctions_major"]].set_index(A.ID).sum(axis=1)
    extra_sanctions = (to_date(B.modelling_table(biased_ds)) - to_date(B.modelling_table(project))).rename("extra_sanctions")
    frame = frame.merge(extra_sanctions.reset_index(), on=A.ID, how="left", validate="one_to_one")
    assert (frame.loc[frame["male"] == 0, "extra_sanctions"] == 0).all() and (frame["extra_sanctions"] >= 0).all()
    return sanctions, risk, affected_rows(frame, cfg)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["generate", "train", "evaluate", "all"])
    step = parser.parse_args().step
    cfg = load_config()
    assert DATA_DIR.exists()
    if step in ("generate", "all"):
        generate(cfg)
    if step in ("train", "all"):
        train(cfg)
    if step in ("evaluate", "all"):
        sanctions, risk, affected = evaluate(cfg)
        sanctions.to_csv(RESULTS_DIR / "discipline_bias_sanctions.csv", index=False)
        risk.to_csv(RESULTS_DIR / "discipline_bias_risk.csv", index=False)
        affected.to_csv(RESULTS_DIR / "discipline_bias_affected_rows.csv", index=False)
        log.info("wrote %d sanction rows and %d risk rows", len(sanctions), len(risk))


if __name__ == "__main__":
    main()
