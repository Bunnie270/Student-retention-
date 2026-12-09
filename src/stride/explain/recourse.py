"""T22 recourse with DiCE, on STRIDE itself: what would have to happen next for the risk flag to go off?

Situation. A student has STRIDE's risk flag at Seq1 (or Seq2) of a semester. The next checkpoint
of the same semester is Seq2 (or the exam). Only what lies between the two can still be acted on:
  next_mark    the mean mark at the next assessment (0 to 20)
  attend_all   sit the next assessment in every unit (instead of missing the ones that were missed)
  pay_fees     pay the outstanding fees before the checkpoint (dated fees: semi layer only)
Everything else is frozen: entry profile, past semesters, the marks already obtained this
semester (past grades are never changed), sanctions, the undated real fee flags.

No other model is involved. A counterfactual is written into a COPY of the student's records and
STRIDE's own inputs are rebuilt from it with the project's builders (features, event tokens), so
the state is consistent by construction. It is scored by the STRIDE models that did not train on
that student (5 seeds, averaged) and compared with STRIDE's own flag threshold at that checkpoint.
A copy without any change reproduces the student's cross-validated risk (tested).

How a counterfactual is written into the records
  next_mark    every unit's mark at the next assessment is shifted by the same amount so that
               their mean becomes the target (clipped to 0-20);
  attend_all   a unit that was missed at the next assessment gets the target mark;
  pay_fees     one payment of the outstanding amount, dated on the checkpoint day.
Two horizons (configs/explain.yaml: recourse.horizons): "next" looks one assessment ahead (flagged
at a checkpoint, judged at the next); "rest" covers the rest of the semester (flagged after Seq1,
judged after the exam, with BOTH remaining assessments changed to the target mark).
Rebuilding records per candidate is slow inside DiCE's sampling, so STRIDE is evaluated once on
a grid per student (next_mark in steps of `mark_step`, attend_all yes/no, pay_fees yes/no) and
DiCE (random sampling, model agnostic) searches that grid. Of the counterfactuals it returns,
the one asking for the lowest mark is kept. Because the grid is complete, "any recourse exists"
is known exactly and serves as a check on DiCE.

Two readings of "can the student get there?", both against the mean mark of the student's
previous assessment this semester (no mark so far counts as 0):
  feasible          the counterfactual's mark is at most `max_mark_gain` points above it;
  within_observed   it is at most as far above it as the `observed_quantile` of the gains that
                    flagged students actually made between the two assessments. Beyond that the
                    model is asked about mark jumps the data hardly contain (extrapolation).

Feasibility is reported overall and by audit group (attributes joined here only, hard rule 2).

    python -m stride.explain.recourse

Outputs
  results/recourse_cases.csv    one row per flagged student and next checkpoint
  results/recourse_groups.csv   feasibility overall and by group, with 95% intervals
  results/recourse_gaps.csv     group minus reference, with 95% bootstrap intervals over students
"""
from __future__ import annotations

import contextlib
import dataclasses
import logging
import os

import numpy as np
import pandas as pd
import torch

from stride import RESULTS_DIR, ROOT
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.explain import breakdown as X
from stride.explain.checks import cluster_ci
from stride.explain.disparity import gap_table
from stride.explain.flags import logit
from stride.fairness import groups as G
from stride.features.build import build_features
from stride.features.tokens import TokenDataset, build_token_store
from stride.features.visibility import ASSESSMENT_DAYS, KEY_COLUMNS
from stride.models import train as T
from stride.models.baselines import modelling_table
from stride.models.head import hazards

log = logging.getLogger(__name__)
GRID_DIR = ROOT / "artifacts" / "recourse"                          # STRIDE's risk on the grid, per run
PREVIOUS = {"seq2": "seq1", "exam": "seq2"}                         # next assessment -> the one before it
EVENT_TABLES = ["terms", "fees", "payments", "discipline", "admin"]
ACTIONABLE = ["next_mark", "attend_all", "pay_fees"]
MEASURES = ["below_already", "recourse_exists", "dice_found", "feasible", "within_observed", "mark_needed", "mark_gain_needed"]


# ------------------------------------------------------------------------------- cases
def load_cases(run: str, table: pd.DataFrame, flags: pd.DataFrame, horizon: str = "next") -> pd.DataFrame:
    """Rows at which recourse is judged, for the students who had STRIDE's risk flag earlier in the semester.

    horizon "next": flagged at one checkpoint, judged at the next one (one assessment ahead).
    horizon "rest": flagged after Seq1, judged after the exam (the two remaining assessments).
    table: modelling table (features as they actually were). flags: results/flags_rows.csv."""
    f = flags[flags["run"] == run].copy()
    f["time"] = (f["sem_in_programme"] - 1) * len(A.CHECKPOINTS) + f["checkpoint"].map(A.CHECKPOINTS.index)
    f = f.sort_values(["student_id", "time"])
    f["threshold"] = f["time"].map(f[f["risk_flag"] == 1].groupby("time")["p"].min())     # lowest flagged risk of the checkpoint
    same_term = f.groupby(["student_id", "sem_in_programme"])
    f["flagged_before"] = same_term["risk_flag"].shift(2 if horizon == "rest" else 1).fillna(0)
    judged = ["exam"] if horizon == "rest" else list(PREVIOUS)
    cases = f[(f["flagged_before"] == 1) & f["checkpoint"].isin(judged)][A.ID + ["p", "threshold"]]
    cases = cases.merge(table[A.ID + ["fold", "cur_units", "cur_seq1_mean", "cur_seq2_mean", "cur_exam_mean", "cur_seq2_absent",
                                      "cur_exam_absent", "na_fee_balance_ratio"]], on=A.ID, validate="one_to_one")
    seq2 = cases["checkpoint"] == "seq2"
    cases["previous_mark"] = np.where(seq2, cases["cur_seq1_mean"], cases["cur_seq2_mean"])
    cases["next_mark"] = np.where(seq2, cases["cur_seq2_mean"], cases["cur_exam_mean"])
    cases["next_absent"] = np.where(seq2, cases["cur_seq2_absent"], cases["cur_exam_absent"])
    if horizon == "rest":                                             # both remaining assessments: Seq2 and the exam
        cases["previous_mark"] = cases["cur_seq1_mean"]
        cases["next_mark"] = cases[["cur_seq2_mean", "cur_exam_mean"]].mean(axis=1)
        cases["next_absent"] = cases[["cur_seq2_absent", "cur_exam_absent"]].sum(axis=1)
    cases["fee_balance"] = cases["na_fee_balance_ratio"].fillna(0.0)
    cases["day"] = cases["checkpoint"].map(ASSESSMENT_DAYS)
    cases = cases.rename(columns={"cur_units": "units"}).reset_index(drop=True)
    cases.insert(0, "case", np.arange(len(cases)))
    return cases[["case"] + A.ID + ["day", "fold", "p", "threshold", "units", "previous_mark", "next_mark", "next_absent", "fee_balance"]]


# ------------------------------------------------------------------------------- counterfactual records
AHEAD = {"next": {"seq2": ["seq2"], "exam": ["exam"]}, "rest": {"exam": ["seq2", "exam"]}}     # assessments that may still change


def clone_dataset(ds, cases: pd.DataFrame, mark: float | None = None, attend: bool = False, pay: bool = False, horizon: str = "next"):
    """A dataset with one copy of each case's student (records up to the case's semester), changed as asked.

    mark None: no change to the marks. Returns (dataset, keys); the copies are named <student>~<case>."""
    who = cases[["case", "student_id", "sem_in_programme", "checkpoint", "day"]].rename(
        columns={"sem_in_programme": "k", "checkpoint": "next", "day": "d"})
    who = who.assign(student_id=who["student_id"].astype(str))
    name = lambda t: (t["student_id"].astype(str) + "~" + t["case"].astype(str))

    def copies(table: pd.DataFrame) -> pd.DataFrame:
        t = table.assign(student_id=table["student_id"].astype(str)).merge(who, on="student_id")
        return t[t["sem_in_programme"] <= t["k"]].reset_index(drop=True) if "sem_in_programme" in t else t

    def tidy(t: pd.DataFrame, like: pd.DataFrame) -> pd.DataFrame:
        return t.assign(student_id=name(t))[list(like.columns)].astype(like.dtypes.to_dict()).reset_index(drop=True)

    en = copies(ds.enrolments)
    if mark is not None:
        for judged, column in [(j, c) for j, columns in AHEAD[horizon].items() for c in columns]:
            now = ((en["sem_in_programme"] == en["k"]) & (en["next"] == judged)).to_numpy()
            old = en.loc[now, column]
            new = (old + (mark - old.groupby(en.loc[now, "case"]).transform("mean"))).clip(0, 20)
            if attend:
                missed = new.isna()
                new = new.fillna(mark)
                en.loc[missed[missed].index, "absent_all"] = 0
            en.loc[now, column] = new
    payments = copies(ds.payments)
    if pay:
        fees = copies(ds.fees)
        due = fees[(fees["sem_in_programme"] < fees["k"]) | (fees["due_day"] <= fees["d"])].groupby("case")["amount_due"].sum()
        paid = payments[(payments["sem_in_programme"] < payments["k"]) | (payments["day"] <= payments["d"])].groupby("case")["amount"].sum()
        owed = (due - paid.reindex(due.index).fillna(0.0)).clip(lower=0)
        extra = who.merge(owed[owed > 0].rename("amount").reset_index(), on="case").assign(source="self")
        extra = extra.assign(sem_in_programme=extra["k"], day=extra["d"])
        payments = pd.concat([payments, extra], ignore_index=True)
    students = copies(ds.students)
    tables = {"students": tidy(students, ds.students), "enrolments": tidy(en, ds.enrolments), "payments": tidy(payments, ds.payments)}
    tables.update({n: tidy(copies(getattr(ds, n)), getattr(ds, n)) for n in EVENT_TABLES if n != "payments"})
    clone = dataclasses.replace(ds, **tables, outcomes=ds.outcomes.iloc[0:0], audit=ds.audit.iloc[0:0],
                                true_conduct=ds.true_conduct.iloc[0:0])
    keys = pd.DataFrame({"student_id": name(who).astype(ds.students["student_id"].dtype), "sem_in_programme": who["k"].astype("int8"),
                         "checkpoint": who["next"], "day": who["d"]})[KEY_COLUMNS]
    return clone, keys


def stride_inputs(clone, keys: pd.DataFrame):
    """STRIDE's inputs for the copies: the feature rows and the event-token dataset."""
    rows = keys.merge(build_features(clone, keys), on=KEY_COLUMNS[:3], validate="one_to_one")
    return rows, TokenDataset(build_token_store(clone, keys), keys)


class Scorer:
    """Dropout risk from the STRIDE models of a run that did not train on the student (seed average)."""

    def __init__(self, run: str, layer: str, artifacts=None, seeds=None):
        self.run, self.dir = run, artifacts or T.ARTIFACTS / run
        self.causes = list(T.CAUSES[layer])
        self.dropout = [i for i, c in enumerate(self.causes) if c.startswith("dropout")]
        self.seeds = seeds if seeds is not None else T.load_config()["train"]["seeds"]
        self.models = {}

    def model(self, seed: int, fold: int):
        if (seed, fold) not in self.models:
            self.models[seed, fold] = X.load_model(self.dir / f"seed{seed}_fold{fold}.pt", len(self.causes))
        return self.models[seed, fold]

    def risk(self, rows: pd.DataFrame, dataset: TokenDataset, fold: np.ndarray) -> np.ndarray:
        out = np.zeros(len(rows))
        with torch.no_grad():
            for f in np.unique(fold):
                for idx in np.array_split(np.flatnonzero(fold == f), max(1, int((fold == f).sum() // 1024) + 1)):
                    batch, part = dataset.batch(idx), rows.iloc[idx]
                    for seed in self.seeds:
                        model, prep = self.model(seed, int(f))
                        out[idx] += hazards(model(batch, prep.transform(part))["logit"])[:, self.dropout].sum(dim=1).numpy()
        return out / len(self.seeds)


def risk_grid(ds, cases: pd.DataFrame, scorer: Scorer, marks: np.ndarray, with_fees: bool, horizon: str = "next"):
    """STRIDE's risk for every case and scenario: [cases, marks, attend 0/1, pay 0/1], and the unchanged copy's risk."""
    fold = cases["fold"].to_numpy()
    factual = scorer.risk(*stride_inputs(*clone_dataset(ds, cases)), fold)
    grid = np.zeros((len(cases), len(marks), 2, 2))
    for i, mark in enumerate(marks):
        for attend in (0, 1):
            for pay in ((0, 1) if with_fees else (0,)):
                grid[:, i, attend, pay] = scorer.risk(*stride_inputs(*clone_dataset(ds, cases, float(mark), bool(attend), bool(pay), horizon)), fold)
            if not with_fees:
                grid[:, i, attend, 1] = grid[:, i, attend, 0]
        log.info("%s: mark %.1f done", scorer.run, mark)
    return grid, factual


# ------------------------------------------------------------------------------- DiCE on the grid
class GridModel:
    """STRIDE's flag on the grid, as DiCE sees it: a classifier on (row, next_mark, attend_all, pay_fees).

    Class 1 = still flagged: the probability is shifted so that 0.5 is the row's flag threshold."""

    def __init__(self, grid: np.ndarray, marks: np.ndarray, threshold: np.ndarray):
        self.grid, self.marks, self.threshold = grid, np.asarray(marks, dtype=float), np.asarray(threshold, dtype=float)
        self.classes_ = np.array([0, 1])

    def risk(self, small: pd.DataFrame) -> np.ndarray:
        row = small["row"].to_numpy(dtype=float).round().astype(int)
        step = self.marks[1] - self.marks[0]
        mark = np.clip(((small["next_mark"].to_numpy(dtype=float) - self.marks[0]) / step).round(), 0, len(self.marks) - 1).astype(int)
        yes = lambda c: np.clip(small[c].to_numpy(dtype=float).round(), 0, 1).astype(int)
        return self.grid[row, mark, yes("attend_all"), yes("pay_fees")]

    def predict_proba(self, small) -> np.ndarray:
        small = small if isinstance(small, pd.DataFrame) else pd.DataFrame(np.asarray(small), columns=["row"] + ACTIONABLE)
        small = small.astype(float)
        row = small["row"].to_numpy().round().astype(int)
        q = 1 / (1 + np.exp(-(logit(self.risk(small)) - logit(self.threshold[row]))))
        return np.column_stack([1 - q, q])

    def predict(self, small) -> np.ndarray:
        return (self.predict_proba(small)[:, 1] >= 0.5).astype(int)


def start_frame(cases: pd.DataFrame, marks: np.ndarray) -> pd.DataFrame:
    """Where each student actually stood, in the grid's terms (the starting point of DiCE's search)."""
    step = marks[1] - marks[0]
    return pd.DataFrame({"row": np.arange(len(cases), dtype=float),
                         "next_mark": (cases["next_mark"].fillna(0.0) / step).round().to_numpy() * step,
                         "attend_all": (cases["next_absent"].fillna(0) == 0).astype(float).to_numpy(),
                         "pay_fees": (cases["fee_balance"] <= 0).astype(float).to_numpy()})


def exact_minimum(model: GridModel) -> np.ndarray:
    """Lowest next_mark on the grid that clears the flag when everything else is done too (NaN: no recourse at all)."""
    below = model.grid < model.threshold[:, None, None, None]
    any_way = below.any(axis=(2, 3))                                           # [cases, marks]
    return np.where(any_way.any(axis=1), model.marks[any_way.argmax(axis=1)], np.nan)


def dice_counterfactuals(model: GridModel, small: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per row: the DiCE counterfactual asking for the lowest mark (NaN columns when none is found)."""
    import dice_ml
    data = dice_ml.Data(dataframe=small.assign(flagged=model.predict(small)), continuous_features=["row"] + ACTIONABLE,
                        outcome_name="flagged")
    explainer = dice_ml.Dice(data, dice_ml.Model(model=model, backend="sklearn"), method="random")
    out = np.full((len(small), 3), np.nan)
    for n, (_, query) in enumerate(small.iterrows()):
        ranges = {"next_mark": [float(model.marks[0]), float(model.marks[-1])], "attend_all": [float(query["attend_all"]), 1.0],
                  "pay_fees": [float(query["pay_fees"]), 1.0]}                 # an action can be taken, not undone
        vary = [f for f in ACTIONABLE if ranges[f][1] > ranges[f][0]]
        try:
            with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
                found = explainer.generate_counterfactuals(
                    query.to_frame().T, total_CFs=cfg["total_cfs"], desired_class=0, features_to_vary=vary,
                    permitted_range={f: ranges[f] for f in vary}, random_seed=cfg["seed"] + n, verbose=False,
                    sample_size=cfg["sample_size"]).cf_examples_list[0].final_cfs_df
        except Exception as error:                                      # DiCE raises when it finds none
            if "counterfactual" not in str(error).lower():
                raise
            found = None
        if found is not None and len(found):
            found = found[ACTIONABLE].astype(float)
            found["attend_all"], found["pay_fees"] = found["attend_all"].round(), found["pay_fees"].round()
            valid = found[model.predict(found.assign(row=query["row"])[["row"] + ACTIONABLE]) == 0]   # checked again here
            if len(valid):
                out[n] = valid.sort_values("next_mark").iloc[0].to_numpy()
    return pd.DataFrame(out, columns=[f"cf_{f}" for f in ACTIONABLE], index=small.index)


def evaluate_cases(cases: pd.DataFrame, grid: np.ndarray, factual: np.ndarray, marks: np.ndarray, cfg: dict) -> pd.DataFrame:
    """The case table: where the student stood, whether recourse exists, and DiCE's counterfactual."""
    model = GridModel(grid, marks, cases["threshold"].to_numpy())
    case = cases.copy()
    case["risk"] = factual                                                      # the unchanged copy: equals `p` up to rounding
    case["below_already"] = (factual < case["threshold"]).astype(float)
    need = case["below_already"].to_numpy() == 0
    small = start_frame(cases, marks)
    case["min_mark_exact"] = np.where(need, exact_minimum(model), np.nan)
    case = pd.concat([case, dice_counterfactuals(model, small[need], cfg).reindex(small.index)], axis=1)
    case["recourse_exists"] = np.where(need, case["min_mark_exact"].notna(), np.nan)
    case["dice_found"] = np.where(need, case["cf_next_mark"].notna(), np.nan)
    case["mark_needed"] = case["cf_next_mark"]
    case["mark_gain_needed"] = case["cf_next_mark"] - case["previous_mark"].fillna(0.0)
    case["feasible"] = np.where(need, case["mark_gain_needed"] <= cfg["max_mark_gain"], np.nan)      # NaN gain -> not feasible
    # how far marks actually moved between the two assessments among these flagged students
    actual = (case["next_mark"].fillna(0.0) - case["previous_mark"].fillna(0.0))
    case["observed_gain_limit"] = actual.quantile(cfg["observed_quantile"])
    case["within_observed"] = np.where(need, case["mark_gain_needed"] <= case["observed_gain_limit"], np.nan)
    return case


def group_tables(case: pd.DataFrame, groups: pd.DataFrame, fair: dict, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    boot, students = cfg["bootstrap"], case["student_id"].astype(str).to_numpy()
    member = groups.set_index("student_id").reindex(students)
    values, gaps = [], []

    def describe(attribute, group, keep):
        for measure in MEASURES:
            v = case[measure].to_numpy(dtype=float)[keep]
            ok = ~np.isnan(v)
            lo, hi = cluster_ci(v, students[keep], boot["n"], boot["seed"]) if ok.any() else (np.nan, np.nan)
            values.append(dict(attribute=attribute, group=group, measure=measure, n=int(ok.sum()),
                               students=len(set(students[keep][ok])), value=np.nanmean(v) if ok.any() else np.nan, ci_lo=lo, ci_hi=hi))

    describe("all", "all", np.ones(len(case), dtype=bool))
    for attribute in fair["attributes"]:
        name, (reference, *others) = attribute["name"], attribute["levels"]
        level = member[name].to_numpy()
        for group in [reference] + others:
            describe(name, group, level == group)
        for group in others:
            for measure in MEASURES:
                v = case[measure].to_numpy(dtype=float)
                ok = ~np.isnan(v)
                a, b = ok & (level == group), ok & (level == reference)
                row = dict(attribute=name, group=group, reference=reference, measure=measure, n=int(a.sum()), reference_n=int(b.sum()),
                           enough=int(min(len(set(students[a])), len(set(students[b]))) >= cfg["min_students"]))
                if a.any() and b.any():
                    g, r, gap, lo, hi = gap_table(v[ok, None], students[ok], a[ok], b[ok], boot["n"], boot["seed"])[0]
                    row.update(group_value=g, reference_value=r, gap=gap, ci_lo=lo, ci_hi=hi)
                gaps.append(row)
    return pd.DataFrame(values), pd.DataFrame(gaps)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    full, fair = X.load_config(), G.load_config()
    cfg = full["recourse"]
    ds = load_dataset()
    groups, table = G.student_groups(ds, fair), modelling_table(ds)
    table["student_id"] = table["student_id"].astype(str)
    flags = pd.read_csv(RESULTS_DIR / "flags_rows.csv", dtype={"student_id": str})
    marks = np.arange(0.0, 20.0 + cfg["mark_step"] / 2, cfg["mark_step"])
    out = {"cases": [], "groups": [], "gaps": []}
    for horizon in cfg["horizons"]:
        for run in cfg["runs"]:
            cases = load_cases(run["name"], table, flags, horizon)
            saved = GRID_DIR / (f"{run['name']}.npz" if horizon == "next" else f"{run['name']}__{horizon}.npz")
            if saved.exists() and np.array_equal(np.load(saved)["keys"], cases[A.ID].to_numpy(dtype=str)) and np.array_equal(np.load(saved)["marks"], marks):
                grid, factual = np.load(saved)["grid"], np.load(saved)["factual"]
            else:
                grid, factual = risk_grid(ds, cases, Scorer(run["name"], run["layer"]), marks, run["layer"] == "semi", horizon)
                GRID_DIR.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(saved, grid=grid, factual=factual, marks=marks, keys=cases[A.ID].to_numpy(dtype=str))
            log.info("%s (%s): %d cases; unchanged copy against the cross-validated risk: largest difference %.5f", run["name"], horizon,
                     len(cases), np.abs(factual - cases["p"]).max())
            case = evaluate_cases(cases, grid, factual, marks, cfg)
            values, gaps = group_tables(case, groups, fair, cfg)
            for key, t in (("cases", case.drop(columns="case")), ("groups", values), ("gaps", gaps)):
                t.insert(0, "run", run["name"])
                t.insert(1, "layer", run["layer"])
                t.insert(2, "horizon", horizon)
                out[key].append(t)
            need = case["below_already"] == 0
            log.info("%s (%s): %d need recourse; exists %d, DiCE found %d, feasible %d, within observed %d", run["name"], horizon,
                     int(need.sum()), int(case["recourse_exists"].sum()), int(case["dice_found"].sum()), int(case["feasible"].sum()),
                     int(case["within_observed"].sum()))
    for key, tables in out.items():
        pd.concat(tables, ignore_index=True).round(4).to_csv(RESULTS_DIR / f"recourse_{key}.csv", index=False)


if __name__ == "__main__":
    main()
