"""T22 recourse with DiCE: what would have to happen next for the risk flag to go off?

Situation. A student has STRIDE's risk flag at Seq1 (or Seq2) of a semester. The next checkpoint
of the same semester is Seq2 (or the exam). Only what lies between the two can still be acted on:
  next_mark     the mean mark at the next assessment                    0 to 20
  next_absent   the number of units missed at the next assessment       0 to units enrolled
  fee_balance   unpaid share of the fees due (dated fees: semi layer)   0 to its present value
Everything else is frozen: entry profile, past semesters, the marks already obtained this
semester (past grades are never changed), sanctions, the undated real fee flags.

Recourse model. DiCE needs a model on a table, and a counterfactual must be a consistent state.
STRIDE reads events, so the recourse model is the CatBoost comparison model (T7 settings) on the
checkpoint features WITHOUT the features derived from current marks (so-far average, momentum,
own-baseline deviation, absent and not-passing shares, days overdue): otherwise a changed mark
would contradict them. It is cross-fitted on the project folds; a student's counterfactuals come
from the model that did not train on that student. Its accuracy is reported next to T7's.

Target. The risk at the next checkpoint falls below that checkpoint's flag threshold (top
`capacity` share of the recourse model's out-of-fold risks). DiCE (random sampling, model
agnostic) varies the three actionable values within their ranges; of the counterfactuals it
returns, the one asking for the smallest mark is kept. An exact scan over next_mark with no
absence and no unpaid fee says whether any recourse exists at all (a check on DiCE).

Feasible = a counterfactual exists whose mark is at most `max_mark_gain` points above the mean
mark of the student's previous assessment this semester (no mark so far counts as 0).

Feasibility is reported overall and by audit group (attributes joined here only, hard rule 2).

    python -m stride.explain.recourse

Outputs
  results/recourse_cases.csv    one row per flagged student and next checkpoint
  results/recourse_groups.csv   feasibility overall and by group, with 95% intervals
  results/recourse_gaps.csv     group minus reference, with 95% bootstrap intervals over students
  results/recourse_model.csv    accuracy of the recourse model
"""
from __future__ import annotations

import contextlib
import logging
import os

import numpy as np
import pandas as pd

from stride import RESULTS_DIR
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.eval import metrics as M
from stride.explain import breakdown as X
from stride.explain.checks import cluster_ci
from stride.explain.disparity import gap_table
from stride.explain.flags import logit
from stride.fairness import groups as G
from stride.models import baselines as B

log = logging.getLogger(__name__)
LABEL = "y_dropout"
# features computed from the current marks or tied to the fee balance: not in the recourse model
DERIVED = ["cur_avg", "cur_absent_share", "cur_not_passing_share", "mom_current_minus_cgpa", "mom_current_minus_prev_term",
           "mom_seq2_minus_seq1", "dev_own_baseline_z", "dev_absent_share_change", "na_fee_days_overdue"]
# next checkpoint -> (mark column, absent column, the previous assessment's mark column)
NEXT = {"seq2": ("cur_seq2_mean", "cur_seq2_absent", "cur_seq1_mean"), "exam": ("cur_exam_mean", "cur_exam_absent", "cur_seq2_mean")}
FEE = "na_fee_balance_ratio"
ACTIONABLE = ["next_mark", "next_absent", "fee_balance"]
MEASURES = ["below_already", "recourse_exists", "dice_found", "feasible", "mark_needed", "mark_gain_needed"]


def recourse_columns(rows: pd.DataFrame, fee_flags: bool) -> list[str]:
    return [c for c in B.select_columns(rows, fee_flags) if c not in DERIVED]


def small_frame(rows: pd.DataFrame) -> pd.DataFrame:
    """The actionable values of each next-checkpoint row as they actually were."""
    seq2 = (rows["checkpoint"] == "seq2").to_numpy()
    pick = lambda i: np.where(seq2, rows[NEXT["seq2"][i]], rows[NEXT["exam"][i]]).astype(float)
    fee = rows[FEE].to_numpy(dtype=float) if FEE in rows else np.zeros(len(rows))
    return pd.DataFrame({"row": np.arange(len(rows), dtype=float), "next_mark": np.nan_to_num(pick(0)),
                         "next_absent": np.nan_to_num(pick(1)), "fee_balance": np.nan_to_num(fee)})


class RecourseModel:
    """The fitted model as DiCE sees it: a classifier on (row, next_mark, next_absent, fee_balance).

    The frozen features are looked up by `row` and the actionable ones written into them. The
    probability is shifted so that 0.5 is the row's flag threshold: class 1 = still flagged.
    """

    def __init__(self, model, rows: pd.DataFrame, columns: list[str], threshold: np.ndarray):
        self.model, self.columns, self.threshold = model, columns, np.asarray(threshold, dtype=float)
        self.frozen = B.design(rows, columns).reset_index(drop=True)
        self.seq2 = (rows["checkpoint"] == "seq2").to_numpy()
        self.units = rows["cur_units"].to_numpy(dtype=float)
        self.classes_ = np.array([0, 1])

    def risk(self, small: pd.DataFrame) -> np.ndarray:
        i = small["row"].to_numpy().round().astype(int)
        X_ = self.frozen.iloc[i].reset_index(drop=True)
        absent = np.clip(small["next_absent"].to_numpy(dtype=float).round(), 0, self.units[i])
        mark = np.where(absent >= self.units[i], np.nan, small["next_mark"].to_numpy(dtype=float))   # all missed: no mark
        for kind, mask in (("seq2", self.seq2[i]), ("exam", ~self.seq2[i])):
            X_.loc[mask, NEXT[kind][0]], X_.loc[mask, NEXT[kind][1]] = mark[mask], absent[mask]
        if FEE in self.columns:
            X_[FEE] = np.where(self.frozen[FEE].iloc[i].isna().to_numpy(), np.nan, small["fee_balance"].to_numpy(dtype=float))
        return self.model.predict_proba(X_[self.columns])[:, 1]

    def predict_proba(self, small) -> np.ndarray:
        small = small if isinstance(small, pd.DataFrame) else pd.DataFrame(np.asarray(small), columns=["row"] + ACTIONABLE)
        i = small["row"].to_numpy(dtype=float).round().astype(int)
        q = 1 / (1 + np.exp(-(logit(self.risk(small.astype(float))) - logit(self.threshold[i]))))
        return np.column_stack([1 - q, q])

    def predict(self, small) -> np.ndarray:
        return (self.predict_proba(small)[:, 1] >= 0.5).astype(int)


def exact_scan(model: RecourseModel, small: pd.DataFrame, step: float = 0.5) -> np.ndarray:
    """Lowest next_mark that takes each row below its threshold with no absence and no unpaid fee (NaN: none)."""
    grid = np.arange(0.0, 20.0 + step, step)
    best = np.full(len(small), np.nan)
    for mark in grid[::-1]:
        trial = small.assign(next_mark=mark, next_absent=0.0, fee_balance=0.0)
        ok = model.predict_proba(trial)[:, 1] < 0.5
        best = np.where(ok, mark, best)
    return best


def dice_counterfactuals(model: RecourseModel, small: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per row: the DiCE counterfactual asking for the lowest mark (NaN columns when none is found)."""
    import dice_ml
    data = dice_ml.Data(dataframe=small.assign(flagged=model.predict(small)), continuous_features=["row"] + ACTIONABLE,
                        outcome_name="flagged")
    explainer = dice_ml.Dice(data, dice_ml.Model(model=model, backend="sklearn"), method="random")
    out = np.full((len(small), 3), np.nan)
    for n, (_, query) in enumerate(small.iterrows()):
        units = model.units[int(query["row"])]
        ranges = {"next_mark": [0.0, 20.0], "next_absent": [0.0, float(units)], "fee_balance": [0.0, float(query["fee_balance"])]}
        vary = [f for f in ACTIONABLE if ranges[f][1] > ranges[f][0]]
        try:
            with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
                found = explainer.generate_counterfactuals(
                    query.to_frame().T, total_CFs=cfg["total_cfs"], desired_class=0, features_to_vary=vary,
                    permitted_range={f: ranges[f] for f in vary}, random_seed=cfg["seed"] + n, verbose=False,
                    sample_size=cfg["sample_size"]).cf_examples_list[0].final_cfs_df
        except Exception as error:                                      # DiCE raises when it finds none
            if "No counterfactuals found" not in str(error) and "counterfactual" not in str(error).lower():
                raise
            found = None
        if found is not None and len(found):
            found = found[ACTIONABLE].astype(float)
            valid = found[model.predict(found.assign(row=query["row"])[["row"] + ACTIONABLE]) == 0]   # checked again here
            if len(valid):
                out[n] = valid.sort_values("next_mark").iloc[0].to_numpy()
    return pd.DataFrame(out, columns=[f"cf_{f}" for f in ACTIONABLE], index=small.index)


def fit_layer(rows: pd.DataFrame, columns: list[str], cfg: dict, base: dict):
    """Cross-fitted recourse models and their out-of-fold risk for the development rows."""
    X_, y, fold = B.design(rows, columns), rows[LABEL].astype(int).to_numpy(), rows["fold"].to_numpy()
    risk, models = np.full(len(rows), np.nan), {}
    for f in sorted(set(fold) - {HOLDOUT_FOLD}):
        train = (fold != f) & (fold != HOLDOUT_FOLD)
        models[f] = B.make_model("catboost", columns, base, base["seed"] + int(f)).fit(X_[train], y[train])
        risk[fold == f] = models[f].predict_proba(X_[fold == f])[:, 1]
    return models, risk


def cases(rows: pd.DataFrame, models: dict, risk: np.ndarray, columns: list[str], flagged_before: pd.Series, cfg: dict) -> pd.DataFrame:
    """rows: development rows of a layer (with `time`). flagged_before: STRIDE's risk flag at the PREVIOUS checkpoint."""
    dev = rows["fold"].to_numpy() != HOLDOUT_FOLD
    time = rows["time"].to_numpy()
    top = M.flag_top(np.where(dev, risk, -1.0), time, cfg["capacity"]) & dev
    threshold = pd.Series(risk[top]).groupby(time[top]).min()            # lowest flagged risk per checkpoint
    wanted = dev & rows["checkpoint"].isin(list(NEXT)).to_numpy() & flagged_before.to_numpy()
    out = []
    for f, model in models.items():
        part = rows[wanted & (rows["fold"].to_numpy() == f)].reset_index(drop=True)
        if part.empty:
            continue
        wrapped = RecourseModel(model, part, columns, part["time"].map(threshold).to_numpy())
        small = small_frame(part)
        previous = np.nan_to_num(np.where(wrapped.seq2, part[NEXT["seq2"][2]], part[NEXT["exam"][2]]).astype(float))
        case = part[A.ID + ["fold", LABEL]].copy()
        case["risk"], case["threshold"] = wrapped.risk(small), wrapped.threshold
        case["below_already"] = (wrapped.predict(small) == 0).astype(float)
        case["previous_mark"], case["units"] = previous, wrapped.units
        case = pd.concat([case, small[ACTIONABLE]], axis=1)
        need = case["below_already"].to_numpy() == 0
        case["min_mark_exact"] = np.where(need, exact_scan(wrapped, small), np.nan)
        cf = dice_counterfactuals(wrapped, small[need], cfg).reindex(small.index)
        case = pd.concat([case, cf], axis=1)
        case["recourse_exists"] = np.where(need, case["min_mark_exact"].notna(), np.nan)
        case["dice_found"] = np.where(need, case["cf_next_mark"].notna(), np.nan)
        case["mark_needed"] = case["cf_next_mark"]
        case["mark_gain_needed"] = case["cf_next_mark"] - previous
        case["feasible"] = np.where(need, case["mark_gain_needed"] <= cfg["max_mark_gain"], np.nan)   # NaN gain -> not feasible
        out.append(case)
        log.info("fold %s: %d cases, %d need recourse, DiCE found %d", f, len(case), need.sum(), int(case["dice_found"].sum()))
    return pd.concat(out, ignore_index=True)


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
    full, fair, base = X.load_config(), G.load_config(), B.load_config()
    cfg = {**full["recourse"], "capacity": full["capacity"]}
    ds = load_dataset()
    groups, table = G.student_groups(ds, fair), B.modelling_table(ds)
    table["student_id"] = table["student_id"].astype(str)
    table["time"] = (table["sem_in_programme"] - 1) * len(A.CHECKPOINTS) + table["checkpoint"].map(A.CHECKPOINTS.index)
    flags = pd.read_csv(RESULTS_DIR / "flags_rows.csv", dtype={"student_id": str})
    flags["time"] = (flags["sem_in_programme"] - 1) * len(A.CHECKPOINTS) + flags["checkpoint"].map(A.CHECKPOINTS.index) + 1
    out = {"cases": [], "groups": [], "gaps": [], "model": []}
    for run in cfg["runs"]:
        layer, fee_flags = run["layer"], run["fee_flags"]
        rows = B.select_rows(table, layer, LABEL)
        columns = recourse_columns(rows, fee_flags)
        models, risk = fit_layer(rows, columns, cfg, base)
        before = flags[flags["run"] == run["name"]].set_index(["student_id", "time"])["risk_flag"]
        flagged_before = pd.Series(before.reindex(pd.MultiIndex.from_frame(rows[["student_id", "time"]])).fillna(0).to_numpy() == 1)
        dev = rows["fold"].to_numpy() != HOLDOUT_FOLD
        y = rows[LABEL].to_numpy()
        out["model"].append(pd.DataFrame([dict(model="catboost, recourse features", features=len(columns), n=int(dev.sum()),
                                               auroc=M.auroc(y[dev], risk[dev]), auprc=M.auprc(y[dev], risk[dev]))]))
        case = cases(rows, models, risk, columns, flagged_before, cfg)
        values, gaps = group_tables(case, groups, fair, cfg)
        out["cases"].append(case), out["groups"].append(values), out["gaps"].append(gaps)
        for t in (out["cases"][-1], out["groups"][-1], out["gaps"][-1], out["model"][-1]):
            t.insert(0, "run", run["name"])
            t.insert(1, "layer", layer)
        log.info("%s: %d cases", run["name"], len(case))
    for key, tables in out.items():
        pd.concat(tables, ignore_index=True).round(4).to_csv(RESULTS_DIR / f"recourse_{key}.csv", index=False)


if __name__ == "__main__":
    main()
