"""T5 feature families, all computed as of the checkpoint.

`build_features(ds, keys)` reads the data ONLY through `visible_data` (hard rule 1), so every
value at (semester k, day d) depends only on what that checkpoint may see. `FEATURES` is the
feature dictionary: name, family, kind, availability rule, description.

Conventions
  * "completed terms" = semesters < k (their results are published).
  * "so-far mark" of a unit = weighted mean of the assessments already sat this semester
    (weights 0.15 / 0.15 / 0.70, renormalised). A missing mark in a sat assessment = absent.
  * Each unit counts as one credit.
  * Non-academic features are NaN in semesters 1-2: no dated events exist in the real layer.

Run as a script to write results/features.csv and results/feature_dictionary.csv:
    python -m stride.features.build
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR
from stride.data.checkpoints import CHECKPOINT_DAYS, build_checkpoint_index
from stride.data.loaders import FEES_DUE_DAY, PASS_MARK, REAL_SEMESTERS, Dataset, load_dataset
from stride.features.visibility import ASSESSMENT_DAYS, KEY_COLUMNS, visible_data

log = logging.getLogger(__name__)
ID_COLUMNS = KEY_COLUMNS[:3]
WEIGHTS = {"seq1": 0.15, "seq2": 0.15, "exam": 0.70}
ALWAYS, PAST, SEMI = "known at enrolment", "completed semesters only (results day 135)", \
    "semesters 3-6 only; events dated <= checkpoint day"

# (name, family, kind, availability rule, description)
FEATURES = [
    ("ck_semester", "checkpoint", "numeric", ALWAYS, "semester in programme (1-6)"),
    ("ck_position", "checkpoint", "numeric", ALWAYS, "checkpoint within the semester: 0 seq1, 1 seq2, 2 exam"),
    # ---- static
    ("st_course", "static", "categorical", ALWAYS, "programme code"),
    ("st_application_mode", "static", "categorical", ALWAYS, "application mode code"),
    ("st_application_order", "static", "numeric", ALWAYS, "application preference order"),
    ("st_previous_qualification", "static", "categorical", ALWAYS, "previous qualification code"),
    ("st_mother_qualification", "static", "categorical", ALWAYS, "mother's qualification code"),
    ("st_father_qualification", "static", "categorical", ALWAYS, "father's qualification code"),
    ("st_mother_occupation", "static", "categorical", ALWAYS, "mother's occupation code"),
    ("st_father_occupation", "static", "categorical", ALWAYS, "father's occupation code"),
    ("st_displaced", "static", "binary", ALWAYS, "displaced student"),
    ("st_scholarship_holder", "static", "binary", ALWAYS, "scholarship holder"),
    ("st_evening_attendance", "static", "binary", ALWAYS, "attendance regime flag from the source data"),
    ("st_age_at_enrollment", "static", "numeric", ALWAYS, "age at enrolment"),
    ("st_unemployment_rate", "static", "numeric", ALWAYS, "macro: unemployment rate"),
    ("st_inflation_rate", "static", "numeric", ALWAYS, "macro: inflation rate"),
    ("st_gdp", "static", "numeric", ALWAYS, "macro: GDP"),
    # ---- cumulative
    ("cum_cgpa", "cumulative", "numeric", PAST, "mean final mark over assessed units"),
    ("cum_credits_earned", "cumulative", "numeric", PAST, "distinct units passed"),
    ("cum_progress_ratio", "cumulative", "numeric", PAST, "credits earned / distinct units attempted"),
    ("cum_outstanding_failed_units", "cumulative", "numeric", PAST, "units attempted and not yet passed"),
    ("cum_resits_attempted", "cumulative", "numeric", PAST, "extra exam sittings"),
    ("cum_units_credited", "cumulative", "numeric", PAST, "units credited from prior learning"),
    # ---- current term
    ("cur_units", "current_term", "numeric", "unit list known from day 0", "units enrolled this semester"),
    ("cur_retake_units", "current_term", "numeric", "unit list known from day 0", "units this semester attempted before"),
    ("cur_seq1_mean", "current_term", "numeric", "day >= 45", "mean Seq1 mark"),
    ("cur_seq2_mean", "current_term", "numeric", "day >= 90", "mean Seq2 mark"),
    ("cur_exam_mean", "current_term", "numeric", "day >= 120", "mean Exam mark"),
    ("cur_avg", "current_term", "numeric", "assessments with day <= checkpoint", "mean so-far mark"),
    ("cur_seq1_absent", "current_term", "numeric", "day >= 45", "units absent at Seq1"),
    ("cur_seq2_absent", "current_term", "numeric", "day >= 90", "units absent at Seq2"),
    ("cur_exam_absent", "current_term", "numeric", "day >= 120", "units absent at the Exam"),
    ("cur_absent_share", "current_term", "numeric", "assessments with day <= checkpoint", "absent assessments / expected assessments so far"),
    ("cur_not_passing_share", "current_term", "numeric", "assessments with day <= checkpoint", "share of units absent or with so-far mark < 10"),
    # ---- momentum
    ("mom_current_minus_cgpa", "momentum", "numeric", "current so-far marks + completed semesters", "cur_avg - cum_cgpa"),
    ("mom_current_minus_prev_term", "momentum", "numeric", "current so-far marks + previous semester", "cur_avg - previous term mean final mark"),
    ("mom_prev_term_change", "momentum", "numeric", PAST, "previous term mean - the term before"),
    ("mom_seq2_minus_seq1", "momentum", "numeric", "day >= 90", "cur_seq2_mean - cur_seq1_mean"),
    # ---- pass-mark persistence (absolute 10/20 rule)
    ("pm_consecutive_failed_terms", "pass_mark_persistence", "numeric", PAST, "most recent run of failed terms"),
    ("pm_failed_terms_total", "pass_mark_persistence", "numeric", PAST, "failed terms so far"),
    ("pm_repeated_unit_fails", "pass_mark_persistence", "numeric", PAST, "fails of a unit beyond its first fail, summed"),
    ("pm_max_fails_same_unit", "pass_mark_persistence", "numeric", PAST, "largest number of fails of one unit"),
    # ---- own-baseline deviation
    ("dev_own_baseline_z", "own_baseline_deviation", "numeric", "current so-far marks + completed semesters", "(cur_avg - own past mean of the same so-far mark) / own sd"),
    ("dev_absent_share_change", "own_baseline_deviation", "numeric", "current so-far marks + completed semesters", "cur_absent_share - own past share of absent units"),
    # ---- recovery history
    ("rec_setbacks_past", "recovery_history", "numeric", "needs two completed semesters", "past setback terms that have a following completed term"),
    ("rec_recovery_share", "recovery_history", "numeric", "needs two completed semesters", "share of those setbacks followed by recovery"),
    ("rec_seq1_fail_recovered_share", "recovery_history", "numeric", PAST, "past units failed at Seq1 that were passed in the end"),
    # ---- non-academic
    ("na_fee_balance_ratio", "non_academic", "numeric", SEMI, "unpaid fees / fees due so far"),
    ("na_fee_days_overdue", "non_academic", "numeric", SEMI, "days since the oldest unpaid fee fell due"),
    ("na_fee_late_semesters", "non_academic", "numeric", SEMI, "semesters whose fee was not covered by its due day"),
    ("na_scholarship_late_now", "non_academic", "binary", SEMI, "scholarship holder with no disbursement yet, past the due day"),
    ("na_scholarship_late_past", "non_academic", "numeric", SEMI, "late scholarship disbursements to date"),
    ("na_sanctions_minor", "non_academic", "numeric", SEMI, "minor sanctions to date"),
    ("na_sanctions_major", "non_academic", "numeric", SEMI, "major sanctions to date"),
    ("na_sanctions_this_term", "non_academic", "numeric", SEMI, "sanctions this semester to date"),
    ("na_late_registration_now", "non_academic", "binary", SEMI, "registered late this semester"),
    ("na_late_registrations", "non_academic", "numeric", SEMI, "late registrations to date"),
    ("na_academic_warnings", "non_academic", "numeric", SEMI, "academic warnings to date (issued on results day)"),
    # ---- real fee flags (undated, hard rule 4: switchable)
    ("flag_debtor", "real_fee_flags", "binary", "UNDATED: may have been recorded after exit", "real 'Debtor' flag"),
    ("flag_tuition_up_to_date", "real_fee_flags", "binary", "UNDATED: may have been recorded after exit", "real 'Tuition fees up to date' flag"),
]
FAMILIES = list(dict.fromkeys(f[1] for f in FEATURES))


def feature_dictionary() -> pd.DataFrame:
    d = pd.DataFrame(FEATURES, columns=["name", "family", "kind", "availability_rule", "description"])
    d["layers"] = np.where(d["family"] == "non_academic", "semi", "real+semi")
    return d


def feature_columns(exclude_families=(), fee_flags: bool = True) -> list[str]:
    """Model columns, with whole families switched off (ablations) and the fee flags switchable."""
    skip = set(exclude_families) | (set() if fee_flags else {"real_fee_flags"})
    return [name for name, family, *_ in FEATURES if family not in skip]


def load_config(path=CONFIGS_DIR / "features.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _so_far(en: pd.DataFrame, day: int) -> pd.Series:
    """Weighted mean of the assessments sat by `day`; NaN if the student was absent."""
    seen = [c for c, d in ASSESSMENT_DAYS.items() if d <= day]
    total = sum(WEIGHTS[c] for c in seen)
    return sum(en[c] * WEIGHTS[c] for c in seen) / total


def _wide(t: pd.DataFrame, column: str, ids, sems, fill) -> pd.DataFrame:
    """student x semester table of one term-level column."""
    w = t.pivot(index="student_id", columns="sem_in_programme", values=column)
    return w.reindex(index=ids, columns=sems).fillna(fill) if fill is not None else \
        w.reindex(index=ids, columns=sems)


def _checkpoint_features(ds: Dataset, sem: int, day: int, ids, cfg: dict) -> pd.DataFrame:
    v = visible_data(ds, sem, day)
    ids = pd.Index(ids, name="student_id")
    f = pd.DataFrame(index=ids)
    by = lambda t: t.groupby("student_id")
    count = lambda s: s.reindex(ids).fillna(0)

    f["ck_semester"] = sem
    f["ck_position"] = list(CHECKPOINT_DAYS.values()).index(day)

    # ---- static and real fee flags
    st = v.students.set_index("student_id").reindex(ids)
    for name in [n for n, fam, *_ in FEATURES if fam == "static"]:
        f[name] = st[name[3:]]
    f["flag_debtor"], f["flag_tuition_up_to_date"] = st["debtor"], st["tuition_fees_up_to_date"]

    en = v.enrolments[v.enrolments["student_id"].isin(ids)]
    cur, past = en[en["sem_in_programme"] == sem], en[en["sem_in_programme"] < sem]

    # ---- cumulative
    tried = by(past)["unit"].nunique()
    earned = by(past[past["passed"] == 1])["unit"].nunique()
    f["cum_cgpa"] = by(past)["final_mark"].mean().reindex(ids)
    f["cum_credits_earned"] = count(earned)
    f["cum_progress_ratio"] = (count(earned) / count(tried).where(count(tried) > 0))
    f["cum_outstanding_failed_units"] = count(tried) - count(earned)
    f["cum_resits_attempted"] = count(by(past.assign(r=(past["exam_sittings"] - 1).clip(lower=0)))["r"].sum())
    f["cum_units_credited"] = count(by(v.terms)["units_credited"].sum())

    # ---- current term
    seen = [c for c, d in ASSESSMENT_DAYS.items() if d <= day]
    cur = cur.assign(so_far=_so_far(cur, day))
    f["cur_units"] = count(by(cur).size())
    known = past[["student_id", "unit"]].drop_duplicates()
    f["cur_retake_units"] = count(by(cur.merge(known, on=["student_id", "unit"])).size())
    absent_total = 0
    for c in ASSESSMENT_DAYS:
        if c in seen:
            f[f"cur_{c}_mean"] = by(cur)[c].mean().reindex(ids)
            f[f"cur_{c}_absent"] = count(by(cur.assign(a=cur[c].isna()))["a"].sum())
            absent_total = absent_total + f[f"cur_{c}_absent"]
        else:
            f[f"cur_{c}_mean"] = f[f"cur_{c}_absent"] = np.nan
    has_units = f["cur_units"].where(f["cur_units"] > 0)
    f["cur_avg"] = by(cur)["so_far"].mean().reindex(ids)
    f["cur_absent_share"] = absent_total / (has_units * len(seen))
    not_passing = by(cur.assign(b=~(cur["so_far"] >= PASS_MARK)))["b"].sum()
    f["cur_not_passing_share"] = count(not_passing) / has_units

    # ---- completed terms, one row per (student, semester)
    sems = list(range(1, sem))
    term = past.groupby(["student_id", "sem_in_programme"]).agg(
        n_units=("unit", "size"), n_passed=("passed", "sum"), mean=("final_mark", "mean")).reset_index()
    term["failed"] = (term["n_passed"] < cfg["failed_term_pass_rate"] * term["n_units"]).astype(float)
    failed = _wide(term, "failed", ids, sems, 0.0)
    units = _wide(term, "n_units", ids, sems, 0.0)
    mean = _wide(term, "mean", ids, sems, None)

    # ---- momentum
    prev = mean[sem - 1] if sem >= 2 else np.nan
    f["mom_current_minus_cgpa"] = f["cur_avg"] - f["cum_cgpa"]
    f["mom_current_minus_prev_term"] = f["cur_avg"] - prev
    f["mom_prev_term_change"] = mean[sem - 1] - mean[sem - 2] if sem >= 3 else np.nan
    f["mom_seq2_minus_seq1"] = f["cur_seq2_mean"] - f["cur_seq1_mean"]

    # ---- pass-mark persistence
    run, still = pd.Series(0.0, index=ids), pd.Series(True, index=ids)
    for j in reversed(sems):
        still &= failed[j] == 1
        run += still
    f["pm_consecutive_failed_terms"] = run
    f["pm_failed_terms_total"] = failed.sum(axis=1)
    fails = past[past["passed"] == 0].groupby(["student_id", "unit"]).size()
    f["pm_repeated_unit_fails"] = count((fails - 1).groupby("student_id").sum())
    f["pm_max_fails_same_unit"] = count(fails.groupby("student_id").max())

    # ---- own-baseline deviation: the same so-far mark, on the student's own past units
    own = by(past.assign(so_far=_so_far(past, day)))["so_far"].agg(["mean", "std"]).reindex(ids)
    sd = own["std"].fillna(0).clip(lower=cfg["baseline_sd_floor"])
    f["dev_own_baseline_z"] = (f["cur_avg"] - own["mean"]) / sd
    f["dev_absent_share_change"] = f["cur_absent_share"] - by(past)["absent_all"].mean().reindex(ids)

    # ---- recovery history
    setbacks, recovered = pd.Series(0.0, index=ids), pd.Series(0.0, index=ids)
    for j in sems[:-1]:                       # term j needs a following completed term j + 1
        earlier = mean[[s for s in sems if s < j]].mean(axis=1) if j > 1 else np.nan
        setback = (failed[j] == 1) | (mean[j] < earlier - cfg["setback_drop"])
        better = (mean[j + 1] > mean[j]) | (mean[j].isna() & mean[j + 1].notna())
        setbacks += setback
        recovered += setback & (failed[j + 1] == 0) & (units[j + 1] > 0) & better
    f["rec_setbacks_past"] = setbacks if len(sems) >= 2 else np.nan
    f["rec_recovery_share"] = (recovered / setbacks.where(setbacks > 0)) if len(sems) >= 2 else np.nan
    f["rec_seq1_fail_recovered_share"] = by(past[past["seq1"] < PASS_MARK])["passed"].mean().reindex(ids)

    # ---- non-academic (no dated events in the real layer)
    na = [n for n, fam, *_ in FEATURES if fam == "non_academic"]
    if sem in REAL_SEMESTERS:
        f[na] = np.nan
        return f[[n for n, *_ in FEATURES]]

    fee_sems = [s for s in range(1, sem + 1) if s not in REAL_SEMESTERS]
    fees = v.fees[(v.fees["sem_in_programme"] < sem) | (v.fees["due_day"] <= day)]
    due = fees.pivot_table(index="student_id", columns="sem_in_programme", values="amount_due",
                           aggfunc="sum").reindex(index=ids, columns=fee_sems).fillna(0).cumsum(axis=1)
    pay = v.payments
    paid = count(by(pay)["amount"].sum())
    f["na_fee_balance_ratio"] = ((due[sem] - paid) / due[sem].where(due[sem] > 0)).clip(lower=0)
    unpaid = due.gt(paid + 0.005, axis=0)                        # semesters not fully covered
    oldest = unpaid.idxmax(axis=1).astype(float).where(unpaid.any(axis=1))
    f["na_fee_days_overdue"] = ((sem - oldest) * cfg["semester_days"] + day - FEES_DUE_DAY).clip(lower=0).fillna(0)
    late = pd.Series(0.0, index=ids)
    for j in fee_sems:
        if j < sem or day >= FEES_DUE_DAY:
            in_time = pay[(pay["sem_in_programme"] < j)
                          | ((pay["sem_in_programme"] == j) & (pay["day"] <= FEES_DUE_DAY))]
            late += due[j] > count(by(in_time)["amount"].sum()) + 0.005
    f["na_fee_late_semesters"] = late
    disbursed = by(pay[(pay["sem_in_programme"] == sem) & (pay["source"] == "scholarship")]).size()
    f["na_scholarship_late_now"] = ((st["scholarship_holder"] == 1) & (day > FEES_DUE_DAY)
                                    & (count(disbursed) == 0)).astype(float)
    events = lambda kind, t=v.admin: count(by(t[t["event_type"] == kind]).size())
    this_term = lambda t: t[t["sem_in_programme"] == sem]
    f["na_scholarship_late_past"] = events("scholarship_late")
    f["na_sanctions_minor"] = count(by(v.discipline[v.discipline["severity"] == "minor"]).size())
    f["na_sanctions_major"] = count(by(v.discipline[v.discipline["severity"] == "major"]).size())
    f["na_sanctions_this_term"] = count(by(this_term(v.discipline)).size())
    f["na_late_registration_now"] = (events("late_registration", this_term(v.admin)) > 0).astype(float)
    f["na_late_registrations"] = events("late_registration")
    f["na_academic_warnings"] = events("academic_warning")
    return f[[n for n, *_ in FEATURES]]


def build_features(ds: Dataset, keys: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """One row per key row: student_id, sem_in_programme, checkpoint + every feature in FEATURES."""
    cfg = cfg or load_config()
    parts = []
    for (sem, checkpoint, day), k in keys.groupby(KEY_COLUMNS[1:], sort=True):
        feats = _checkpoint_features(ds, int(sem), int(day), k["student_id"].to_numpy(), cfg)
        feats.insert(0, "checkpoint", checkpoint)
        feats.insert(0, "sem_in_programme", sem)
        parts.append(feats.reset_index())
    out = pd.concat(parts, ignore_index=True)
    return keys[ID_COLUMNS].merge(out, on=ID_COLUMNS, how="left", validate="one_to_one")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ds = load_dataset()
    index = build_checkpoint_index(ds)
    features = build_features(ds, index[KEY_COLUMNS])
    dictionary = feature_dictionary()
    names = dictionary["name"].tolist()
    for layer, rows in (("real", features["sem_in_programme"] <= 2), ("semi", features["sem_in_programme"] > 2)):
        dictionary[f"missing_share_{layer}"] = features.loc[rows, names].isna().mean().round(4).values
    RESULTS_DIR.mkdir(exist_ok=True)
    features.to_csv(RESULTS_DIR / "features.csv", index=False, float_format="%.6g")
    dictionary.to_csv(RESULTS_DIR / "feature_dictionary.csv", index=False)
    log.info("features: %d rows x %d features", len(features), len(names))
    log.info("%s", dictionary.groupby("family", sort=False).size().to_string())


if __name__ == "__main__":
    main()
