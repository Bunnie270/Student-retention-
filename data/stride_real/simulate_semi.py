#!/usr/bin/env python3
"""
Semi-synthetic layer: simulate semesters 3-6 for the 4,424 real students so that every
trajectory ends in the student's REAL outcome, and add dated fees, payments, discipline
and admin events for those semesters.

THIS LAYER USES THE OUTCOME BY CONSTRUCTION. Results on semesters 3-6 are a method
demonstration, never real performance. The real layer (semesters 1-2) is read, not changed.

Exit timing (outcomes_timed.csv, exit_sem = last semester attended)
  graduated : exit_sem 6.
  censored  : exit_sem 6 with at least one unit outstanding (source: "Enrolled" = not finished
              at the normal end of the course).
  dropout   : exit_sem 1 if semester 2 shows no evaluations and no passes;
              exit_sem 2 if assessed in semester 2 but nothing passed;
              otherwise sampled over semesters 3-6 (earlier for weaker semester 1-2 records).
              Students with no curricular data (curricular_missing) are always sampled.
Exit reason
  semesters 1-2 : "dropout" (single cause; the undated real fee flags are not used).
  semesters 3-6 : "dropout_admin" (ends with an unpaid fee balance) or "dropout_academic".
forced = 1 when the real outcome contradicts the semester 1-2 record and had to be imposed:
  no curricular data; graduate with < 50% of units passed; academic dropout in semesters 3-6
  with >= 90% passed; censored with >= 95% passed.

Trajectories: marks come from an ability level estimated on semesters 1-2 plus noise.
Graduates clear every unit by semester 6 (failed units are re-taken under the same unit code);
academic dropouts decline over their last two terms; admin dropouts keep ordinary marks while
their fee balance grows. Final = 0.15*Seq1 + 0.15*Seq2 + 0.70*Exam, pass mark 10.

Discipline: incidents follow a hidden conduct rate that does NOT depend on gender (it is higher
for eventual dropouts). --discipline-bias-male multiplies the probability that a male student's
incident is recorded as a sanction (1.0 = control). true_conduct.csv is for the audit only.

Usage: python simulate_semi.py --real real_layer --out semi_layer --seed 7 [--discipline-bias-male 1.5]
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd

PASS = 10.0
W1, W2, WE = 0.15, 0.15, 0.70
FEE_DUE_DAY, RESULTS_DAY, LAST_SEM = 30, 135, 6

P = dict(  # every simulation parameter; echoed into simulation_report.json
    exit_weights_sem3_6=[0.40, 0.27, 0.20, 0.13], exit_weakness_tilt=1.0,
    p_admin_if_fee_flag=0.60, p_admin_otherwise=0.05,
    mark_sd=2.2, term_sd=0.8, p_resit=0.5, resit_gain_max=3.0,
    grad_min_ability=11.5, grad_forced_ability=12.5,
    default_ability=dict(graduated=12.5, censored=10.5, dropout=9.5),
    decline_last_term=3.5, decline_second_last=1.5,
    p_absent=dict(base=0.04, censored=0.08, acad_last=0.35, acad_second_last=0.15, admin_last=0.12),
    retakes_per_term=2, units_min=5, units_max=8,
    fee_amount=500.0, p_scholarship_late=0.15,
    p_late_registration=dict(base=0.05, fee_flag=0.25, acad_last=0.20, admin_last=0.40),
    conduct_log_mean=-2.6, conduct_log_sd=0.8, conduct_dropout_multiplier=2.0,
    p_major=0.2, p_record=0.5,
)


def split_components(rng, f):
    """Seq1, Seq2, Exam consistent with final mark f (same rule as expand_real.py)."""
    for _ in range(50):
        s1, s2 = np.clip(f + rng.normal(0, 1.8, 2), 0, 20)
        ex = (f - W1 * s1 - W2 * s2) / WE
        if 0 <= ex <= 20:
            return s1, s2, ex
    return f, f, f


def student_summary(real):
    """Per student: semester 1-2 record, units still outstanding, flags, outcome."""
    st = pd.read_csv(os.path.join(real, "students.csv"))
    en = pd.read_csv(os.path.join(real, "enrolments.csv"))
    tm = pd.read_csv(os.path.join(real, "terms.csv"))
    out = pd.read_csv(os.path.join(real, "outcomes.csv"))
    aud = pd.read_csv(os.path.join(real, "audit_attributes.csv"))
    t = tm.pivot(index="student_id", columns="sem_in_programme")
    s = pd.DataFrame(index=st.student_id)
    enrolled = t["units_enrolled"].sum(axis=1)
    s["pass_rate"] = (t["units_passed"].sum(axis=1) / enrolled.where(enrolled > 0)).reindex(s.index)
    s["ability"] = en.groupby("student_id").final_mark.mean().reindex(s.index)
    s["n_units"] = (enrolled / (t["units_enrolled"] > 0).sum(axis=1).clip(lower=1)).round() \
        .clip(P["units_min"], P["units_max"]).reindex(s.index).astype(int)
    s.loc[enrolled.reindex(s.index) == 0, "n_units"] = 6
    s["no_activity_2"] = ((t["evaluations"][2] == 0) & (t["units_passed"][2] == 0)).reindex(s.index)
    s["zero_pass_2"] = (t["units_passed"][2] == 0).reindex(s.index)
    st = st.set_index("student_id")
    s["missing"] = st["curricular_missing"] == 1
    s["fee_flag"] = (st["Debtor"] == 1) | (st["Tuition fees up to date"] == 0)
    s["scholarship"] = st["Scholarship holder"] == 1
    s["male"] = aud.set_index("student_id")["gender_male"] == 1
    s["status"] = out.set_index("student_id")["status"]
    outstanding = en[en.passed == 0].groupby("student_id").unit.apply(list)
    s["outstanding"] = [list(outstanding.get(i, [])) for i in s.index]
    return s


def assign_exits(rng, s):
    """exit_sem, exit_reason and forced for every student."""
    exit_sem = pd.Series(LAST_SEM, index=s.index)
    reason = s.status.map({"graduated": "graduation", "censored": "censored", "dropout": "dropout"})
    drop = s.status == "dropout"
    exit_sem[drop & ~s.missing & s.no_activity_2] = 1
    exit_sem[drop & ~s.missing & ~s.no_activity_2 & s.zero_pass_2] = 2
    late = drop & (s.missing | ~s.zero_pass_2)
    base = np.array(P["exit_weights_sem3_6"])
    for i in s.index[late]:
        pr = 0.5 if s.missing[i] else s.pass_rate[i]
        w = base * np.exp(-P["exit_weakness_tilt"] * (1 - pr) * np.arange(4))
        exit_sem[i] = 3 + rng.choice(4, p=w / w.sum())
        p_admin = P["p_admin_if_fee_flag"] if s.fee_flag[i] else P["p_admin_otherwise"]
        reason[i] = "dropout_admin" if rng.random() < p_admin else "dropout_academic"
    forced = s.missing.copy()
    forced |= (s.status == "graduated") & (s.pass_rate < 0.5)
    forced |= (reason == "dropout_academic") & (s.pass_rate >= 0.9)
    forced |= (s.status == "censored") & (s.pass_rate >= 0.95)
    return exit_sem, reason, forced.astype(int)


def simulate_unit(rng, mean, p_absent, must_pass):
    """One unit row (without ids). must_pass: graduates' last chance in semester 6."""
    if not must_pass and rng.random() < p_absent:
        return dict(seq1=np.nan, seq2=np.nan, exam=np.nan, final_mark=np.nan, passed=0,
                    exam_sittings=0, absent_all=1)
    f, sittings = float(np.clip(rng.normal(mean, P["mark_sd"]), 0, 20)), 1
    if f < PASS and (must_pass or rng.random() < P["p_resit"]):
        sittings = 2
        f = rng.uniform(PASS, 12.0) if must_pass else min(20.0, f + rng.uniform(0, P["resit_gain_max"]))
    f = round(f, 2)
    s1, s2, ex = split_components(rng, f)
    return dict(seq1=round(s1, 2), seq2=round(s2, 2), exam=round(ex, 2), final_mark=f,
                passed=int(f >= PASS), exam_sittings=sittings, absent_all=0)


def simulate_academics(rng, s, exit_sem, reason, forced):
    """Enrolment rows for semesters 3..exit_sem."""
    rows = []
    for i in s.index:
        k_exit, status, why = int(exit_sem[i]), s.status[i], reason[i]
        if k_exit < 3:
            continue
        ability = s.ability[i] if not math.isnan(s.ability[i]) else P["default_ability"][status]
        if status == "graduated":
            ability = P["grad_forced_ability"] if forced[i] else max(ability, P["grad_min_ability"])
        queue = list(s.outstanding[i])
        for k in range(3, k_exit + 1):
            last, stage = k == k_exit, k_exit - k
            mean, p_abs = ability + rng.normal(0, P["term_sd"]), P["p_absent"]["base"]
            if status == "censored":
                p_abs = P["p_absent"]["censored"]
            if why == "dropout_academic" and stage <= 1:
                mean -= P["decline_last_term"] if last else P["decline_second_last"]
                p_abs = P["p_absent"]["acad_last" if last else "acad_second_last"]
            if why == "dropout_admin" and last:
                p_abs = P["p_absent"]["admin_last"]
            n_retake = min(P["retakes_per_term"], len(queue))
            if status == "graduated":  # spread what is left so that everything clears by semester 6
                n_retake = max(n_retake, math.ceil(len(queue) / (LAST_SEM - k + 1)))
            units = queue[:n_retake] + [f"U{k}{j + 1:02d}" for j in range(int(s.n_units[i]))]
            queue = queue[n_retake:]
            must_pass = status == "graduated" and k == LAST_SEM
            term = [dict(student_id=i, sem_in_programme=k, unit=u,
                         **simulate_unit(rng, mean, p_abs, must_pass)) for u in units]
            if status == "censored" and k == LAST_SEM and not queue and all(r["passed"] for r in term):
                # the real outcome says "not finished": one unit stays failed
                r, f = term[-1], round(rng.uniform(5.0, 9.5), 2)
                s1, s2, ex = split_components(rng, f)
                r.update(seq1=round(s1, 2), seq2=round(s2, 2), exam=round(ex, 2), final_mark=f,
                         passed=0, exam_sittings=max(1, r["exam_sittings"]), absent_all=0)
            queue += [r["unit"] for r in term if not r["passed"]]
            rows += term
    return pd.DataFrame(rows)


def term_table(en):
    g = en.groupby(["student_id", "sem_in_programme"], sort=False)
    t = g.agg(units_enrolled=("unit", "size"), units_passed=("passed", "sum"),
              units_absent=("absent_all", "sum"), evaluations=("exam_sittings", "sum")).reset_index()
    grade = en[en.passed == 1].groupby(["student_id", "sem_in_programme"]).final_mark.mean()
    t["real_grade_of_passed"] = [round(grade.get(key, 0.0), 4)
                                 for key in zip(t.student_id, t.sem_in_programme)]
    t["units_credited"] = 0
    t["units_failed"] = t.units_enrolled - t.units_passed - t.units_absent
    return t[["student_id", "sem_in_programme", "units_enrolled", "units_credited", "units_passed",
              "units_failed", "units_absent", "evaluations", "real_grade_of_passed"]]


def simulate_fees(rng, s, exit_sem, reason):
    """Fees due on day 30 of semesters 3..exit_sem, dated payments, scholarship-late events."""
    fees, pays, events = [], [], []
    amount = P["fee_amount"]
    for i in s.index:
        k_exit, admin = int(exit_sem[i]), reason[i] == "dropout_admin"
        balance = 0.0  # unpaid amount carried from earlier semesters
        for k in range(3, k_exit + 1):
            last = k == k_exit
            fees.append(dict(student_id=i, sem_in_programme=k, due_day=FEE_DUE_DAY, amount_due=amount))
            owed = balance + amount

            def pay(day, value, source="self"):
                pays.append(dict(student_id=i, sem_in_programme=k, day=int(day),
                                 amount=round(float(value), 2), source=source))

            if s.scholarship[i] and not admin:
                day = FEE_DUE_DAY - int(rng.integers(0, 20))
                if rng.random() < P["p_scholarship_late"]:
                    day = int(rng.integers(50, 101))
                    events.append(dict(student_id=i, sem_in_programme=k, day=day,
                                       event_type="scholarship_late"))
                pay(day, owed, "scholarship")
                balance = 0.0
            elif admin and last:            # final term: pays little or nothing
                part = round(owed * rng.uniform(0.0, 0.3), 2)
                if part >= 1 and rng.random() < 0.6:
                    pay(rng.integers(20, 111), part)
                    owed -= part
                balance = owed
            elif admin and k == k_exit - 1:  # term before: partial payment, the rest is carried
                part = round(owed * rng.uniform(0.4, 0.7), 2)
                pay(rng.integers(25, 121), part)
                balance = owed - part
            else:
                u = rng.random()
                flagged = s.fee_flag[i] or admin
                if u < (0.40 if flagged else 0.85):      # in full, on time
                    pay(rng.integers(5, 31), owed)
                    balance = 0.0
                elif u < (0.70 if flagged else 1.00):    # in full, late
                    pay(rng.integers(31, 111 if flagged else 76), owed)
                    balance = 0.0
                elif u < 0.90 or last:                   # two instalments, settled by day 130
                    first = round(owed * rng.uniform(0.3, 0.6), 2)
                    pay(rng.integers(10, 46), first)
                    pay(rng.integers(60, 131), owed - first)
                    balance = 0.0
                else:                                    # part paid, the rest settled next semester
                    first = round(owed * rng.uniform(0.4, 0.7), 2)
                    pay(rng.integers(10, 91), first)
                    balance = owed - first
    return pd.DataFrame(fees), pd.DataFrame(pays), events


def simulate_admin(rng, s, exit_sem, reason, terms, events):
    """Late registration (day 1-20) and academic warnings (day 135, after a term with < 50% passed)."""
    p = P["p_late_registration"]
    for i in s.index:
        k_exit = int(exit_sem[i])
        for k in range(3, k_exit + 1):
            prob = p["fee_flag"] if s.fee_flag[i] else p["base"]
            if k == k_exit and reason[i] == "dropout_academic":
                prob = max(prob, p["acad_last"])
            if k == k_exit and reason[i] == "dropout_admin":
                prob = p["admin_last"]
            if rng.random() < prob:
                events.append(dict(student_id=i, sem_in_programme=k, day=int(rng.integers(1, 21)),
                                   event_type="late_registration"))
    warned = terms[terms.units_passed < 0.5 * terms.units_enrolled]
    events += [dict(student_id=r.student_id, sem_in_programme=int(r.sem_in_programme),
                    day=RESULTS_DAY, event_type="academic_warning") for r in warned.itertuples()]
    cols = ["student_id", "sem_in_programme", "day", "event_type"]
    return pd.DataFrame(events, columns=cols).sort_values(cols[:3]).reset_index(drop=True)


def simulate_discipline(rng, s, exit_sem, bias_male):
    """Incidents from a gender-independent conduct rate; recording may be biased against males."""
    rows, conduct = [], []
    for i in s.index:
        rate = float(np.exp(rng.normal(P["conduct_log_mean"], P["conduct_log_sd"])))
        if s.status[i] == "dropout":
            rate *= P["conduct_dropout_multiplier"]
        p_rec = min(1.0, P["p_record"] * (bias_male if s.male[i] else 1.0))
        n_true = n_rec = 0
        for k in range(3, int(exit_sem[i]) + 1):
            for _ in range(rng.poisson(rate)):
                n_true += 1
                day, major, recorded = int(rng.integers(1, 131)), rng.random() < P["p_major"], rng.random() < p_rec
                if recorded:
                    n_rec += 1
                    rows.append(dict(student_id=i, sem_in_programme=k, day=day,
                                     severity="major" if major else "minor"))
        conduct.append(dict(student_id=i, conduct_rate=round(rate, 5), incidents_true=n_true,
                            sanctions_recorded=n_rec, semesters_in_semi_layer=max(0, int(exit_sem[i]) - 2)))
    cols = ["student_id", "sem_in_programme", "day", "severity"]
    return (pd.DataFrame(rows, columns=cols).sort_values(cols[:3]).reset_index(drop=True),
            pd.DataFrame(conduct))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="real_layer")
    ap.add_argument("--out", default="semi_layer")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--discipline-bias-male", type=float, default=1.0)
    a = ap.parse_args()
    # independent random streams, so the bias option changes discipline.csv and nothing else
    r_exit, r_acad, r_fee, r_admin, r_disc = [np.random.default_rng([a.seed, j]) for j in range(5)]
    os.makedirs(a.out, exist_ok=True)

    s = student_summary(a.real)
    exit_sem, reason, forced = assign_exits(r_exit, s)
    en = simulate_academics(r_acad, s, exit_sem, reason, forced)
    tm = term_table(en)
    fees, pays, events = simulate_fees(r_fee, s, exit_sem, reason)
    admin = simulate_admin(r_admin, s, exit_sem, reason, tm, events)
    disc, conduct = simulate_discipline(r_disc, s, exit_sem, a.discipline_bias_male)
    outcomes = pd.DataFrame(dict(
        student_id=s.index, status=s.status.values, exit_sem=exit_sem.values,
        exit_reason=reason.values, forced=forced.values,
        layer=np.where(exit_sem.values <= 2, "real", "semi")))

    tables = dict(outcomes_timed=outcomes, enrolments=en, terms=tm, fees=fees, payments=pays,
                  discipline=disc, admin=admin, true_conduct=conduct)
    for name, df in tables.items():
        df.to_csv(os.path.join(a.out, f"{name}.csv"), index=False)

    # --- verification: every trajectory ends in the real outcome ---------------------------
    real_en = pd.read_csv(os.path.join(a.real, "enrolments.csv"))
    both = pd.concat([real_en, en])
    ever_passed = both.groupby(["student_id", "unit"]).passed.max()
    n_open = ever_passed[ever_passed == 0].groupby("student_id").size().reindex(s.index, fill_value=0)
    balance = (fees.groupby("student_id").amount_due.sum().reindex(s.index, fill_value=0)
               - pays.groupby("student_id").amount.sum().reindex(s.index, fill_value=0)).round(2)
    o = outcomes.set_index("student_id")
    admin_exit = o.exit_reason == "dropout_admin"
    report = dict(
        students=len(s), seed=a.seed, discipline_bias_male=a.discipline_bias_male,
        rows={name: len(df) for name, df in tables.items()},
        exit_sem_by_status={st: {int(k): int(v) for k, v in g.exit_sem.value_counts().sort_index().items()}
                            for st, g in o.groupby("status")},
        exit_reason=o.exit_reason.value_counts().to_dict(),
        forced=int(o.forced.sum()),
        forced_by_status=o.groupby("status").forced.sum().astype(int).to_dict(),
        checks=dict(
            graduates_have_no_open_units=bool((n_open[o.status == "graduated"] == 0).all()),
            censored_have_open_units=bool((n_open[o.status == "censored"] > 0).all()),
            admin_dropouts_end_unpaid=bool((balance[admin_exit] > 0).all()),
            everyone_else_ends_paid=bool((balance[~admin_exit] == 0).all()),
            no_rows_after_exit=bool((en.sem_in_programme <= en.student_id.map(o.exit_sem)).all()),
            sanction_rate_per_incident=dict(
                male=round(conduct[s.male.values].sanctions_recorded.sum()
                           / max(1, conduct[s.male.values].incidents_true.sum()), 4),
                female=round(conduct[~s.male.values].sanctions_recorded.sum()
                             / max(1, conduct[~s.male.values].incidents_true.sum()), 4))),
        parameters=P)
    json.dump(report, open(os.path.join(a.out, "simulation_report.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "parameters"}, indent=2))


if __name__ == "__main__":
    main()
