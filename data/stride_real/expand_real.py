#!/usr/bin/env python3
"""
Real layer: expand the UCI / Kaggle "Predict Students' Dropout and Academic Success"
dataset (Realinho et al., 2022; 4,424 students) into the STRIDE long format for
semesters 1-2, staying consistent with every real count and average.

Per student and semester the source gives only aggregates: units enrolled,
approved (passed), without evaluations (never assessed), number of evaluations,
and the average grade OF APPROVED UNITS (0 when none were approved). This script
creates one row per course unit such that:
  * the number of passed units equals the real 'approved' count,
  * passed units' final marks (>=10) average exactly to the real grade,
  * failed units get marks below 10 (the source records no failing marks),
  * units 'without evaluations' are absent for all assessments,
  * extra evaluations beyond one per assessed unit are recorded as resit sittings,
  * each final mark splits into Seq1 / Seq2 / Exam with
    final = 0.15*Seq1 + 0.15*Seq2 + 0.70*Exam.
Only course-level detail is generated; nothing is simulated beyond semester 2,
and outcome labels are never used, so this layer adds no label information.

Usage: python expand_real.py --src student_data.csv --out real_layer --seed 7
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

PASS = 10.0
W1, W2, WE = 0.15, 0.15, 0.70
AUDIT_COLS = {"Gender": "gender_male", "Nacionality": "nationality_code",
              "International": "international", "Educational special needs": "special_needs",
              "Marital status": "marital_status_code"}


def passed_marks(rng, n, mean):
    """n marks in [10, 20] whose average is exactly `mean` (to 1e-9)."""
    if n == 0:
        return np.array([])
    x = mean + rng.normal(0, 1.6, n)
    for _ in range(200):
        x = np.clip(x + (mean - x.mean()), PASS, 20.0)
        if abs(x.mean() - mean) < 1e-9:
            break
    return x


def split_components(rng, f):
    """Seq1, Seq2, Exam consistent with final mark f (exact)."""
    for _ in range(50):
        s1, s2 = np.clip(f + rng.normal(0, 1.8, 2), 0, 20)
        ex = (f - W1 * s1 - W2 * s2) / WE
        if 0 <= ex <= 20:
            return s1, s2, ex
    return f, f, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="real_layer")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    d = pd.read_csv(a.src, sep=";")
    d.insert(0, "student_id", [f"R{i:05d}" for i in range(len(d))])
    os.makedirs(a.out, exist_ok=True)

    # --- static + audit + outcomes -----------------------------------------------------
    sem_cols = [c for c in d.columns if c.startswith("Curricular units")]
    keep = [c for c in d.columns if c not in sem_cols + list(AUDIT_COLS) + ["Output"]]
    st = d[keep].copy()
    st["curricular_missing"] = ((d["Curricular units 1st sem (enrolled)"] == 0)
                                & (d["Curricular units 2nd sem (enrolled)"] == 0)).astype(int)
    st.to_csv(os.path.join(a.out, "students.csv"), index=False)
    d[["student_id"] + list(AUDIT_COLS)].rename(columns=AUDIT_COLS).to_csv(
        os.path.join(a.out, "audit_attributes.csv"), index=False)
    d[["student_id", "Output"]].rename(columns={"Output": "outcome"}).assign(
        status=lambda x: x.outcome.map({"Dropout": "dropout", "Graduate": "graduated",
                                        "Enrolled": "censored"})
    ).to_csv(os.path.join(a.out, "outcomes.csv"), index=False)

    # --- course-level rows for semesters 1-2 ------------------------------------------
    rows, terms, fixes = [], [], {"woe_clipped": 0}
    for _, r in d.iterrows():
        for k, tag in ((1, "1st"), (2, "2nd")):
            g = lambda f: r[f"Curricular units {tag} sem ({f})"]
            enr, app, woe, ev, cred, grade = (int(g("enrolled")), int(g("approved")),
                                              int(g("without evaluations")), int(g("evaluations")),
                                              int(g("credited")), float(g("grade")))
            if app + woe > enr:
                woe, fixes["woe_clipped"] = enr - app, fixes["woe_clipped"] + 1
            fail = enr - app - woe
            terms.append(dict(student_id=r.student_id, sem_in_programme=k, units_enrolled=enr,
                              units_credited=cred, units_passed=app, units_failed=fail,
                              units_absent=woe, evaluations=ev, real_grade_of_passed=grade))
            marks = list(passed_marks(rng, app, grade)) + \
                list(np.clip(rng.normal(7.0, 1.8, fail), 0, PASS - 0.25))
            assessed = app + fail
            extra = max(0, ev - assessed)      # extra sittings (resits within the semester)
            sittings = np.ones(assessed, int)
            if assessed and extra:
                # resits go mostly to units that were failed or passed close to 10
                w = np.array([3.0 if m < 11 else 1.0 for m in marks])
                for idx in rng.choice(assessed, size=extra, p=w / w.sum()):
                    sittings[idx] += 1
            order = rng.permutation(assessed) if assessed else []
            for j, i in enumerate(order):
                f = float(marks[i])
                s1, s2, ex = split_components(rng, f)
                rows.append(dict(student_id=r.student_id, sem_in_programme=k,
                                 unit=f"U{k}{j + 1:02d}", seq1=round(s1, 2), seq2=round(s2, 2),
                                 exam=round(ex, 2), final_mark=round(f, 2),
                                 passed=int(i < app), exam_sittings=int(sittings[i]),
                                 absent_all=0))
            for j in range(woe):
                rows.append(dict(student_id=r.student_id, sem_in_programme=k,
                                 unit=f"U{k}{assessed + j + 1:02d}", seq1=np.nan, seq2=np.nan,
                                 exam=np.nan, final_mark=np.nan, passed=0, exam_sittings=0,
                                 absent_all=1))
    en, tm = pd.DataFrame(rows), pd.DataFrame(terms)
    en.to_csv(os.path.join(a.out, "enrolments.csv"), index=False)
    tm.to_csv(os.path.join(a.out, "terms.csv"), index=False)

    # --- verification against the source ----------------------------------------------
    chk = en[en.passed == 1].groupby(["student_id", "sem_in_programme"]).final_mark.mean()
    m = tm.set_index(["student_id", "sem_in_programme"]).join(chk.rename("gen"))
    m = m[m.units_passed > 0]
    report = dict(students=len(d), enrolment_rows=len(en), **fixes,
                  max_abs_grade_error=float((m.gen - m.real_grade_of_passed).abs().max()),
                  passed_count_matches=bool(
                      (en.groupby(["student_id", "sem_in_programme"]).passed.sum()
                       .reindex(tm.set_index(["student_id", "sem_in_programme"]).index,
                                fill_value=0).values == tm.units_passed.values).all()),
                  seed=a.seed)
    json.dump(report, open(os.path.join(a.out, "verification.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
