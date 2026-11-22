"""What a checkpoint is allowed to see (hard rule 1).

`visible_data(ds, sem, day)` is the ONLY sanctioned way for feature code to read the data.
A checkpoint on day d of semester k sees:
  * every enrolment row of semesters < k, with all columns;
  * the units of semester k, with seq1 / seq2 / exam only once their assessment day <= d;
    final_mark, passed, exam_sittings and absent_all of semester k are hidden (results day 135);
  * term aggregates of semesters < k only;
  * the fee schedule up to semester k (amounts and due dates are known in advance);
  * payments, sanctions and admin events of earlier semesters, and of semester k dated <= d;
  * static student attributes, without `curricular_missing` (it is derived from semesters 1-2).
It never sees outcomes, audit attributes or true conduct (hard rule 2).

A mark that is NaN in a visible assessment means "expected but absent".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stride.data.loaders import EXAM_DAY, SEQ1_DAY, SEQ2_DAY, Dataset

ASSESSMENT_DAYS = {"seq1": SEQ1_DAY, "seq2": SEQ2_DAY, "exam": EXAM_DAY}
RESULT_COLUMNS = ["final_mark", "passed", "exam_sittings", "absent_all"]   # visible after day 135
HIDDEN_STUDENT_COLUMNS = ["curricular_missing"]
DATED_TABLES = ["payments", "discipline", "admin"]
KEY_COLUMNS = ["student_id", "sem_in_programme", "checkpoint", "day"]


@dataclass(frozen=True)
class VisibleData:
    sem: int
    day: int
    students: pd.DataFrame
    enrolments: pd.DataFrame
    terms: pd.DataFrame
    fees: pd.DataFrame
    payments: pd.DataFrame
    discipline: pd.DataFrame
    admin: pd.DataFrame


def visible_data(ds: Dataset, sem: int, day: int) -> VisibleData:
    en = ds.enrolments[ds.enrolments["sem_in_programme"] <= sem].copy()
    current = en["sem_in_programme"] == sem
    en[RESULT_COLUMNS] = en[RESULT_COLUMNS].astype("float64")
    en.loc[current, RESULT_COLUMNS] = np.nan
    for column, assessment_day in ASSESSMENT_DAYS.items():
        if assessment_day > day:
            en.loc[current, column] = np.nan

    def dated(t: pd.DataFrame) -> pd.DataFrame:
        k = t["sem_in_programme"]
        return t[(k < sem) | ((k == sem) & (t["day"] <= day))].copy()

    return VisibleData(
        sem=sem, day=day,
        students=ds.students.drop(columns=HIDDEN_STUDENT_COLUMNS),
        enrolments=en,
        terms=ds.terms[ds.terms["sem_in_programme"] < sem].copy(),
        fees=ds.fees[ds.fees["sem_in_programme"] <= sem].copy(),
        **{name: dated(getattr(ds, name)) for name in DATED_TABLES},
    )
