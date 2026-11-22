"""Leakage checker (T4, hard rules 1 and 2).

Idea: a feature computed at a checkpoint must not change when everything that checkpoint is
not allowed to see is replaced by garbage. `check_no_leakage` therefore, for every checkpoint
(semester k, day d):
  1. builds a corrupted copy of the dataset with `corrupt_future(ds, k, d)`;
  2. recomputes the features of that checkpoint on the corrupted copy;
  3. raises `LeakageError` naming every feature column whose values changed.
It also rejects feature columns named after audit attributes, outcomes or labels.

A feature builder is any function  build(ds, keys) -> DataFrame  where `keys` has the columns
KEY_COLUMNS (student_id, sem_in_programme, checkpoint, day) and the result has one row per key
row, the first three key columns, and the feature columns. Labels are never passed to a builder.
"""
from __future__ import annotations

import dataclasses
from typing import Callable

import numpy as np
import pandas as pd

from stride.data.loaders import AUDIT_COLUMNS, CONDUCT_DTYPES, OUTCOME_DTYPES, TABLES, Dataset
from stride.features.visibility import ASSESSMENT_DAYS, DATED_TABLES, KEY_COLUMNS, RESULT_COLUMNS

ID_COLUMNS = KEY_COLUMNS[:3]
FORBIDDEN_NAMES = (set(AUDIT_COLUMNS) | (set(OUTCOME_DTYPES) | set(CONDUCT_DTYPES)) - {"student_id"}
                   | {"curricular_missing", "final_cgpa", "event", "event_code", "event_h",
                      "y_dropout", "y_dropout_h", "observed_h", "outcome", "fold", "is_holdout"})
NON_KEY = ["student_id", "sem_in_programme", "unit", "day", "due_day", "layer"]


class LeakageError(AssertionError):
    pass


def subset_students(ds: Dataset, student_ids) -> Dataset:
    ids = set(student_ids)
    return dataclasses.replace(ds, **{
        name: getattr(ds, name)[getattr(ds, name)["student_id"].isin(ids)].reset_index(drop=True)
        for name in TABLES})


def _garbage(rng, column: pd.Series) -> np.ndarray:
    """Random replacement values for one column, same dtype family, never NaN."""
    n = len(column)
    if pd.api.types.is_float_dtype(column):
        return rng.uniform(0, 20, n).round(2)
    if pd.api.types.is_integer_dtype(column):
        return rng.integers(0, 7, n)
    return rng.permutation(column.to_numpy())


def _scramble(rng, t: pd.DataFrame, future: pd.Series, dropped: set) -> pd.DataFrame:
    """Future rows: removed for the `dropped` students, replaced by garbage for the others."""
    t = t[~(future & t["student_id"].isin(dropped))].copy()
    future = future.reindex(t.index)
    for c in [c for c in t.columns if c not in NON_KEY]:
        dtype = t[c].dtype
        values = t[c].astype("object")
        values[future] = _garbage(rng, t.loc[future, c])
        t[c] = values.astype(dtype)
    return t.reset_index(drop=True)


def corrupt_future(ds: Dataset, sem: int, day: int, seed: int = 0) -> Dataset:
    """A copy of `ds` in which everything invisible on day `day` of semester `sem` is garbage.

    Later semesters disappear entirely for a random half of the students (so that the mere
    existence of later rows cannot be used), and outcomes / audit / conduct rows are permuted
    across students.
    """
    rng = np.random.default_rng([seed, sem, day])
    ids = ds.students["student_id"].to_numpy()
    dropped = set(rng.choice(ids, size=len(ids) // 2, replace=False))

    en = _scramble(rng, ds.enrolments, ds.enrolments["sem_in_programme"] > sem, dropped)
    current = en["sem_in_programme"] == sem
    hidden = RESULT_COLUMNS + [c for c, d in ASSESSMENT_DAYS.items() if d > day]
    for c in hidden:
        dtype = en[c].dtype
        values = en[c].astype("object")
        values[current] = _garbage(rng, en.loc[current, c])
        en[c] = values.astype(dtype)

    # term aggregates of the current semester exist but are hidden; later ones may vanish
    terms = _scramble(rng, ds.terms, ds.terms["sem_in_programme"] > sem, dropped)
    terms = _scramble(rng, terms, terms["sem_in_programme"] == sem, set())
    fees = _scramble(rng, ds.fees, ds.fees["sem_in_programme"] > sem, dropped)
    dated = {}
    for name in DATED_TABLES:
        t = getattr(ds, name)
        k = t["sem_in_programme"]
        dated[name] = _scramble(rng, t, (k > sem) | ((k == sem) & (t["day"] > day)), dropped)

    def permuted(t: pd.DataFrame) -> pd.DataFrame:
        out = t.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
        out["student_id"] = t["student_id"].reset_index(drop=True)
        return out

    students = ds.students.copy()
    students["curricular_missing"] = rng.integers(0, 2, len(students)).astype("int8")
    return dataclasses.replace(ds, students=students, enrolments=en, terms=terms, fees=fees, **dated,
                               outcomes=permuted(ds.outcomes), audit=permuted(ds.audit),
                               true_conduct=permuted(ds.true_conduct))


def changed_columns(a: pd.DataFrame, b: pd.DataFrame, id_columns=ID_COLUMNS) -> list[str]:
    """Feature columns that differ between two feature tables (NaN equals NaN)."""
    if set(a.columns) != set(b.columns):
        return sorted(set(a.columns) ^ set(b.columns))
    a = a.sort_values(id_columns).reset_index(drop=True)
    b = b.sort_values(id_columns).reset_index(drop=True)[a.columns]
    if len(a) != len(b) or not a[id_columns].equals(b[id_columns]):
        return ["<rows differ>"]
    changed = []
    for c in a.columns.difference(id_columns):
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            same = np.isclose(x.astype("float64"), y.astype("float64"), rtol=1e-9, atol=1e-9,
                              equal_nan=True)
        else:
            same = (x.astype("object") == y.astype("object")) | (x.isna() & y.isna())
        if not np.all(same):
            changed.append(c)
    return changed


def check_feature_names(columns) -> None:
    bad = sorted(set(columns) & FORBIDDEN_NAMES)
    if bad:
        raise LeakageError(f"forbidden columns in the feature matrix: {bad}")


def check_no_leakage(build: Callable[[Dataset, pd.DataFrame], pd.DataFrame], ds: Dataset,
                     index: pd.DataFrame, n_students: int | None = 300, seed: int = 0) -> None:
    """Raise LeakageError if `build` uses data a checkpoint may not see. See module docstring."""
    ids = np.sort(index["student_id"].unique())
    if n_students is not None and n_students < len(ids):
        ids = np.random.default_rng(seed).choice(ids, size=n_students, replace=False)
    sub = subset_students(ds, ids)
    keys = index.loc[index["student_id"].isin(set(ids)), KEY_COLUMNS].reset_index(drop=True)
    base = build(sub, keys)
    check_feature_names(base.columns)
    if len(base) != len(keys) or base.duplicated(ID_COLUMNS).any():
        raise LeakageError("builder must return exactly one row per key row")

    problems = []
    for (sem, checkpoint, day), k in keys.groupby(KEY_COLUMNS[1:], sort=True):
        again = build(corrupt_future(sub, int(sem), int(day), seed), k.reset_index(drop=True))
        here = base.merge(k[ID_COLUMNS], on=ID_COLUMNS)
        changed = changed_columns(here, again)
        if changed:
            problems.append(f"semester {sem} {checkpoint} (day {day}): {changed}")
    if problems:
        raise LeakageError("features depend on data the checkpoint cannot see:\n  "
                           + "\n  ".join(problems))
