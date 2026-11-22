"""T4 leakage tests: written before any feature code.

They pass for features built through `visible_data`, and every deliberately leaky feature
below makes the checker fail. T5 re-uses `check_no_leakage` on the real feature builder.
"""
import dataclasses
import functools

import numpy as np
import pandas as pd
import pytest

from stride.data import checkpoints as C
from stride.data.loaders import AUDIT_COLUMNS, TABLES
from stride.features import leakage as K
from stride.features.visibility import DATED_TABLES, KEY_COLUMNS, visible_data

IDS = K.ID_COLUMNS
CHECKPOINTS = [(k, name, day) for k in range(1, 7) for name, day in C.CHECKPOINT_DAYS.items()]


@pytest.fixture(scope="module")
def index(ds):
    return C.build_checkpoint_index(ds)


# --------------------------------------------------------------------------- example builders
def per_checkpoint(fn):
    """Turn  fn(ds, sem, day, keys) -> features  into a builder over all checkpoints."""
    @functools.wraps(fn)
    def build(ds, keys):
        parts = [fn(ds, int(sem), int(day), k)
                 for (sem, _, day), k in keys.groupby(KEY_COLUMNS[1:], sort=False)]
        return pd.concat(parts, ignore_index=True)
    return build


def attach(keys, **series):
    out = keys[IDS].copy()
    for name, s in series.items():
        out[name] = out["student_id"].map(s)
    return out


@per_checkpoint
def clean_builder(ds, sem, day, keys):
    """Uses only `visible_data`: must pass."""
    v = visible_data(ds, sem, day)
    cur = v.enrolments[v.enrolments["sem_in_programme"] == sem]
    past = v.enrolments[v.enrolments["sem_in_programme"] < sem]
    g = cur.groupby("student_id")
    return attach(
        keys,
        units_current=g.size(),
        seq1_mean=g["seq1"].mean(), seq2_mean=g["seq2"].mean(), exam_mean=g["exam"].mean(),
        past_final_mean=past.groupby("student_id")["final_mark"].mean(),
        past_units_passed=v.terms.groupby("student_id")["units_passed"].sum(),
        paid_to_date=v.payments.groupby("student_id")["amount"].sum(),
        sanctions_to_date=v.discipline.groupby("student_id").size(),
        warnings_to_date=v.admin[v.admin["event_type"] == "academic_warning"]
        .groupby("student_id").size(),
        debtor=v.students.set_index("student_id")["debtor"],
    )


def current(ds, sem):
    return ds.enrolments[ds.enrolments["sem_in_programme"] == sem]


@per_checkpoint
def leak_final_mark(ds, sem, day, keys):          # results come on day 135
    return attach(keys, final_mean=current(ds, sem).groupby("student_id")["final_mark"].mean())


@per_checkpoint
def leak_passed_count(ds, sem, day, keys):
    return attach(keys, n_passed=current(ds, sem).groupby("student_id")["passed"].sum())


@per_checkpoint
def leak_exam_before_exam(ds, sem, day, keys):    # exam mark at seq1 / seq2 checkpoints
    return attach(keys, exam_mean=current(ds, sem).groupby("student_id")["exam"].mean())


@per_checkpoint
def leak_term_aggregate(ds, sem, day, keys):      # terms row of the current semester
    t = ds.terms[ds.terms["sem_in_programme"] == sem]
    return attach(keys, units_failed_now=t.set_index("student_id")["units_failed"])


@per_checkpoint
def leak_late_payment(ds, sem, day, keys):        # whole-semester payments, ignoring the date
    p = ds.payments[ds.payments["sem_in_programme"] == sem]
    return attach(keys, paid_this_sem=p.groupby("student_id")["amount"].sum())


@per_checkpoint
def leak_current_warning(ds, sem, day, keys):     # warning issued on day 135 of this semester
    a = ds.admin[(ds.admin["sem_in_programme"] == sem) & (ds.admin["event_type"] == "academic_warning")]
    return attach(keys, warned_now=a.groupby("student_id").size())


@per_checkpoint
def leak_future_semesters(ds, sem, day, keys):    # existence of later rows encodes survival
    return attach(keys, semesters_on_file=ds.terms.groupby("student_id").size())


@per_checkpoint
def leak_exit_semester(ds, sem, day, keys):
    return attach(keys, last_sem=ds.outcomes.set_index("student_id")["exit_sem"])


@per_checkpoint
def leak_audit_renamed(ds, sem, day, keys):       # audit attribute under an innocent name
    return attach(keys, group_a=ds.audit.set_index("student_id")["gender_male"])


@per_checkpoint
def leak_curricular_missing(ds, sem, day, keys):  # derived from semesters 1-2
    return attach(keys, no_record=ds.students.set_index("student_id")["curricular_missing"])


@per_checkpoint
def leak_audit_named(ds, sem, day, keys):         # caught by name even though it is constant
    return keys[IDS].assign(gender_male=0)


LEAKY = [leak_final_mark, leak_passed_count, leak_exam_before_exam, leak_term_aggregate,
         leak_late_payment, leak_current_warning, leak_future_semesters, leak_exit_semester,
         leak_audit_renamed, leak_curricular_missing, leak_audit_named]


# --------------------------------------------------------------------------- the tests
def test_clean_builder_passes(ds, index):
    K.check_no_leakage(clean_builder, ds, index, n_students=300)


@pytest.mark.parametrize("builder", LEAKY, ids=lambda f: f.__name__)
def test_leaky_feature_is_caught(ds, index, builder):
    with pytest.raises(K.LeakageError):
        K.check_no_leakage(builder, ds, index, n_students=300)


def test_leak_report_names_column_and_checkpoint(ds, index):
    with pytest.raises(K.LeakageError) as err:
        K.check_no_leakage(leak_exam_before_exam, ds, index, n_students=300)
    msg = str(err.value)
    assert "exam_mean" in msg and "seq1 (day 45)" in msg and "seq2 (day 90)" in msg
    assert "exam (day 120)" not in msg          # the exam mark is allowed at the exam checkpoint


@pytest.mark.parametrize("sem,name,day", CHECKPOINTS)
def test_visible_view_ignores_corrupted_future(ds, sem, name, day):
    """`visible_data` returns the same tables whether or not the hidden data is garbage."""
    sub = K.subset_students(ds, ds.students["student_id"].iloc[::10])
    clean, dirty = visible_data(sub, sem, day), visible_data(K.corrupt_future(sub, sem, day), sem, day)
    for table in ["students", "enrolments", "terms", "fees"] + DATED_TABLES:
        a, b = getattr(clean, table), getattr(dirty, table)
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


@pytest.mark.parametrize("sem,name,day", CHECKPOINTS)
def test_visible_view_rules(ds, sem, name, day):
    v = visible_data(ds, sem, day)
    en = v.enrolments
    cur = en[en["sem_in_programme"] == sem]
    assert en["sem_in_programme"].max() <= sem and (v.terms["sem_in_programme"] < sem).all()
    assert cur[K.RESULT_COLUMNS].isna().all().all()                 # no final mark / passed
    for column, assessment_day in C.CHECKPOINT_DAYS.items():
        if assessment_day > day:
            assert cur[column].isna().all()                          # no exam at seq1 / seq2
        else:
            assert cur[column].notna().any()
    for table in DATED_TABLES:
        t = getattr(v, table)
        k = t["sem_in_programme"]
        assert ((k < sem) | ((k == sem) & (t["day"] <= day))).all()
    assert not (v.admin[v.admin["sem_in_programme"] == sem]["event_type"] == "academic_warning").any()


def test_visible_view_has_no_outcome_or_audit(ds):
    v = visible_data(ds, 3, 90)
    fields = {f.name for f in dataclasses.fields(v)}
    assert not fields & {"outcomes", "audit", "true_conduct"}
    columns = set().union(*[set(getattr(v, f).columns) for f in fields - {"sem", "day"}])
    assert not columns & (set(AUDIT_COLUMNS) | {"exit_sem", "exit_reason", "status", "forced",
                                                "curricular_missing", "conduct_rate"})


def test_forbidden_names_cover_audit_and_labels():
    for name in AUDIT_COLUMNS + ["exit_sem", "status", "forced", "y_dropout", "event",
                                 "curricular_missing", "conduct_rate"]:
        with pytest.raises(K.LeakageError):
            K.check_feature_names(["student_id", "seq1_mean", name])
    K.check_feature_names(["student_id", "sem_in_programme", "checkpoint", "seq1_mean", "debtor"])


def test_corruption_leaves_visible_past_untouched_and_changes_the_rest(ds):
    sub = K.subset_students(ds, ds.students["student_id"].iloc[::10])
    bad = K.corrupt_future(sub, 3, 90)
    past = lambda t: t[t["sem_in_programme"] < 3].reset_index(drop=True)
    pd.testing.assert_frame_equal(past(sub.enrolments), past(bad.enrolments))
    pd.testing.assert_frame_equal(past(sub.terms), past(bad.terms))
    assert not sub.outcomes["exit_sem"].equals(bad.outcomes["exit_sem"])
    assert not sub.audit["gender_male"].equals(bad.audit["gender_male"])
    assert len(bad.enrolments) < len(sub.enrolments)                 # later semesters removed
    assert {name: str(getattr(bad, name).dtypes.to_dict()) for name in TABLES} == \
           {name: str(getattr(sub, name).dtypes.to_dict()) for name in TABLES}
    assert np.isfinite(bad.enrolments.loc[bad.enrolments["sem_in_programme"] == 3, "exam"]).all()
