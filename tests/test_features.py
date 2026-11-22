"""T5: the real feature builder passes the T4 leakage checker and matches hand computations."""
import numpy as np
import pandas as pd
import pytest

from stride.data import checkpoints as C
from stride.features import build as B
from stride.features import leakage as K
from stride.features.visibility import KEY_COLUMNS

NAMES = [f[0] for f in B.FEATURES]


@pytest.fixture(scope="module")
def index(ds):
    return C.build_checkpoint_index(ds)


@pytest.fixture(scope="module")
def feats(ds, index):
    return B.build_features(ds, index[KEY_COLUMNS]).merge(
        index[["student_id", "sem_in_programme", "checkpoint", "exit_sem", "event"]])


def at(feats, sem, checkpoint):
    return feats[(feats["sem_in_programme"] == sem) & (feats["checkpoint"] == checkpoint)] \
        .set_index("student_id")


def test_no_leakage(ds, index):
    """The T4 check on the real builder: the T5 'done when'."""
    K.check_no_leakage(B.build_features, ds, index, n_students=300)


def test_shape_and_dictionary(index, feats):
    assert len(feats) == len(index)
    assert not feats.duplicated(["student_id", "sem_in_programme", "checkpoint"]).any()
    d = B.feature_dictionary()
    assert d["name"].tolist() == NAMES and d["name"].is_unique
    assert set(NAMES) <= set(feats.columns)
    assert d[["family", "kind", "availability_rule", "description"]].notna().all().all()
    assert set(d["family"]) == {"checkpoint", "static", "cumulative", "current_term", "momentum",
                                "pass_mark_persistence", "own_baseline_deviation",
                                "recovery_history", "non_academic", "real_fee_flags"}
    K.check_feature_names(NAMES)
    assert all(pd.api.types.is_numeric_dtype(feats[n]) for n in NAMES)


def test_switchable_groups():
    assert set(NAMES) - set(B.feature_columns(fee_flags=False)) == {"flag_debtor", "flag_tuition_up_to_date"}
    no_mom = B.feature_columns(exclude_families=["momentum", "non_academic"])
    assert not [n for n in no_mom if n.startswith(("mom_", "na_"))]
    assert B.feature_columns() == NAMES


def test_assessments_appear_only_after_their_day(feats):
    for sem in range(1, 7):
        s1, s2, ex = at(feats, sem, "seq1"), at(feats, sem, "seq2"), at(feats, sem, "exam")
        assert s1[["cur_seq2_mean", "cur_exam_mean", "cur_seq2_absent", "cur_exam_absent",
                   "mom_seq2_minus_seq1"]].isna().all().all()
        assert s2[["cur_exam_mean", "cur_exam_absent"]].isna().all().all()
        assert s2["cur_seq2_mean"].notna().any() and ex["cur_exam_mean"].notna().any()
        # Seq1 results do not change once they are in
        pd.testing.assert_series_equal(s1["cur_seq1_mean"], ex["cur_seq1_mean"])


def test_first_semester_has_no_history(feats):
    f = at(feats, 1, "exam")
    assert f[["cum_cgpa", "cum_progress_ratio", "mom_current_minus_cgpa", "dev_own_baseline_z",
              "rec_recovery_share", "rec_setbacks_past"]].isna().all().all()
    assert (f[["cum_credits_earned", "cum_outstanding_failed_units", "pm_consecutive_failed_terms",
               "pm_failed_terms_total"]] == 0).all().all()


def test_non_academic_only_in_semi_layer(feats):
    na = [n for n in NAMES if n.startswith("na_")]
    assert feats.loc[feats["sem_in_programme"] <= 2, na].isna().all().all()
    assert feats.loc[feats["sem_in_programme"] >= 3, na].notna().all().all()


def test_cumulative_matches_hand_computation(ds, feats):
    f = at(feats, 3, "seq1")
    past = ds.enrolments[ds.enrolments["sem_in_programme"] <= 2]
    past = past[past["student_id"].isin(f.index)]
    g = past.groupby("student_id")
    cgpa = g["final_mark"].mean().reindex(f.index)
    np.testing.assert_allclose(f["cum_cgpa"], cgpa, equal_nan=True)
    tried, earned = g.size().reindex(f.index).fillna(0), g["passed"].sum().reindex(f.index).fillna(0)
    assert (f["cum_credits_earned"] == earned).all()
    assert (f["cum_outstanding_failed_units"] == tried - earned).all()
    np.testing.assert_allclose(f["cum_progress_ratio"], (earned / tried.where(tried > 0)), equal_nan=True)


def test_current_average_uses_the_published_weights(ds, feats):
    sid = at(feats, 4, "exam")["cur_avg"].dropna().index[0]
    rows = ds.enrolments[(ds.enrolments["student_id"] == sid) & (ds.enrolments["sem_in_programme"] == 4)]
    rows = rows.dropna(subset=["seq1"])
    full = (0.15 * rows["seq1"] + 0.15 * rows["seq2"] + 0.70 * rows["exam"]).mean()
    assert at(feats, 4, "exam").loc[sid, "cur_avg"] == pytest.approx(full)
    assert at(feats, 4, "seq1").loc[sid, "cur_avg"] == pytest.approx(rows["seq1"].mean())
    assert at(feats, 4, "seq2").loc[sid, "cur_avg"] == pytest.approx(((rows["seq1"] + rows["seq2"]) / 2).mean())
    # at the exam checkpoint the so-far mark equals the (not yet published) final mark
    assert full == pytest.approx(rows["final_mark"].mean(), abs=0.02)


def test_consecutive_failed_terms_matches_loop(ds, feats):
    f = at(feats, 6, "seq1")
    terms = ds.terms.set_index(["student_id", "sem_in_programme"])
    for sid in f.index[:150]:
        run = 0
        for sem in range(5, 0, -1):
            t = terms.loc[(sid, sem)]
            if t["units_enrolled"] > 0 and t["units_passed"] < 0.5 * t["units_enrolled"]:
                run += 1
            else:
                break
        assert f.loc[sid, "pm_consecutive_failed_terms"] == run


def test_recovery_share_bounds(feats):
    f = feats[feats["sem_in_programme"] >= 3]
    assert f["rec_recovery_share"].dropna().between(0, 1).all()
    assert (f["rec_recovery_share"].notna() == (f["rec_setbacks_past"] > 0)).all()
    assert f["rec_seq1_fail_recovered_share"].dropna().between(0, 1).all()


def test_fee_features(ds, feats):
    f = feats[feats["sem_in_programme"] >= 3]
    assert f["na_fee_balance_ratio"].between(0, 1).all() and (f["na_fee_days_overdue"] >= 0).all()
    assert ((f["na_fee_balance_ratio"] > 0) == (f["na_fee_days_overdue"] > 0)).all()
    # admin dropouts end their last semester owing fees; graduates end it paid up
    last = f[(f["checkpoint"] == "exam") & (f["sem_in_programme"] == f["exit_sem"])]
    assert (last.loc[last["event"] == "dropout_admin", "na_fee_balance_ratio"] > 0).all()
    assert (last.loc[last["event"] == "graduation", "na_fee_balance_ratio"] == 0).mean() > 0.9


def test_fee_balance_matches_hand_computation(ds, feats):
    sem, day = 5, 90
    f = at(feats, sem, "seq2")
    due = ds.fees[ds.fees["sem_in_programme"] <= sem].groupby("student_id")["amount_due"].sum()
    p = ds.payments
    paid = p[(p["sem_in_programme"] < sem) | ((p["sem_in_programme"] == sem) & (p["day"] <= day))] \
        .groupby("student_id")["amount"].sum()
    due, paid = due.reindex(f.index), paid.reindex(f.index).fillna(0)
    np.testing.assert_allclose(f["na_fee_balance_ratio"], ((due - paid) / due).clip(lower=0), atol=1e-9)


def test_discipline_and_warning_counts(ds, feats):
    f = at(feats, 6, "exam")
    d = ds.discipline[(ds.discipline["sem_in_programme"] < 6)
                      | ((ds.discipline["sem_in_programme"] == 6) & (ds.discipline["day"] <= 120))]
    n = d.groupby("student_id").size().reindex(f.index).fillna(0)
    assert (f["na_sanctions_minor"] + f["na_sanctions_major"] == n).all()
    w = ds.admin[(ds.admin["event_type"] == "academic_warning") & (ds.admin["sem_in_programme"] < 6)]
    assert (f["na_academic_warnings"] == w.groupby("student_id").size().reindex(f.index).fillna(0)).all()


def test_real_fee_flags_are_the_raw_flags(ds, feats):
    f = at(feats, 1, "seq1")
    s = ds.students.set_index("student_id").reindex(f.index)
    assert (f["flag_debtor"] == s["debtor"]).all()
    assert (f["flag_tuition_up_to_date"] == s["tuition_fees_up_to_date"]).all()
