"""T3: risk sets, labels reconciled with outcomes, and student-level splits."""
import pytest

from stride.data import checkpoints as C


@pytest.fixture(scope="module")
def index(ds):
    return C.build_checkpoint_index(ds, horizon=2)


@pytest.fixture(scope="module")
def splits(ds):
    cfg = C.load_config()
    return C.make_splits(C.student_table(ds), cfg["seed"], cfg["holdout_fraction"], cfg["n_folds"])


def test_risk_set_is_semesters_up_to_exit(ds, index):
    assert not index.duplicated(["student_id", "sem_in_programme", "checkpoint"]).any()
    n_sem = index.groupby("student_id")["sem_in_programme"].nunique()
    exit_sem = ds.outcomes.set_index("student_id")["exit_sem"]
    assert (n_sem == exit_sem.reindex(n_sem.index)).all() and len(n_sem) == 4424
    assert (index.groupby(["student_id", "sem_in_programme"]).size() == 3).all()
    assert (index["sem_in_programme"] <= index["exit_sem"]).all()
    assert len(index) == 3 * exit_sem.sum()


def test_checkpoint_days_and_layers(index):
    c = index.drop_duplicates("checkpoint_idx").sort_values("checkpoint_idx")
    assert c["day"].tolist() == [45, 90, 120] * 6
    assert c["checkpoint_idx"].tolist() == list(range(18))
    assert c["layer"].tolist() == ["real"] * 6 + ["semi"] * 12


def test_exactly_one_event_per_uncensored_student(ds, index):
    """Every dropout / graduate has one event semester, equal to exit_sem; censored have none."""
    ev = index[(index["checkpoint"] == "exam") & (index["event"] != "none")]
    assert ev["student_id"].is_unique
    o = ds.outcomes.set_index("student_id")
    assert set(ev["student_id"]) == set(o.index[o["status"] != "censored"])
    assert (ev["sem_in_programme"].values == o.loc[ev["student_id"], "exit_sem"].values).all()
    assert (ev["event"].values == o.loc[ev["student_id"], "exit_reason"].values).all()
    assert ev["event"].value_counts().to_dict() == o.loc[
        o["status"] != "censored", "exit_reason"].value_counts().to_dict()


def test_label_constant_within_semester_and_codes(index):
    assert (index.groupby(["student_id", "sem_in_programme"])["event"].nunique() == 1).all()
    assert (index["event_code"] == index["event"].map(C.EVENT_CODES)).all()
    assert (index["y_dropout"] == index["event"].isin(C.DROPOUT_EVENTS)).all()
    real = index[index["layer"] == "real"]
    assert set(real["event"]) == {"none", "dropout"}          # single cause in semesters 1-2
    assert "dropout" not in set(index.loc[index["layer"] == "semi", "event"])


def test_horizon_label(index):
    i = index[index["checkpoint"] == "exam"]
    k, exit_sem, drop = i["sem_in_programme"], i["exit_sem"], i["status"] == "dropout"
    known = i["observed_h"] == 1
    assert (i.loc[known, "y_dropout_h"] == (drop & (exit_sem <= k + 2))[known]).all()
    assert i.loc[~known, "y_dropout_h"].isna().all()
    # unknown only for still-enrolled students whose window passes semester 6
    assert ((~known) == ((i["status"] == "censored") & (k + 2 > 6))).all()
    assert (i["y_dropout_h"].fillna(0) >= i["y_dropout"]).all()


def test_risk_set_table(ds, index):
    t = C.risk_set_table(index)
    assert len(t) == 18
    sem = t[t["checkpoint"] == "exam"].set_index("sem_in_programme")
    o = ds.outcomes
    for k in range(1, 7):
        assert sem.loc[k, "n_at_risk"] == (o["exit_sem"] >= k).sum()
        assert sem.loc[k, "n_dropout"] == ((o["exit_sem"] == k) & (o["status"] == "dropout")).sum()
    assert sem["n_at_risk"].is_monotonic_decreasing and sem.loc[1, "n_at_risk"] == 4424
    assert sem["n_dropout"].sum() == 1421 and sem.loc[6, "n_event_graduation"] == 2209


def test_splits_grouped_by_student(ds, splits):
    assert splits["student_id"].is_unique and len(splits) == len(ds.students)
    assert sorted(splits["fold"].unique()) == [-1, 0, 1, 2, 3, 4]
    assert splits["is_holdout"].sum() == 885  # 20% of 4,424


def test_splits_stratified(ds, splits):
    m = splits.merge(ds.outcomes, on="student_id")
    drop = (m["status"] == "dropout")
    assert (drop.groupby(m["fold"]).mean() - drop.mean()).abs().max() < 0.01
    early = (m["exit_sem"] == 1)       # headline event: exit after semester 1
    assert (early.groupby(m["fold"]).mean() - early.mean()).abs().max() < 0.01


def test_splits_reproducible(ds, splits):
    cfg = C.load_config()
    again = C.make_splits(C.student_table(ds).sample(frac=1, random_state=1), cfg["seed"],
                          cfg["holdout_fraction"], cfg["n_folds"])
    assert again.equals(splits)
