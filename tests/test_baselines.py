"""T7: comparison models train per layer, grouped by student, without forbidden columns."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.data.loaders import AUDIT_COLUMNS
from stride.models import baselines as B

FAST = {"seed": 7, "models": {
    "logreg": {"C": 1.0, "max_iter": 500, "min_category_frequency": 20},
    "ebm": {"interactions": 0, "max_rounds": 30, "outer_bags": 1},
    "catboost": {"iterations": 30, "learning_rate": 0.1, "depth": 4}}}


@pytest.fixture(scope="module")
def table(ds):
    return B.modelling_table(ds)


@pytest.fixture(scope="module")
def small(table):
    """Every 6th student, to keep model fits fast."""
    keep = np.sort(table["student_id"].unique())[::6]
    return table[table["student_id"].isin(keep)].reset_index(drop=True)


def test_modelling_table(table):
    assert len(table) == 65916 and table["fold"].isin([-1, 0, 1, 2, 3, 4]).all()
    assert (table.groupby("student_id")["fold"].nunique() == 1).all()        # split by student


def test_rows_per_layer_and_label(table):
    real, semi = B.select_rows(table, "real", "y_dropout"), B.select_rows(table, "semi", "y_dropout")
    assert set(real["sem_in_programme"]) == {1, 2} and set(semi["sem_in_programme"]) == {3, 4, 5, 6}
    assert len(real) + len(semi) == len(table)
    h = B.select_rows(table, "semi", "y_dropout_h")
    assert len(h) < len(semi) and h["y_dropout_h"].notna().all() and (h["observed_h"] == 1).all()


def test_columns_per_run(table):
    real = B.select_rows(table, "real", "y_dropout")
    with_flags, without = B.select_columns(real, True), B.select_columns(real, False)
    assert set(with_flags) - set(without) == {"flag_debtor", "flag_tuition_up_to_date"}
    assert not [c for c in with_flags if c.startswith("na_")]               # no dated events in semesters 1-2
    assert {"ck_semester", "ck_position"} <= set(with_flags)                # checkpoint index as a feature
    semi_cols = B.select_columns(B.select_rows(table, "semi", "y_dropout"), True)
    assert [c for c in semi_cols if c.startswith("na_")]
    forbidden = set(AUDIT_COLUMNS) | {"exit_sem", "status", "forced", "curricular_missing", "event",
                                      "y_dropout", "y_dropout_h", "fold", "layer"}
    assert not forbidden & (set(with_flags) | set(semi_cols))


def test_design_matrix_types(table):
    rows = B.select_rows(table, "real", "y_dropout")
    X = B.design(rows, B.select_columns(rows, True))
    for c in X.columns:
        assert (X[c].dtype == object) == (c in B.CATEGORICAL)
    assert X["st_course"].str.fullmatch(r"\d+").all()


@pytest.mark.parametrize("model", B.MODEL_NAMES)
@pytest.mark.parametrize("layer", ["real", "semi"])
def test_cross_validation(small, model, layer):
    rows = B.select_rows(small, layer, "y_dropout")
    p = B.cross_validate(rows, B.select_columns(rows, True), "y_dropout", model, FAST)
    dev = (rows["fold"] != HOLDOUT_FOLD).to_numpy()
    assert np.isnan(p[~dev]).all()                       # the holdout is never predicted here
    assert np.isfinite(p[dev]).all() and (p[dev] >= 0).all() and (p[dev] <= 1).all()
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(rows.loc[dev, "y_dropout"], p[dev]) > 0.8


def test_cross_validation_is_reproducible(small):
    rows = B.select_rows(small, "real", "y_dropout")
    columns = B.select_columns(rows, False)
    a = B.cross_validate(rows, columns, "y_dropout", "catboost", FAST)
    b = B.cross_validate(rows, columns, "y_dropout", "catboost", FAST)
    np.testing.assert_array_equal(a, b)


def test_run_all_layout(small):
    cfg = {**FAST, "labels": ["y_dropout"], "runs": [{"layer": "real", "fee_flags": False}]}
    pred = B.run_all(small, cfg, models=["logreg"])
    assert set(pred["run"]) == {"real_noflags_y_dropout"} and (pred["fold"] != HOLDOUT_FOLD).all()
    assert not pred.duplicated(["run", "student_id", "sem_in_programme", "checkpoint"]).any()
    assert pred["p_logreg"].between(0, 1).all()


def test_saved_predictions_cover_every_development_row(table):
    """Checks the full run's output file (the T7 'done when'); skipped until it has been produced."""
    path = RESULTS_DIR / "baseline_cv_predictions.csv"
    if not path.exists():
        pytest.skip("run `python -m stride.models.baselines` first")
    pred, cfg = pd.read_csv(path), B.load_config()
    expected = {B.run_name(r["layer"], r["fee_flags"], label) for r in cfg["runs"] for label in cfg["labels"]}
    assert set(pred["run"]) == expected
    dev = table[table["fold"] != HOLDOUT_FOLD]
    holdout = set(table.loc[table["fold"] == HOLDOUT_FOLD, "student_id"])
    assert not set(pred["student_id"]) & holdout
    for run, g in pred.groupby("run"):
        layer, label = g["layer"].iloc[0], g["label"].iloc[0]
        want = dev[(dev["layer"] == layer) & dev[label].notna()]
        assert len(g) == len(want) and not g.duplicated(["student_id", "sem_in_programme", "checkpoint"]).any()
        merged = g.merge(want[["student_id", "sem_in_programme", "checkpoint", label]])
        assert (merged["y"] == merged[label]).all()
        for m in B.MODEL_NAMES:
            assert g[f"p_{m}"].between(0, 1).all()
