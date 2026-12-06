"""T17: the discipline-bias variant of the semi layer, the sanction audit and the risk-gap comparison."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.eval import accuracy as A
from stride.fairness import discipline_bias as D
from stride.fairness.groups import load_config

generated = pytest.mark.skipif(not (D.variant_dir(1.5) / "simulation_report.json").exists(),
                               reason="run `python -m stride.fairness.discipline_bias generate` first")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@generated
def test_bias_changes_only_the_sanctions(ds, cfg):
    biased = D.biased_dataset(cfg)
    for name in ["students", "enrolments", "terms", "outcomes", "audit", "fees", "payments", "admin"]:
        pd.testing.assert_frame_equal(getattr(ds, name), getattr(biased, name))
    assert len(biased.discipline) > len(ds.discipline)
    assert biased.simulation_report["discipline_bias_male"] == 1.5 and ds.simulation_report["discipline_bias_male"] == 1.0
    # true conduct is the same; only what gets recorded differs, and only for male students
    a = ds.true_conduct.merge(biased.true_conduct, on="student_id", suffixes=("", "_bias")).merge(ds.audit, on="student_id")
    assert (a["incidents_true"] == a["incidents_true_bias"]).all() and (a["conduct_rate"] == a["conduct_rate_bias"]).all()
    female = a[a["gender_male"] == 0]
    assert (female["sanctions_recorded"] == female["sanctions_recorded_bias"]).all()
    male = a[a["gender_male"] == 1]
    assert male["sanctions_recorded_bias"].sum() > male["sanctions_recorded"].sum()


@generated
def test_sanction_audit_detects_the_bias_and_clears_the_control(ds, cfg):
    control = pd.DataFrame(D.sanction_audit(ds, "control", 200, 1))
    biased = pd.DataFrame(D.sanction_audit(D.biased_dataset(cfg), "bias", 200, 1))
    pick = lambda t, measure: t[(t["measure"] == measure) & (t["group"] == "male_to_female_ratio")].iloc[0]
    for measure in ["sanctions_per_true_incident", "sanctions_per_student_semester"]:
        c, b = pick(control, measure), pick(biased, measure)
        assert c["ci_lo"] < 1 < c["ci_hi"], measure                           # control: no difference
        assert b["ci_lo"] > 1.2 and b["value"] == pytest.approx(1.5, abs=0.1), measure
    conduct = pick(biased, "true_incidents_per_student_semester")              # behaviour itself is equal
    assert conduct["ci_lo"] < 1 < conduct["ci_hi"]


def toy_frame(shift: float, n=800, seed=0):
    """Under the bias, male students' risk is raised by `shift` for both models."""
    rng = np.random.default_rng(seed)
    rows = []
    male = rng.random(n) < 0.4
    status = np.where(rng.random(n) < 0.2, "dropout", "graduated")
    for sem in [3, 4]:
        for ck in A.CHECKPOINTS:
            mark = rng.normal(12, 3, n)
            base = np.clip(0.5 - 0.03 * mark + 0.2 * (status == "dropout"), 0.01, 0.95)
            d = pd.DataFrame({"student_id": [f"S{i:04d}" for i in range(n)], "sem_in_programme": sem, "checkpoint": ck,
                              "male": male.astype(int), "status": status, "cur_avg": mark,
                              "y": ((status == "dropout") & (sem == 4) & (ck == "exam")).astype(int)})
            for m in D.MODELS:
                d[f"p_{m}_control"] = base
                d[f"p_{m}_bias"] = np.clip(base + shift * male, 0.01, 0.99)
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def test_risk_gaps_show_the_change(cfg):
    small = {**cfg, "discipline_bias": {**cfg["discipline_bias"], "bootstrap_n": 40}}
    t = D.risk_gaps(toy_frame(shift=0.05), small).set_index(["sem_in_programme", "variant", "model", "gap"])
    control = t.loc[(0, "control", "stride", "risk_at_equal_marks")]
    change = t.loc[(0, "change", "stride", "risk_at_equal_marks")]
    assert abs(control["value"]) < 0.02                                        # one random sample: small, not exactly 0
    assert change["value"] == pytest.approx(0.05, abs=0.005) and change["ci_lo"] > 0.04
    assert t.loc[(0, "change", "stride", "false_alarm_rate"), "ci_lo"] > 0     # more male students flagged for nothing
    assert set(t.index.get_level_values(0)) == {0, 3, 4}
    none = D.risk_gaps(toy_frame(shift=0.0), small).set_index(["sem_in_programme", "variant", "model", "gap"])
    change = none.xs("change", level="variant")["value"].dropna()              # AUROC is undefined where no one leaves
    assert len(change) > 20 and (change.abs() < 1e-9).all()


def test_saved_tables(cfg):
    """The full T17 run; skipped until it has been produced."""
    if not (RESULTS_DIR / "discipline_bias_risk.csv").exists():
        pytest.skip("run `python -m stride.fairness.discipline_bias all` first")
    risk = pd.read_csv(RESULTS_DIR / "discipline_bias_risk.csv")
    sanctions = pd.read_csv(RESULTS_DIR / "discipline_bias_sanctions.csv")
    pred = pd.read_csv(RESULTS_DIR / "discipline_bias_predictions.csv")
    assert set(risk["sem_in_programme"]) == {0, 3, 4, 5, 6}                    # semi layer only (hard rule 3)
    assert set(risk["variant"]) == {"control", "bias_1.5", "change"} and set(risk["model"]) == set(D.MODELS)
    assert set(sanctions["variant"]) == {"control", "bias_1.5"}
    assert (pred["sem_in_programme"] >= 3).all() and (pred["fold"] >= 0).all() and len(pred) == 32025
    affected = pd.read_csv(RESULTS_DIR / "discipline_bias_affected_rows.csv")
    assert set(affected["rows"]) == {"male_rows_with_extra_sanctions", "all_other_rows"}
    assert affected["n_rows"].drop_duplicates().sum() == len(pred) and (affected["ci_lo"] <= affected["ci_hi"]).all()
    wide = risk.pivot_table(index=["sem_in_programme", "model", "gap"], columns="variant", values="value")
    np.testing.assert_allclose(wide["change"], wide["bias_1.5"] - wide["control"], atol=3e-5)
    # the control column is the project's own models: the mean-risk gap matches T15's unadjusted gap
    t15 = pd.read_csv(RESULTS_DIR / "cumulative_disadvantage_semi.csv")
    t15 = t15[(t15["attribute"] == "gender") & (t15["label"] == "y_dropout") & (t15["adjustment"] == "none")
              & (t15["source"] == "stride") & (t15["measure"] == "gap")].set_index("sem_in_programme")["value"]
    mine = risk[(risk["variant"] == "control") & (risk["model"] == "stride") & (risk["gap"] == "mean_risk")
                & (risk["sem_in_programme"] > 0)].set_index("sem_in_programme")["value"]
    np.testing.assert_allclose(mine, t15.reindex(mine.index), atol=2e-4)
