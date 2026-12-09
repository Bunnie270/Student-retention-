"""T14 revisited: flags judged against need (leaving or failing the semester), not only against leaving."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.fairness import need as N


def toy():
    """Three students in semester 3: one leaves (flagged throughout), one fails and stays (flagged from Seq2), one is fine."""
    rows = []
    for student, y, p, risk in (("a", [0, 0, 1], [0.9, 0.9, 0.9], [1, 1, 1]), ("b", [0, 0, 0], [0.2, 0.6, 0.6], [0, 1, 1]),
                                ("c", [0, 0, 0], [0.01, 0.01, 0.01], [0, 0, 0])):
        for i, ck in enumerate(["seq1", "seq2", "exam"]):
            rows.append(dict(run="r", layer="semi", student_id=student, sem_in_programme=3, checkpoint=ck, y=max(y), p=p[i],
                             risk_flag=risk[i], anomaly=int(student == "c" and ck == "seq2")))
    failed = pd.DataFrame({"student_id": ["a", "b", "c"], "sem_in_programme": 3, "failed_term": [1, 1, 0]})
    return N.frame(pd.DataFrame(rows), "r", failed)


def test_failed_term_rule_is_the_projects_own():
    en = pd.DataFrame({"student_id": ["a"] * 4 + ["b"] * 4, "sem_in_programme": 1, "unit": list("wxyz") * 2, "passed": [1, 0, 0, 0, 1, 1, 0, 0]})
    out = N.failed_terms(en).set_index("student_id")["failed_term"]
    assert out["a"] == 1 and out["b"] == 0                                    # fewer than half passed; exactly half is not failed


def test_outcomes_and_tables():
    f = toy()
    assert f.groupby("student_id")["outcome"].first().to_dict() == {"a": N.LEAVES, "b": N.FAILED, "c": N.PASSED}   # leaving wins over failing
    s = N.summary(f).query("checkpoint == 'all' and flag == 'risk flag, top 10%'").iloc[0]
    assert s[f"flag_rate_{N.LEAVES}"] == 1.0 and s[f"flag_rate_{N.FAILED}"] == pytest.approx(2 / 3) and s[f"flag_rate_{N.PASSED}"] == 0.0
    assert s["flagged_in_need"] == 1.0 and s[f"flagged_who_{N.FAILED}"] == pytest.approx(0.4)
    assert s["auroc_for_need"] == 1.0 and s["auroc_failed_among_stayers"] == 1.0
    d = N.detection(f).query("flag == 'risk flag, top 10%' and scope == 'all'").set_index("outcome")
    assert d.loc[N.FAILED, "flagged_at_seq1"] == 0.0 and d.loc[N.FAILED, "flagged_in_semester"] == 1.0
    assert d.loc[N.FAILED, "first_flag_checkpoint"] == 2.0 and d.loc[N.PASSED, "never_flagged"] == 1.0
    either = N.detection(f).query("flag == 'either flag (top 10%)' and scope == 'all'").set_index("outcome")
    assert either.loc[N.PASSED, "flagged_in_semester"] == 1.0                 # the anomaly flag on the student who was fine


def test_saved_tables():
    if not (RESULTS_DIR / "flags_vs_need_summary.csv").exists():
        pytest.skip("run `python -m stride.fairness.need` first")
    s = pd.read_csv(RESULTS_DIR / "flags_vs_need_summary.csv")
    shares = s[[c for c in s.columns if c.startswith("share_")]].sum(axis=1)
    np.testing.assert_allclose(shares, 1.0, atol=1e-3)
    top = s[s["flag"] == "risk flag, top 10%"]
    np.testing.assert_allclose(top[[c for c in s.columns if c.startswith("flagged_who_")]].sum(axis=1), 1.0, atol=1e-3)
    assert (top["flagged"] / top["rows"]).between(0.099, 0.102).all()
    d = pd.read_csv(RESULTS_DIR / "flags_vs_need_detection.csv")
    assert (d.loc[d["layer"] == "real", "scope"].isin(["all", "semester 1", "semester 2"])).all()      # hard rule 3
    np.testing.assert_allclose(d["flagged_in_semester"] + d["never_flagged"], 1.0, atol=1e-3)
