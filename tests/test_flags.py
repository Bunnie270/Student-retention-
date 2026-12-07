"""T21: two-flag logic (risk flag, anomaly flag with decay) and its episode outcomes."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.explain import breakdown as X
from stride.explain import flags as F

CFG = dict(capacity=0.10, z_raise=1.5, absent_raise=0.40, z_recover=0.5, absent_recover=0.20, min_episodes=1,
           bootstrap=dict(n=50, seed=1))
CK = ["seq1", "seq2", "exam"]


def frame(z_by_student: dict, p_by_student: dict | None = None, y_last: dict | None = None, fillers: int = 20):
    """One semester-2 row per value; `fillers` quiet students so that the top 10% is a single row."""
    rows = []
    for s, zs in z_by_student.items():
        for i, z in enumerate(zs):
            rows.append(dict(student_id=s, sem_in_programme=2 + i // 3, checkpoint=CK[i % 3], dev_own_baseline_z=z,
                             dev_absent_share_change=0.0, cur_avg=12 + z, y=0,
                             p=(p_by_student or {}).get(s, [0.0001] * len(zs))[i]))
        rows[-1]["y"] = (y_last or {}).get(s, 0)
    for k in range(fillers):
        for i in range(max(len(z) for z in z_by_student.values())):
            rows.append(dict(student_id=f"q{k}", sem_in_programme=2 + i // 3, checkpoint=CK[i % 3], dev_own_baseline_z=0.0,
                             dev_absent_share_change=0.0, cur_avg=12.0, y=0, p=0.001))
    return pd.DataFrame(rows)


def test_raise_persist_decay_and_escalate():
    z = {"a": [0.0, -2.0, -1.0, -0.2, 0.0, 0.0],        # raised, persists (not yet recovered), decays, stays off
         "b": [-2.0, -2.0, -1.8, -1.6, -1.7, -2.0],     # raised once, never recovers: one open episode
         "c": [-2.0, -1.0, -1.0, -1.0, -1.0, -1.0],     # raised, then the risk flag comes on
         "d": [-2.0, 0.0, -2.0, 0.0, np.nan, -3.0]}     # two short episodes, then a third that the student leaves in
    p = {"c": [0.0001, 0.0001, 0.9, 0.9, 0.9, 0.9]}
    f = F.add_flags(frame(z, p, y_last={"d": 1}), CFG)
    get = lambda s, c: f.loc[f["student_id"] == s, c].tolist()
    assert get("a", "anomaly") == [0, 1, 1, 0, 0, 0] and get("a", "anomaly_new") == [0, 1, 0, 0, 0, 0]
    assert get("a", "decayed") == [0, 0, 0, 1, 0, 0]
    assert get("b", "anomaly") == [1] * 6 and sum(get("b", "anomaly_new")) == 1
    assert get("c", "risk_flag") == [0, 0, 1, 1, 1, 1] and get("c", "anomaly") == [1, 1, 0, 0, 0, 0]
    assert get("c", "state") == ["anomaly", "anomaly", "risk", "risk", "risk", "risk"]
    assert get("d", "anomaly_new") == [1, 0, 1, 0, 0, 1] and get("d", "anomaly") == [1, 0, 1, 0, 0, 1]
    assert not (f["risk_flag"] & f["anomaly"]).any()                         # never both
    e = F.episodes(f).set_index(["student_id", "sem_in_programme", "checkpoint"])
    assert e.loc[("a", 2, "seq2"), "outcome"] == "recovered" and e.loc[("a", 2, "seq2"), "checkpoints"] == 2
    assert e.loc[("a", 2, "seq2"), "mark_change"] == pytest.approx(1.8)
    assert e.loc[("b", 2, "seq1"), "outcome"] == "open"
    assert e.loc[("c", 2, "seq1"), "outcome"] == "became_risk" and e.loc[("c", 2, "seq1"), "risk_change"] > 0
    assert e.loc[("c", 2, "seq1"), "risk_next"] == 0.0
    assert e.xs("d", level=0)["outcome"].tolist() == ["recovered", "recovered", "left"]
    assert len(e) == 6


def test_absences_raise_and_block_recovery():
    f = frame({"a": [0.0, 0.0, 0.0]})
    f.loc[f["student_id"] == "a", "dev_absent_share_change"] = [0.5, 0.3, 0.1]
    g = F.add_flags(f, CFG)
    assert g.loc[g["student_id"] == "a", "anomaly"].tolist() == [1, 1, 0]


def test_no_anomaly_without_an_own_baseline():
    f = frame({"a": [np.nan, np.nan, np.nan]})
    f["dev_absent_share_change"] = np.nan
    assert F.add_flags(f, CFG)["anomaly"].sum() == 0


def test_summary_and_group_tables():
    z = {f"s{i}": [-2.0, 0.0, 0.0] if i % 2 else [-2.0, -2.0, -2.0] for i in range(40)}
    f = F.add_flags(frame(z, fillers=400), CFG)
    e = F.episodes(f)
    groups = pd.DataFrame({"student_id": f["student_id"].unique()})
    groups["gender"] = np.where(groups["student_id"].str[1:].str.isdigit() & (groups["student_id"].str[-1].isin(list("13579"))), "male", "female")
    fair = dict(attributes=[dict(name="gender", levels=["female", "male"])])
    values, gaps = F.group_tables(f, e, groups, fair, CFG)
    overall = values[(values["attribute"] == "all") & (values["unit"] == "episode")].set_index("measure")
    assert overall.loc["recovered", "value"] + overall.loc["open", "value"] == pytest.approx(1.0)
    assert overall.loc["recovered", "n"] == len(e) == 40
    gap = gaps[(gaps["measure"] == "recovered")].iloc[0]
    assert gap["gap"] == pytest.approx(gap["group_value"] - gap["reference_value"]) and gap["gap"] > 0.5
    s = F.summary(f)
    assert s[s["scope"] == "all"]["share"].sum() == pytest.approx(1.0)


def test_saved_tables():
    if not (RESULTS_DIR / "flags_rows.csv").exists():
        pytest.skip("run `python -m stride.explain.flags` first")
    cfg = X.load_config()
    rows = pd.read_csv(RESULTS_DIR / "flags_rows.csv")
    assert set(rows["run"]) == set(cfg["flags"]["runs"])
    assert not ((rows["risk_flag"] == 1) & (rows["anomaly"] == 1)).any()
    assert rows.loc[rows["sem_in_programme"] == 1, "anomaly"].sum() == 0     # no own baseline in semester 1
    assert (rows.loc[rows["layer"] == "real", "sem_in_programme"] <= 2).all()
    share = rows.groupby(["run", "sem_in_programme", "checkpoint"])["risk_flag"].mean()
    assert share.between(0.099, 0.102).all()
    groups = pd.read_csv(RESULTS_DIR / "flags_groups.csv")
    o = groups[(groups["attribute"] == "all") & groups["measure"].isin(F.OUTCOMES)].groupby("run")["value"].sum()
    np.testing.assert_allclose(o, 1.0, atol=1e-3)
