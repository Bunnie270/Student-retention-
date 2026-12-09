"""Follow-up to T13: the semester-1 AUROC gap for men, taken apart by academic standing."""
import numpy as np
import pandas as pd
import pytest

from stride import RESULTS_DIR
from stride.fairness import gender_gap as GG


def toy(n=4000, seed=0):
    """Same model for everyone (risk depends on the band only); men stay more often when failing."""
    rng = np.random.default_rng(seed)
    male = rng.random(n) < 0.5
    failing = rng.random(n) < np.where(male, 0.35, 0.15)            # more men have failing marks ...
    y = (rng.random(n) < np.where(failing, np.where(male, 0.2, 0.5), 0.005)).astype(int)   # ... and fewer of them leave
    cur = np.where(failing, rng.uniform(3, 8, n), rng.uniform(11, 17, n))
    p = np.where(failing, 0.4, 0.01) + rng.normal(0, 0.01, n)       # identical scoring rule for both genders
    frame = pd.DataFrame({"student_id": np.arange(n).astype(str), "gender": np.where(male, "male", "female"), "y": y, "cur_avg": cur, "p_m": p})
    return frame.assign(band=GG.band(frame["cur_avg"]))


def test_bands():
    assert GG.band(pd.Series([np.nan, 3.0, 8.0, 9.99, 10.0, 12.0, 19.0])).tolist() == \
        ["no mark", "below 8", "8 to 10", "8 to 10", "10 to 12", "12 or more", "12 or more"]


def test_mix_explains_a_gap_that_the_model_does_not_make():
    frame = toy()
    m = GG.measures(frame, "p_m")
    assert m["auroc"][1] < m["auroc"][0] - 0.03                              # men ranked less well ...
    assert abs(m["auroc_adjusted"][1] - m["auroc"][0]) < 0.02                # ... not once they have women's mix of bands
    assert m["stayers_with_failing_marks"][1] > m["stayers_with_failing_marks"][0] + 0.1
    assert m["dropout_rate_below_8"][1] < m["dropout_rate_below_8"][0]
    w = GG.mix_weights(frame)
    assert (w[(frame["gender"] == "female").to_numpy()] == 1).all()
    men = frame[frame["gender"] == "male"].assign(w=w[(frame["gender"] == "male").to_numpy()])
    for y in (0, 1):                                                         # the reweighted men have the women's mix
        women = frame[(frame["gender"] == "female") & (frame["y"] == y)]["band"].value_counts(normalize=True)
        mine = men[men["y"] == y].groupby("band")["w"].sum() / men[men["y"] == y]["w"].sum()
        np.testing.assert_allclose(mine.reindex(women.index), women, atol=1e-9)
    t = GG.table(frame, ["p_m"], 100, 1)
    row = t.set_index("measure").loc["auroc"]
    assert row["ci_hi"] < 0 and row["gap"] == pytest.approx(row["male"] - row["female"])
    assert GG.mix_table(frame)["share_of_dropouts"].groupby(GG.mix_table(frame)["gender"]).sum().round(6).tolist() == [1.0, 1.0]


def test_saved_table():
    if not (RESULTS_DIR / "gender_gap_semester1.csv").exists():
        pytest.skip("run `python -m stride.fairness.gender_gap` first")
    t = pd.read_csv(RESULTS_DIR / "gender_gap_semester1.csv")
    assert set(t["model"]) == {"stride", "logreg", "ebm", "catboost"}
    gaps = pd.read_csv(RESULTS_DIR / "fairness_gaps_real.csv")
    t13 = gaps[(gaps["variant"] == "default") & (gaps["fee_flags"] == 1) & (gaps["label"] == "y_dropout") & (gaps["attribute"] == "gender")
               & (gaps["sem_in_programme"] == 1) & (gaps["checkpoint"] == "exam") & (gaps["metric"] == "d_auroc") & (gaps["model"] == "stride")]
    mine = t[(t["model"] == "stride") & (t["measure"] == "auroc")]["gap"].iloc[0]
    assert mine == pytest.approx(t13["value"].iloc[0], abs=1e-3)             # the same gap as T13
