"""Why do the models rank male students less well at the semester-1 exam? (follow-up to T13)

T13 found an AUROC gap of about -0.04 for men at the headline checkpoint, in every model, closing
by semester 2. T15, T16 and T20 ruled out a model-made disadvantage and the entry profile. Here
the gap is taken apart by WHO drops out:

  Ranking is hard where dropouts and stayers look alike. That can come from dropouts who were
  passing ("quiet" dropouts) or from stayers who were failing. If one of these is more common
  among men, the AUROC is lower for men without the model treating men differently.

Students are put into bands of academic standing at the checkpoint (current-term mean mark so
far; "no mark" when all assessments were missed). Then:
  - the mix of bands among dropouts and non-dropouts, by gender;
  - AUROC by gender inside each band;
  - the AUROC men would have with women's mix of bands (men reweighted within dropouts and
    within non-dropouts): `auroc_adjusted`. Whatever gap remains is not explained by the mix.
95% bootstrap intervals over students. Audit attributes are joined here only (hard rule 2).

    python -m stride.fairness.gender_gap

Output: results/gender_gap_semester1.csv
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stride import RESULTS_DIR
from stride.data.checkpoints import MAIN_CHECKPOINT
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.fairness import groups as G
from stride.models.baselines import modelling_table

log = logging.getLogger(__name__)
BANDS = ["no mark", "below 8", "8 to 10", "10 to 12", "12 or more"]


def band(cur_avg: pd.Series) -> pd.Series:
    out = pd.cut(cur_avg, [-np.inf, 8, 10, 12, np.inf], right=False, labels=BANDS[1:]).astype(object)
    return out.where(cur_avg.notna(), "no mark")


def mix_weights(frame: pd.DataFrame) -> np.ndarray:
    """Weights that give men the women's mix of bands, separately among dropouts and non-dropouts."""
    w = np.ones(len(frame))
    for y in (0, 1):
        women = frame[(frame["gender"] == "female") & (frame["y"] == y)]["band"].value_counts(normalize=True)
        men_rows = (frame["gender"] == "male") & (frame["y"] == y)
        men = frame[men_rows]["band"].value_counts(normalize=True)
        w[men_rows.to_numpy()] = frame.loc[men_rows, "band"].map(lambda b: women.get(b, 0.0) / men[b]).to_numpy()
    return w


def auc(y, p, w=None) -> float:
    return roc_auc_score(y, p, sample_weight=w) if len(set(y)) == 2 else np.nan


def measures(frame: pd.DataFrame, model: str) -> dict[str, tuple[float, float]]:
    """{measure: (female, male)} for one model column."""
    f, m = frame[frame["gender"] == "female"], frame[frame["gender"] == "male"]
    out = {"dropout_rate": (f["y"].mean(), m["y"].mean()),
           "auroc": (auc(f["y"], f[model]), auc(m["y"], m[model])),
           "auroc_adjusted": (auc(f["y"], f[model]), auc(m["y"], m[model], mix_weights(frame)[(frame["gender"] == "male").to_numpy()]))}
    passing = lambda g: g["band"].isin(["10 to 12", "12 or more"])
    out["dropouts_who_were_passing"] = (passing(f[f["y"] == 1]).mean(), passing(m[m["y"] == 1]).mean())
    out["dropouts_without_any_mark"] = ((f[f["y"] == 1]["band"] == "no mark").mean(), (m[m["y"] == 1]["band"] == "no mark").mean())
    out["mean_risk_of_passing_dropouts"] = (f[(f["y"] == 1) & passing(f)][model].mean(), m[(m["y"] == 1) & passing(m)][model].mean())
    failing = lambda g: g["band"].isin(["below 8", "8 to 10"])
    low = lambda g: g["band"] == "below 8"
    out["stayers_with_failing_marks"] = (failing(f[f["y"] == 0]).mean(), failing(m[m["y"] == 0]).mean())
    out["dropout_rate_below_8"] = (f[low(f)]["y"].mean(), m[low(m)]["y"].mean())
    out["mean_risk_below_8"] = (f[low(f)][model].mean(), m[low(m)][model].mean())
    out["auroc_below_8"] = (auc(f[low(f)]["y"], f[low(f)][model]), auc(m[low(m)]["y"], m[low(m)][model]))
    out["auroc_among_not_passing"] = (auc(f[~passing(f)]["y"], f[~passing(f)][model]), auc(m[~passing(m)]["y"], m[~passing(m)][model]))
    return out


def table(frame: pd.DataFrame, models: list[str], n: int, seed: int) -> pd.DataFrame:
    students = frame["student_id"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = [frame.iloc[rng.integers(0, len(frame), len(frame))] for _ in range(n)]     # one row per student at a checkpoint
    assert len(set(students)) == len(students)
    rows = []
    for model in models:
        point = measures(frame, model)
        boot = [measures(d, model) for d in draws]
        for name, (female, male) in point.items():
            gaps = np.array([b[name][1] - b[name][0] for b in boot], dtype=float)
            lo, hi = np.nanpercentile(gaps, [2.5, 97.5])
            rows.append(dict(model=model[2:], measure=name, female=female, male=male, gap=male - female, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def mix_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Students and dropouts per band and gender."""
    g = frame.groupby(["gender", "band"]).agg(students=("y", "size"), dropouts=("y", "sum")).reset_index()
    g["share_of_dropouts"] = g["dropouts"] / g.groupby("gender")["dropouts"].transform("sum")
    g["dropout_rate"] = g["dropouts"] / g["students"]
    return g.assign(band=pd.Categorical(g["band"], BANDS, ordered=True)).sort_values(["band", "gender"]).reset_index(drop=True)


def load_frame(fee_flags: int = 1) -> pd.DataFrame:
    sem, checkpoint = MAIN_CHECKPOINT
    pred = A.default_predictions()
    pred = pred[(pred["layer"] == "real") & (pred["fee_flags"] == fee_flags) & (pred["label"] == A.MAIN_LABEL)
                & (pred["sem_in_programme"] == sem) & (pred["checkpoint"] == checkpoint)].copy()
    pred["student_id"] = pred["student_id"].astype(str)
    ds = load_dataset()
    features = modelling_table(ds)[A.ID + ["cur_avg"]]
    features = features.assign(student_id=features["student_id"].astype(str))
    frame = pred.merge(features, on=A.ID, validate="one_to_one").merge(G.student_groups(ds, G.load_config())[["student_id", "gender"]],
                                                                         on="student_id", validate="one_to_one")
    return frame.assign(band=band(frame["cur_avg"])).reset_index(drop=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = G.load_config()
    frame = load_frame()
    out = table(frame, [f"p_{m}" for m in cfg["models"]], 500, cfg["bootstrap"]["seed"]).round(4)
    out.to_csv(RESULTS_DIR / "gender_gap_semester1.csv", index=False)
    mix = mix_table(frame).round(4)
    mix.to_csv(RESULTS_DIR / "gender_gap_semester1_mix.csv", index=False)
    pd.set_option("display.width", 200)
    log.info("\n%s\n%s", out[out["model"] == "stride"].to_string(index=False), mix.to_string(index=False))


if __name__ == "__main__":
    main()
