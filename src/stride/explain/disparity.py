"""T20 explanation disparity: where does the risk come from, by group?

For every out-of-fold prediction the T18 breakdown gives the head's parts. Here they are put
into three sources and compared between audit groups:
  static        the entry profile (programme, age, entry route, parents, macro indicators)
  grades        history + recent + momentum: the academic record, its current term and its change
  non_academic  dated fee, sanction and admin features and the real fee flags
(`recent` also holds the few non-mark events of the current term; they cannot be separated at
part level and are small.)

Two readings of "share", both reported:
  raw      |part| / sum of |part|, the parts as trained (as in T18): distance from zero.
  centred  the same after each part is centred on its mean over the run's development rows:
           distance from the average student. This is the reading used for group comparisons,
           because a constant offset of a part is not something the model says about a person.
Signed, centred contributions (in logit units) show the direction: a positive static gap means
the entry profile raises that group's risk relative to the reference group.

Gaps are group minus reference with 95% bootstrap intervals over students. Audit attributes are
joined here only (hard rule 2). Layers are separate runs (hard rule 3).

    python -m stride.explain.disparity

Outputs
  results/explanation_disparity.csv            per run, cause, scope, attribute and measure
  results/explanation_disparity_features.csv   the static features behind the static gap
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from stride import RESULTS_DIR
from stride.data.loaders import load_dataset
from stride.explain import breakdown as X
from stride.fairness import groups as G

log = logging.getLogger(__name__)
SOURCES = {"static": ["static"], "grades": ["history", "recent", "momentum"], "non_academic": ["non_academic"]}
ALL_PARTS = [p for parts in SOURCES.values() for p in parts] + ["interaction", "residual"]


def measures(parts: pd.DataFrame) -> pd.DataFrame:
    """Per prediction: raw and centred shares of each source, signed centred contributions,
    and whether the static part is the largest of the centred parts."""
    raw = parts[ALL_PARTS]
    centred = raw - raw.mean()
    out = pd.DataFrame(index=parts.index)
    for label, frame in (("raw", raw), ("centred", centred)):
        total = frame.abs().sum(axis=1)
        for source, members in SOURCES.items():
            out[f"share_{source}_{label}"] = (frame[members].abs().sum(axis=1) / total.where(total > 0)).fillna(0.0)
    for source, members in SOURCES.items():
        out[f"logit_{source}"] = centred[members].sum(axis=1)
    out["static_is_largest"] = (centred.abs().idxmax(axis=1) == "static").astype(float)
    return out


def gap_table(values: np.ndarray, students: np.ndarray, in_group: np.ndarray, in_reference: np.ndarray,
              n: int, seed: int) -> np.ndarray:
    """Columns: group mean, reference mean, gap, lo, hi; one row per column of values [rows, M]."""
    codes, unique = pd.factorize(students)
    weights = np.random.default_rng(seed).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=n)

    def means(mask):
        sums = np.zeros((len(unique), values.shape[1]))
        np.add.at(sums, codes[mask], values[mask])
        counts = np.bincount(codes[mask], minlength=len(unique)).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return sums.sum(axis=0) / counts.sum(), (weights @ sums) / (weights @ counts)[:, None]

    (group, group_boot), (reference, reference_boot) = means(in_group), means(in_reference)
    lo, hi = np.nanpercentile(group_boot - reference_boot, [2.5, 97.5], axis=0)
    return np.stack([group, reference, group - reference, lo, hi], axis=1)


def scopes(parts: pd.DataFrame) -> list[tuple[str, int, np.ndarray]]:
    out = [("pooled", 0, np.ones(len(parts), dtype=bool)), ("flagged", 0, (parts["flagged"] == 1).to_numpy())]
    return out + [("semester", int(s), (parts["sem_in_programme"] == s).to_numpy())
                  for s in sorted(parts["sem_in_programme"].unique())]


def run_table(parts: pd.DataFrame, groups: pd.DataFrame, cfg: dict, fair: dict) -> pd.DataFrame:
    """parts: T18 rows of ONE run and cause, with `flagged`. groups: one row per student."""
    values = measures(parts)
    students = parts["student_id"].astype(str).to_numpy()
    member = groups.set_index("student_id").reindex(students)
    head = {c: parts[c].iloc[0] for c in ["run", "layer", "label", "cause"]}
    rows = []
    for attribute in fair["attributes"]:
        name, (reference, *others) = attribute["name"], attribute["levels"]
        level = member[name].to_numpy()
        for group in others:
            sizes = [len(set(students[level == g])) for g in (group, reference)]
            for scope, sem, keep in scopes(parts):
                table = gap_table(values.to_numpy()[keep], students[keep], level[keep] == group, level[keep] == reference,
                                  cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
                for measure, (g, r, gap, lo, hi) in zip(values.columns, table):
                    rows.append(dict(**head, scope=scope, sem_in_programme=sem, attribute=name, group=group,
                                     reference=reference, students=sizes[0], reference_students=sizes[1],
                                     enough_students=int(min(sizes) >= fair["disadvantage"]["min_students"]),
                                     rows=int((keep & (level == group)).sum()), measure=measure,
                                     group_mean=g, reference_mean=r, gap=gap, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def feature_table(parts: pd.DataFrame, r: dict, cause_index: int, groups: pd.DataFrame, cfg: dict, fair: dict) -> pd.DataFrame:
    """Per static feature: the group gap in its centred contribution (logit units), all rows of the run."""
    static = np.flatnonzero(r["feature_parts"] == "static")
    values = r["features"][:, static, cause_index].astype("float64")
    values = values - values.mean(axis=0)
    students = parts["student_id"].astype(str).to_numpy()
    member = groups.set_index("student_id").reindex(students)
    head = {c: parts[c].iloc[0] for c in ["run", "layer", "label", "cause"]}
    rows = []
    for attribute in fair["attributes"]:
        name, (reference, *others) = attribute["name"], attribute["levels"]
        level = member[name].to_numpy()
        for group in others:
            table = gap_table(values, students, level == group, level == reference, cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
            for feature, (g, ref, gap, lo, hi) in zip(r["feature_names"][static], table):
                rows.append(dict(**head, attribute=name, group=group, reference=reference, feature=str(feature),
                                 group_mean=g, reference_mean=ref, gap=gap, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    full, fair = X.load_config(), G.load_config()
    cfg = full["disparity"]
    groups = G.student_groups(load_dataset(), fair)
    tables, features = [], []
    for name in full["runs"]:
        r = X.load(name)
        parts = X.add_flags(X.parts_table(name, r, full["incomplete_threshold"]), full["capacity"])
        causes = [str(c) for c in r["causes"]]
        for cause, one in parts.groupby("cause", sort=False):
            one = one.reset_index(drop=True)
            tables.append(run_table(one, groups, cfg, fair))
            features.append(feature_table(one, r, causes.index(cause), groups, cfg, fair))
        log.info("%s done", name)
    pd.concat(tables, ignore_index=True).round(4).to_csv(RESULTS_DIR / "explanation_disparity.csv", index=False)
    pd.concat(features, ignore_index=True).round(4).to_csv(RESULTS_DIR / "explanation_disparity_features.csv", index=False)


if __name__ == "__main__":
    main()
