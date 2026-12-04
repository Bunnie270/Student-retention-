"""T12 accuracy metrics. Pure functions on arrays; no file access.

Discrimination   auroc, auprc
Calibration      brier, ece (equal-size bins of the predicted risk), reliability_table
Capacity         recall_at_capacity: at each checkpoint the top share of students by risk is
                 flagged; recall is the share of that checkpoint's dropouts among the flagged
Survival         from the per-semester hazards of one checkpoint type (scikit-survival):
                 td_c_index and integrated_brier
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sksurv.metrics import brier_score, concordance_index_censored, integrated_brier_score
from sksurv.util import Surv


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the ROC curve (ties count one half). NaN when only one class is present."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision (as scikit-learn: precision at each distinct threshold, weighted by the
    gain in recall). NaN when only one class is present."""
    y, p = np.asarray(y).astype(float), np.asarray(p)
    if not 0 < y.sum() < len(y):
        return np.nan
    order = np.argsort(-p, kind="stable")
    last = np.append(np.flatnonzero(np.diff(p[order]) != 0), len(p) - 1)      # last row of each tied block
    hits = np.cumsum(y[order])[last]
    return float(np.sum(np.diff(hits, prepend=0.0) * hits / (last + 1)) / y.sum())


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Equal-size bins of the predicted risk: mean prediction and observed rate per bin."""
    order = np.argsort(p, kind="stable")
    rows = [dict(bin=i + 1, n=len(b), mean_predicted=float(np.mean(p[b])), observed=float(np.mean(y[b])))
            for i, b in enumerate(np.array_split(order, n_bins)) if len(b)]
    return pd.DataFrame(rows)


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error: bin-size-weighted mean of |mean prediction - observed rate|."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    starts = np.array([len(b) for b in np.array_split(np.empty(len(p), dtype=bool), n_bins)]).cumsum()
    starts = np.unique(np.concatenate([[0], starts[:-1]]))
    starts = starts[starts < len(p)]
    return float(np.abs(np.add.reduceat(p[order] - y[order], starts)).sum() / len(p))


def flag_top(p: np.ndarray, group: np.ndarray, share: float) -> np.ndarray:
    """True for the ceil(share * n) highest-risk rows of each group (checkpoint)."""
    order = np.lexsort((np.arange(len(p)), -p, group))                    # by group, then risk (high first)
    sorted_group = group[order]
    start = np.flatnonzero(np.r_[True, sorted_group[1:] != sorted_group[:-1]])
    size = np.diff(np.r_[start, len(p)])
    rank = np.arange(len(p)) - np.repeat(start, size)                     # 0 = highest risk in its group
    flagged = np.zeros(len(p), dtype=bool)
    flagged[order] = rank < np.repeat(np.ceil(share * size), size)
    return flagged


def recall_at_capacity(y: np.ndarray, p: np.ndarray, group: np.ndarray, share: float) -> float:
    y = np.asarray(y).astype(bool)
    return float(flag_top(np.asarray(p), group, share)[y].mean()) if y.any() else np.nan


def binary_metrics(y: np.ndarray, p: np.ndarray, group: np.ndarray, capacity=(0.10, 0.20), ece_bins: int = 10) -> dict:
    out = dict(auroc=auroc(y, p), auprc=auprc(y, p), brier=brier(y, p), ece=ece(y, p, ece_bins))
    for share in capacity:
        out[f"recall_top{round(100 * share)}"] = recall_at_capacity(y, p, group, share)
    return out


# ------------------------------------------------------------------------------- survival
def survival_arrays(y: np.ndarray, hazard: np.ndarray, semesters: np.ndarray) -> dict:
    """Survival view of one checkpoint type within a layer.

    y, hazard: [students, semesters], NaN where the student is no longer enrolled.
    A dropout has its event at the semester where y = 1. Everyone else is still enrolled (or
    graduates) at the end of the layer's last semester and is censored just after it.
    The survival curve is S(k) = prod_{j <= k} (1 - hazard_j), where hazard_j is the prediction
    made at this checkpoint of semester j (so the curve is updated every semester). After a
    student has left there are no predictions, and the curve is carried forward.
    """
    at_risk = ~np.isnan(y)
    event = np.nansum(y, axis=1) > 0
    last = semesters[at_risk.cumsum(axis=1).argmax(axis=1)]                 # last semester at risk
    time = np.where(event, last, semesters[-1] + 0.5)
    survival = np.cumprod(1.0 - np.where(at_risk, hazard, 0.0), axis=1)
    return dict(event=event, time=time, survival=survival, at_risk=at_risk, y=y, hazard=hazard, semesters=semesters)


def td_c_index(s: dict, rows: np.ndarray | None = None) -> float:
    """Time-dependent concordance: over all pairs (student who drops out in semester k, student
    still enrolled after k), the share where the dropout had the higher hazard at semester k."""
    rows = np.arange(len(s["event"])) if rows is None else rows
    concordant = comparable = 0.0
    for j in range(len(s["semesters"])):
        r = rows[s["at_risk"][rows, j]]
        y = s["y"][r, j] == 1
        if y.any() and not y.all():
            # within a semester the concordant share of the pairs is the AUROC of that semester
            # (checked against scikit-survival's concordance_index_censored in the tests)
            pairs = float(y.sum()) * float((~y).sum())
            concordant, comparable = concordant + auroc(y, s["hazard"][r, j]) * pairs, comparable + pairs
    return float(concordant / comparable) if comparable else np.nan


def td_c_index_sksurv(s: dict) -> float:
    """The same quantity from scikit-survival's pair counts (slow; used to check td_c_index)."""
    concordant = comparable = 0.0
    for j in range(len(s["semesters"])):
        r = np.flatnonzero(s["at_risk"][:, j])
        y = s["y"][r, j] == 1
        if y.any() and not y.all():
            _, c, d, tied, _ = concordance_index_censored(y, np.where(y, 1.0, 2.0), s["hazard"][r, j])
            concordant, comparable = concordant + c + 0.5 * tied, comparable + c + d + tied
    return float(concordant / comparable) if comparable else np.nan


def integrated_brier(s: dict, rows: np.ndarray | None = None) -> float:
    """Integrated Brier score of the survival curves over the layer's semesters."""
    rows = np.arange(len(s["event"])) if rows is None else rows
    event, time, survival = s["event"][rows], s["time"][rows], s["survival"][rows]
    times = s["semesters"].astype(float)
    outcome = Surv.from_arrays(event, time)
    if times.min() >= time.min():
        return float(integrated_brier_score(outcome, outcome, survival, times))
    # scikit-survival rejects semesters before the first event. Nobody has left by then, so the
    # Brier score there is the mean of (S - 1)^2; later semesters still come from scikit-survival.
    late = times >= time.min()
    scores = np.mean((survival - 1.0) ** 2, axis=0)
    if late.any():
        scores[late] = brier_score(outcome, outcome, survival[:, late], times[late])[1]
    return float(np.trapz(scores, times) / (times[-1] - times[0]))
