"""Refinement: do the conclusions of T21-T23 depend on the thresholds that were chosen?

Three design choices were single values (configs/explain.yaml, configs/app.yaml). Each is varied
here, with everything else fixed; nothing is trained.

  anomaly   T21: how sharp a fall raises the anomaly flag (z_raise) and how far back counts as
            recovery (z_recover). Per setting: how many episodes, how the anomaly group's
            dropout rate compares with unflagged students, and how episodes end.
  routing   T23: the fee-related share of the risk at which a flagged student goes to financial
            aid / to the adviser. Per setting: how many go where, and, for flagged students who
            then left, whether the route matched the reason they left (semi layer: the simulated
            exit reason is known). A route of "both" counts as matching either reason.
  recourse  T22: how large a mark gain is called feasible, and which quantile of observed gains
            bounds "within observed". Recomputed from results/recourse_cases.csv.

    python -m stride.explain.sensitivity

Output: results/design_sensitivity.csv (one row per analysis, run, setting and measure; `adopted`
marks the setting in the configs).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from stride import RESULTS_DIR
from stride.app import dss as D
from stride.data.loaders import load_dataset
from stride.eval import accuracy as A
from stride.explain import breakdown as X
from stride.explain import flags as F
from stride.models.baselines import modelling_table

log = logging.getLogger(__name__)
ANOMALY = [(1.0, 0.5), (1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (2.0, 0.5)]          # (z_raise, z_recover)
ROUTING = [(0.5, 0.5), (0.6, 0.4), (0.7, 0.3), (0.8, 0.2)]                       # (financial_aid_from, adviser_up_to)
GAINS, QUANTILES = [2.0, 3.0, 4.0, 5.0, 6.0], [0.90, 0.95, 0.99]
ADMIN, ACADEMIC = 3, 2                                                           # event codes of T3


def anomaly_rows(pred: pd.DataFrame, table: pd.DataFrame, cfg: dict) -> list[dict]:
    rows = []
    for run in cfg["runs"]:
        frame = F.run_frame(pred, table, run)
        for z_raise, z_recover in ANOMALY:
            setting = {**cfg, "z_raise": z_raise, "z_recover": z_recover}
            f = F.add_flags(frame, setting)
            e = F.episodes(f)
            base = f[f["dev_own_baseline_z"].notna()]
            rate = base.groupby("state")["y"].mean()
            values = {"episodes": len(e), "rows_with_flag": (base["state"] == "anomaly").mean(),
                      "dropout_rate_anomaly": rate.get("anomaly", np.nan), "dropout_rate_no_flag": rate.get("none", np.nan),
                      "rate_ratio": rate.get("anomaly", np.nan) / rate.get("none", np.nan),
                      **{f"ends_{o}": (e["outcome"] == o).mean() if len(e) else np.nan for o in F.OUTCOMES}}
            adopted = int((z_raise, z_recover) == (cfg["z_raise"], cfg["z_recover"]))
            rows += [dict(analysis="anomaly", run=run, setting=f"raise at -{z_raise} sd, recover at -{z_recover} sd", adopted=adopted,
                          measure=m, value=v) for m, v in values.items()]
    return rows


def routing_rows(rows_: pd.DataFrame, events: pd.DataFrame, app: dict) -> list[dict]:
    """rows_: dss.load_rows (semi layer). events: student, semester, checkpoint, event_code."""
    flagged = rows_[rows_["risk_flag"] == 1].merge(events, on=A.ID, validate="one_to_one")
    out = []
    for aid_from, adviser_to in ROUTING:
        route = D.route(flagged["risk_flag"], flagged["anomaly"], flagged["fee_share"], {"financial_aid_from": aid_from, "adviser_up_to": adviser_to})
        to_aid, to_adviser = np.isin(route, [D.FINANCIAL, D.BOTH]), np.isin(route, [D.ADVISER, D.BOTH])
        fee_leavers, academic_leavers = (flagged["event_code"] == ADMIN).to_numpy(), (flagged["event_code"] == ACADEMIC).to_numpy()
        values = {"flagged_rows": len(flagged), "to_financial_aid": (route == D.FINANCIAL).mean(), "to_adviser": (route == D.ADVISER).mean(),
                  "to_both": (route == D.BOTH).mean(), "fee_leavers": int(fee_leavers.sum()), "academic_leavers": int(academic_leavers.sum()),
                  "fee_leavers_sent_to_aid": to_aid[fee_leavers].mean(), "academic_leavers_sent_to_adviser": to_adviser[academic_leavers].mean()}
        adopted = int((aid_from, adviser_to) == (app["routing"]["financial_aid_from"], app["routing"]["adviser_up_to"]))
        out += [dict(analysis="routing", run=app["run"], setting=f"aid from {aid_from}, adviser up to {adviser_to}", adopted=adopted,
                     measure=m, value=v) for m, v in values.items()]
    return out


def recourse_rows(cases: pd.DataFrame, cfg: dict) -> list[dict]:
    out = []
    for run, c in cases.groupby("run", sort=False):
        need = c[c["below_already"] == 0]
        actual = c["next_mark"].fillna(0.0) - c["previous_mark"].fillna(0.0)
        for gain in GAINS:
            out.append(dict(analysis="recourse", run=run, setting=f"feasible: at most +{gain:g} points", adopted=int(gain == cfg["max_mark_gain"]),
                            measure="feasible", value=(need["mark_gain_needed"] <= gain).mean()))
        for q in QUANTILES:
            limit = actual.quantile(q)
            out.append(dict(analysis="recourse", run=run, setting=f"within observed: {q:.0%} quantile (+{limit:.1f} points)",
                            adopted=int(q == cfg["observed_quantile"]), measure="within_observed", value=(need["mark_gain_needed"] <= limit).mean()))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    full, app = X.load_config(), D.load_config()
    flags_cfg = {**full["flags"], "capacity": full["capacity"]}
    table = modelling_table(load_dataset())
    table["student_id"] = table["student_id"].astype(str)
    pred = pd.read_csv(RESULTS_DIR / "stride_cv_predictions.csv", dtype={"student_id": str})
    rows = anomaly_rows(pred, table, flags_cfg)
    rows += routing_rows(D.load_rows(app), table[A.ID + ["event_code"]], app)
    recourse = pd.read_csv(RESULTS_DIR / "recourse_cases.csv")
    rows += recourse_rows(recourse[recourse["horizon"] == "next"] if "horizon" in recourse.columns else recourse, full["recourse"])
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS_DIR / "design_sensitivity.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 300)
    wide = out.pivot_table(index=["analysis", "run", "setting", "adopted"], columns="measure", values="value", sort=False)
    for analysis, g in wide.groupby(level=0, sort=False):
        log.info("\n%s", g.dropna(axis=1, how="all").droplevel(0).to_string())


if __name__ == "__main__":
    main()
