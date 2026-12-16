"""T24 thesis tables and figures, exported from the result files (no training, no new numbers).

    python -m stride.eval.thesis

Tables  (results/thesis/)
  model_comparison_{real,semi}.csv   every model and metric as "value [lo, hi]"
  ablation.csv                       T11
  fairness_{real,semi}.csv           T13 group gaps at the exam checkpoint of each semester and pooled
  case_<name>.csv, case_<name>_reasons.csv   three worked student cases (semi layer, simulated)
Figures (results/figures/)
  accuracy_progression_{real,semi}.png      AUROC at each checkpoint, all models
  detection_delay_{real,semi}.png           share of eventual dropouts already flagged, by gender
  cumulative_disadvantage_{real,semi}.png   gender gap at equal current-term marks, per semester
  explanation_progression_{real,semi}.png   where the prediction comes from, per semester
  case_<name>.png                           risk over the checkpoints and the breakdown at the key checkpoint

Hard rule 3: one file per layer; the semi layer is titled "method demonstration".
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR
from stride.app import dss as D
from stride.eval.accuracy import AXIS, CHECKPOINTS, GRID, INK, MAIN_LABEL, MUTED, SERIES, SURFACE

log = logging.getLogger(__name__)
OUT, FIGURES = RESULTS_DIR / "thesis", RESULTS_DIR / "figures"
LAYER_TITLE = {"real": "Real layer (semesters 1-2)", "semi": "Semi-synthetic layer (semesters 3-6): method demonstration"}
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"    # validated with the dataviz skill
PARTS = {"static": ("Entry profile", BLUE), "history": ("Academic history", ORANGE), "recent": ("This semester so far", AQUA),
         "momentum": ("Recent change", YELLOW), "non_academic": ("Fees and other non-academic", MAGENTA)}


def load_config(path=CONFIGS_DIR / "thesis.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def interval(value, lo, hi, digits: int = 3) -> str:
    return "" if pd.isna(value) else f"{value:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


# ------------------------------------------------------------------------------- tables
def model_comparison(layer: str, cfg: dict) -> pd.DataFrame:
    a = pd.read_csv(RESULTS_DIR / f"accuracy_{layer}.csv")
    a = a[(a["variant"] == "default") & a["metric"].isin(cfg["metrics"]) & a["model"].isin(cfg["models"])]
    headline = (a["scope"] == "checkpoint") & (a["sem_in_programme"] == 1) & (a["checkpoint"] == "exam")
    a = a[(a["scope"] == "pooled") | headline].copy()
    a["scope"] = np.where(a["scope"] == "pooled", "all checkpoints", "semester 1, after the exam")
    a["cell"] = [interval(v, lo, hi) for v, lo, hi in zip(a["value"], a["ci_lo"], a["ci_hi"])]
    wide = a.pivot_table(index=["layer", "label", "fee_flags", "scope", "n", "events", "model"], columns="metric", values="cell",
                         aggfunc="first")[[m for m in cfg["metrics"] if m in set(a["metric"])]].reset_index()
    wide["model"] = pd.Categorical(wide["model"], cfg["models"], ordered=True)
    return wide.sort_values(["label", "fee_flags", "scope", "model"], ascending=[True, False, False, True]).reset_index(drop=True)


def ablation_table() -> pd.DataFrame:
    t = pd.read_csv(RESULTS_DIR / "ablation_table.csv")
    t = t[t["status"] != "not_applicable"].copy()
    t["delta_auroc"] = [interval(v, lo, hi, 4) for v, lo, hi in zip(t["d_auroc"], t["d_auroc_lo"], t["d_auroc_hi"])]
    t["scope"] = t["scope"].map({"all": "all checkpoints", "sem1_exam": "semester 1, after the exam"})
    return t[["layer", "base", "ablation", "removes", "scope", "n", "events", "auroc_full", "auroc", "delta_auroc",
              "auprc_full", "auprc", "d_auprc"]].round(4).reset_index(drop=True)


def fairness_table(layer: str, cfg: dict) -> pd.DataFrame:
    g = pd.read_csv(RESULTS_DIR / f"fairness_gaps_{layer}.csv")
    f = cfg["fairness"]
    g = g[(g["variant"] == "default") & (g["model"] == "stride") & g["attribute"].isin(f["attributes"]) & g["metric"].isin(f["metrics"])
          & ((g["scope"] == "pooled") | (g["checkpoint"] == "exam"))].copy()
    g["cell"] = [interval(v, lo, hi) for v, lo, hi in zip(g["value"], g["ci_lo"], g["ci_hi"])]
    g["where"] = np.where(g["scope"] == "pooled", "all checkpoints", "semester " + g["sem_in_programme"].astype(str) + ", after the exam")
    wide = g.pivot_table(index=["layer", "label", "fee_flags", "attribute", "group", "reference", "where", "event_students", "enough_events"],
                         columns="metric", values="cell", aggfunc="first")[f["metrics"]].reset_index()
    return wide.sort_values(["label", "fee_flags", "attribute", "where"], ascending=[True, False, True, True]).reset_index(drop=True)


def need_table(layer: str) -> pd.DataFrame:
    """T14 revisited: who the flags reach at 10% and at 20% capacity, judged against need."""
    s = pd.read_csv(RESULTS_DIR / "flags_vs_need_summary.csv")
    d = pd.read_csv(RESULTS_DIR / "flags_vs_need_detection.csv")
    keep = lambda t: t[(t["layer"] == layer) & t["flag"].isin(["risk flag, top 10%", "risk flag, top 20%"])]
    s, d = keep(s[s["checkpoint"] == "all"]), keep(d[d["scope"] == "all"])
    wide = d.pivot(index=["run", "flag"], columns="outcome", values=["flagged_at_seq1", "flagged_in_semester", "never_flagged"])
    wide.columns = [f"{measure}: {outcome}" for measure, outcome in wide.columns]
    composition = s.set_index(["run", "flag"])[[c for c in s.columns if c.startswith("flagged_who_")] + ["flagged_in_need", "auroc_for_leaving",
                                                                                                         "auroc_for_need"]]
    return composition.join(wide).reset_index().assign(layer=layer).round(3)


def final_outcome_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rule-free result (real layer): accuracy per model, and the gender audit at the semester-1 exam."""
    a = pd.read_csv(RESULTS_DIR / "final_outcome_accuracy.csv")
    a = a[a["metric"].isin(["auroc", "auprc", "brier", "ece"])]
    a = a.assign(cell=[interval(v, lo, hi) for v, lo, hi in zip(a["value"], a["ci_lo"], a["ci_hi"])])
    keys = ["fee_flags", "scope", "n", "events", "model"]
    accuracy = a.pivot(index=keys, columns="metric", values="cell").reset_index()
    order = a.drop_duplicates(keys)[keys].reset_index(drop=True)                   # headline scope and STRIDE first, as computed
    accuracy = order.merge(accuracy, on=keys).assign(layer="real", label="final outcome: dropout against graduate")
    g = pd.read_csv(RESULTS_DIR / "final_outcome_gender.csv")
    gender = g.assign(gap=[interval(v, lo, hi) for v, lo, hi in zip(g["gap"], g["ci_lo"], g["ci_hi"])]).drop(columns=["ci_lo", "ci_hi"])
    return accuracy, gender.round(3).rename(columns={"gap": "male_minus_female"})


# ------------------------------------------------------------------------------- figures
def canvas(n_cols: int = 1, width: float = 6.4, height: float = 4.6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, n_cols, figsize=(width * n_cols, height), facecolor=SURFACE, squeeze=False)
    for ax in axes[0]:
        ax.set_facecolor(SURFACE)
        ax.grid(True, axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    return fig, axes[0]


def finish(fig, title: str, layer: str, note: str, path) -> None:
    import matplotlib.pyplot as plt
    fig.suptitle(title, color=INK, fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.915, LAYER_TITLE[layer], color=MUTED, fontsize=9.5)
    fig.text(0.02, 0.008, note, color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.035, 1, 0.90))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    fig.savefig(path.with_suffix(".pdf"), facecolor=SURFACE)            # vector copy for the thesis
    plt.close(fig)


def label_axes(ax, x: str, y: str) -> None:
    ax.set_xlabel(x, color=MUTED, fontsize=9)
    ax.set_ylabel(y, color=MUTED, fontsize=9)


def accuracy_progression(layer: str, cfg: dict) -> None:
    a = pd.read_csv(RESULTS_DIR / f"accuracy_{layer}.csv")
    a = a[(a["variant"] == "default") & (a["fee_flags"] == 1) & (a["label"] == MAIN_LABEL) & (a["scope"] == "checkpoint") & (a["metric"] == "auroc")]
    a = a.assign(time=(a["sem_in_programme"] - 1) * 3 + a["checkpoint"].map(CHECKPOINTS.index)).sort_values("time")
    fig, (ax,) = canvas(width=7.6)
    for m in cfg["models"]:
        color, marker, name = SERIES[m]
        s = a[a["model"] == m]
        if m == "stride":
            ax.fill_between(s["time"], s["ci_lo"], s["ci_hi"], color=color, alpha=0.12, lw=0)
        ax.plot(s["time"], s["value"], color=color, marker=marker, lw=2, ms=6.5, mec=SURFACE, mew=1, label=name, zorder=3)
    points = a.drop_duplicates("time")
    ax.set_xticks(points["time"], [f"S{s} {c}" for s, c in zip(points["sem_in_programme"], points["checkpoint"])])
    label_axes(ax, "Checkpoint (semester and assessment)", "AUROC, dropout this semester")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower right")
    finish(fig, "Accuracy at each checkpoint", layer, "Cross-validated; band: 95% bootstrap interval for STRIDE. With fee flags.",
           FIGURES / f"accuracy_progression_{layer}.png")


def detection_delay(layer: str, cfg: dict) -> None:
    d, c = cfg["delay"], pd.read_csv(RESULTS_DIR / f"detection_curve_{layer}.csv")
    c = c[(c["model"] == d["model"]) & (c["capacity"] == d["capacity"]) & (c["flag_label"] == d["flag_label"]) & (c["fee_flags"] == 1)
          & (c["attribute"] == d["attribute"]) & (c["cohort"] == layer)]
    fig, (ax,) = canvas()
    for (group, color, marker) in (("female", BLUE, "o"), ("male", ORANGE, "s")):
        s = c[c["group"] == group].sort_values("checkpoints_before_exit", ascending=False)
        ax.plot(-s["checkpoints_before_exit"], s["share_flagged"], color=color, marker=marker, lw=2, ms=6.5, mec=SURFACE, mew=1,
                label=f"{group.capitalize()} ({int(s['dropouts'].max())} dropouts)", zorder=3)
        last = s.iloc[-1]
        other = c[(c["group"] != group) & (c["checkpoints_before_exit"] == last["checkpoints_before_exit"])]["share_flagged"].max()
        ax.annotate(f"{group.capitalize()} {last['share_flagged']:.0%}", (-last["checkpoints_before_exit"], last["share_flagged"]),
                    xytext=(8, 7 if last["share_flagged"] >= other else -7), textcoords="offset points", color=INK, fontsize=8.5, va="center")
    ax.margins(x=0.12)
    ticks = sorted(c["checkpoints_before_exit"].unique(), reverse=True)
    ax.set_xticks([-t for t in ticks], [str(t) for t in ticks])
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    label_axes(ax, "Checkpoints before the student leaves (1 = the last one)", "Share of eventual dropouts with the risk flag")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    finish(fig, "How early are dropouts flagged?", layer,
           f"STRIDE, risk flag = top {d['capacity']:.0%} at each checkpoint. Fewer students have a 4th-6th checkpoint before leaving.",
           FIGURES / f"detection_delay_{layer}.png")


def cumulative_disadvantage(layer: str) -> None:
    t = pd.read_csv(RESULTS_DIR / f"cumulative_disadvantage_{layer}.csv")
    t = t[(t["variant"] == "default") & (t["fee_flags"] == 1) & (t["label"] == MAIN_LABEL) & (t["attribute"] == "gender")
          & (t["adjustment"] == "current_term") & (t["measure"] == "gap") & t["source"].isin(["stride", "observed"])]
    fig, (ax,) = canvas()
    ax.axhline(0, color=AXIS, lw=1.2, zorder=1)
    for offset, (source, color, marker, name) in zip((-0.06, 0.06), (("stride", BLUE, "o", "Predicted risk (STRIDE)"),
                                                                    ("observed", ORANGE, "s", "Observed dropout rate"))):
        s = t[t["source"] == source].sort_values("sem_in_programme")
        x = s["sem_in_programme"] + offset
        ax.errorbar(x, 100 * s["value"], yerr=[100 * (s["value"] - s["ci_lo"]), 100 * (s["ci_hi"] - s["value"])], color=color,
                    marker=marker, lw=2, ms=6.5, mec=SURFACE, mew=1, capsize=3, elinewidth=1.2, label=name, zorder=3)
    ax.set_xticks(sorted(t["sem_in_programme"].unique()))
    label_axes(ax, "Semester", "Male minus female, percentage points")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="best")
    finish(fig, "Gender gap at equal current-term marks", layer,
           "Students compared within bands of the current-term mark; bars: 95% bootstrap intervals. Dropout this semester.",
           FIGURES / f"cumulative_disadvantage_{layer}.png")


def explanation_progression(layer: str) -> None:
    s = pd.read_csv(RESULTS_DIR / "explanation_summary.csv")
    s = s[(s["layer"] == layer) & (s["label"] == MAIN_LABEL) & (s["scope"] == "semester") & s["run"].isin(["real_flags", "semi_flags"])]
    causes = list(s["cause"].unique())
    names = {"dropout": "Dropout", "dropout_academic": "Academic dropout", "dropout_admin": "Fee-related dropout"}
    wide = len(causes) > 1
    fig, axes = canvas(len(causes), width=6.2 if wide else 8.6, height=max(3.9, 1.6 + 0.62 * s["sem_in_programme"].nunique()))
    for ax, cause in zip(axes, causes):
        one = s[s["cause"] == cause].sort_values("sem_in_programme", ascending=False)
        y, left = np.arange(len(one)), np.zeros(len(one))
        for part, (name, color) in PARTS.items():
            share = one[f"share_{part}"].to_numpy()
            ax.barh(y, share, left=left, color=color, height=0.62, edgecolor=SURFACE, linewidth=2, label=name)
            for yi, (l, v) in enumerate(zip(left, share)):
                if v >= 0.07:
                    ax.text(l + v / 2, yi, f"{v:.0%}", ha="center", va="center", color=INK, fontsize=8.5)
            left += share
        ax.set_yticks(y, [f"Semester {k}" for k in one["sem_in_programme"]])
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.grid(False)
        ax.set_title(names[cause], color=INK, fontsize=10.5, loc="left")
        label_axes(ax, "Share of the total absolute contribution to the prediction", "")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, labelcolor=INK, ncol=5 if wide else 3, loc="lower left",
               bbox_to_anchor=(0.02, 0.05))
    import matplotlib.pyplot as plt
    fig.suptitle("Where the prediction comes from, semester by semester", color=INK, fontsize=12, x=0.02, ha="left")
    fig.text(0.02, 0.885, LAYER_TITLE[layer], color=MUTED, fontsize=9.5)
    fig.text(0.02, 0.008, "STRIDE, all out-of-fold predictions of the semester. The unexplained residual is below 0.5% and not drawn.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.14 if wide else 0.20, 1, 0.86))
    fig.savefig(FIGURES / f"explanation_progression_{layer}.png", dpi=200, facecolor=SURFACE)
    fig.savefig(FIGURES / f"explanation_progression_{layer}.pdf", facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------------------- worked cases
def choose_cases(rows: pd.DataFrame, cfg: dict) -> dict[str, tuple[str, int, str]]:
    """(student, semester, checkpoint of the key moment) for the three worked cases; deterministic."""
    rows = rows.sort_values(["student_id", "time"])
    per = rows.groupby("student_id")
    risk_rows, n = per["risk_flag"].sum(), per.size()
    # one-term setback: an anomaly that decayed, never a risk flag, followed for the longest time
    quiet = rows[rows["student_id"].isin(risk_rows[risk_rows == 0].index) & rows["student_id"].isin(per["decayed"].sum().loc[lambda s: s > 0].index)]
    raised = quiet[quiet["anomaly_new"] == 1].assign(n=lambda t: t["student_id"].map(n))
    setback = raised.sort_values(["n", "dev_own_baseline_z", "student_id"], ascending=[False, True, True]).iloc[0]
    # chronic failure: the risk flag at many checkpoints, routed to the adviser every time
    adviser = rows[rows["risk_flag"] == 1].groupby("student_id")["route"].agg(lambda r: (r == D.ADVISER).all())
    many = risk_rows[(risk_rows >= cfg["min_risk_flags"]) & adviser.reindex(risk_rows.index).eq(True)]
    chronic_id = many.sort_values(ascending=False, kind="stable").index[0]
    chronic = rows[(rows["student_id"] == chronic_id) & (rows["risk_flag"] == 1)].iloc[0]
    # fee-driven risk: routed to financial aid at several checkpoints
    aid = rows[rows["route"] == D.FINANCIAL]
    counts = aid.groupby("student_id").size()
    fee_id = counts[counts >= cfg["min_financial_rows"]].sort_values(ascending=False, kind="stable").index[0]
    fee = aid[aid["student_id"] == fee_id].iloc[0]
    pick = lambda r: (r["student_id"], int(r["sem_in_programme"]), r["checkpoint"])
    return {"one_term_setback": pick(setback), "chronic_failure": pick(chronic), "fee_driven_risk": pick(fee)}


def case_outputs(name: str, key: tuple, rows: pd.DataFrame, parts: pd.DataFrame, reasons, cfg: dict) -> pd.DataFrame:
    student, sem, checkpoint = key
    cause = "dropout_admin" if name == "fee_driven_risk" else "dropout_academic"
    history = D.history(rows, student)
    own = parts[(parts["student_id"] == student) & (parts["cause"] == cause)]
    table = history.merge(own[["sem_in_programme", "checkpoint"] + list(PARTS) + ["residual"]], on=["sem_in_programme", "checkpoint"])
    table.insert(0, "case", name)
    table.insert(1, "student_id", student)
    table["key_checkpoint"] = ((table["sem_in_programme"] == sem) & (table["checkpoint"] == checkpoint)).astype(int)
    table.drop(columns="time").round(4).to_csv(OUT / f"case_{name}.csv", index=False)
    if reasons is not None:
        descriptions = pd.read_csv(RESULTS_DIR / "feature_dictionary.csv").set_index("name")["description"].to_dict()
        D.top_reasons(reasons, student, sem, checkpoint, cfg["top_reasons"], descriptions).to_csv(OUT / f"case_{name}_reasons.csv", index=False)
    # figure: the risk over the checkpoints, and the breakdown at the key checkpoint
    titles = {"one_term_setback": "A one-term setback", "chronic_failure": "Chronic failure", "fee_driven_risk": "Fee-driven risk"}
    fig, (left, right) = canvas(2, width=6.0, height=4.4)
    x = np.arange(len(table))
    for column, color, marker, label in (("risk_academic", BLUE, "o", "Academic risk"), ("risk_fee", ORANGE, "s", "Fee-related risk")):
        left.plot(x, table[column], color=color, marker=marker, lw=2, ms=6, mec=SURFACE, mew=1, label=label, zorder=3)
    top = min(1.0, max(0.10, 1.15 * float(table[["risk_academic", "risk_fee"]].to_numpy().max())))   # a low-risk case keeps a readable scale
    for flag, marker, label in (("risk_flag", "v", "Risk flag"), ("anomaly", "D", "Anomaly flag")):
        on = table[flag] == 1
        if on.any():
            left.scatter(x[on], np.full(on.sum(), 1.07 * top), marker=marker, s=46, color=INK, label=label, zorder=4, clip_on=False)
    k = int(np.flatnonzero(table["key_checkpoint"])[0])
    left.axvline(k, color=AXIS, lw=1.2, zorder=1)
    left.set_xticks(x, table["point"], rotation=45, ha="right")
    left.set_ylim(0, 1.12 * top)
    left.set_yticks([t for t in left.get_yticks() if 0 <= t <= top + 1e-9])
    left.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    label_axes(left, "Checkpoint (the vertical line marks the one explained on the right)", "Predicted risk of leaving this semester")
    left.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, borderaxespad=0)
    values = table.loc[k, list(PARTS)].astype(float)
    labels = [PARTS[p][0] for p in PARTS]
    right.barh(np.arange(len(values))[::-1], values, color=[ORANGE if v >= 0 else BLUE for v in values], height=0.5)
    for yi, v in zip(np.arange(len(values))[::-1], values):
        right.text(v + (0.03 if v >= 0 else -0.03) * max(1.0, values.abs().max()), yi, f"{v:+.2f}", va="center",
                   ha="left" if v >= 0 else "right", color=INK, fontsize=8.5)
    right.axvline(0, color=AXIS, lw=1.2)
    right.set_yticks(np.arange(len(values))[::-1], labels)
    right.grid(False)
    right.margins(x=0.18)
    kind = "fee-related" if cause == "dropout_admin" else "academic"
    label_axes(right, f"Contribution to the {kind} risk at {table.loc[k, 'point']} (logit)", "")
    right.set_title("Relative to the average student: orange raises the risk, blue lowers it", color=MUTED, fontsize=9, loc="left")
    finish(fig, f"Worked case: {titles[name]} (simulated student {student})", "semi",
           "STRIDE, out-of-fold predictions; flags as in the DSS (risk flag: top 10% at the checkpoint).", FIGURES / f"case_{name}.png")
    return table


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    ablation_table().to_csv(OUT / "ablation.csv", index=False)
    if (RESULTS_DIR / "final_outcome_accuracy.csv").exists():
        accuracy, gender = final_outcome_tables()
        accuracy.to_csv(OUT / "final_outcome_real.csv", index=False)
        gender.to_csv(OUT / "final_outcome_gender_real.csv", index=False)
    for layer in ("real", "semi"):
        model_comparison(layer, cfg).to_csv(OUT / f"model_comparison_{layer}.csv", index=False)
        fairness_table(layer, cfg).to_csv(OUT / f"fairness_{layer}.csv", index=False)
        if (RESULTS_DIR / "flags_vs_need_summary.csv").exists():
            need_table(layer).to_csv(OUT / f"flags_against_need_{layer}.csv", index=False)
        accuracy_progression(layer, cfg), detection_delay(layer, cfg), cumulative_disadvantage(layer), explanation_progression(layer)
    app = {**D.load_config(), "run": cfg["cases"]["run"]}
    rows, parts, reasons = D.load_rows(app), D.load_parts(app), D.load_reasons(app)
    for name, key in choose_cases(rows, cfg["cases"]).items():
        table = case_outputs(name, key, rows, parts, reasons, cfg["cases"])
        log.info("case %s: student %s, key checkpoint S%d %s, %d checkpoints", name, *key, len(table))


if __name__ == "__main__":
    main()
