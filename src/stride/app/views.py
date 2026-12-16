"""T23 cohort, student and fairness views (Streamlit). The data come from stride.app.dss."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from stride import RESULTS_DIR
from stride.app import dss as D
from stride.eval.accuracy import CHECKPOINTS

BANNER = ("**Simulated data.** These views show semesters 3-6 of the semi-synthetic layer: the trajectories, fees, "
          "sanctions and course marks are simulated, and the predictions are a demonstration of the method. "
          "Nothing here describes a real student or may be used for a decision about one.")
SUPPORT_NOTE = ("Routing only ever adds support. Disciplinary records are not an input of the routing rule and are "
                "never a reason to withhold support.")
CHECKPOINT_NAMES = {"seq1": "After Seq1", "seq2": "After Seq2", "exam": "After the exam"}
BLUE, ORANGE = "#2a78d6", "#eb6834"


@st.cache_data(show_spinner="Loading predictions")
def data():
    cfg = D.load_config()
    return cfg, D.load_rows(cfg), D.load_parts(cfg)


@st.cache_data(show_spinner="Loading explanations")
def reasons():
    names = pd.read_csv(RESULTS_DIR / "feature_dictionary.csv").set_index("name")["description"].to_dict()
    return D.load_reasons(D.load_config()), names


@st.cache_data(show_spinner="Loading events")
def events():
    return D.load_events()


def pick_checkpoint(rows: pd.DataFrame, key: str) -> tuple[int, str]:
    left, right = st.columns(2)
    sem = left.selectbox("Semester", sorted(int(s) for s in rows["sem_in_programme"].unique()), key=f"{key}_sem")
    checkpoint = right.selectbox("Checkpoint", CHECKPOINTS, format_func=CHECKPOINT_NAMES.get, key=f"{key}_checkpoint")
    return sem, checkpoint


def cohort_page() -> None:
    st.title("Cohort")
    st.warning(BANNER)
    cfg, rows, _ = data()
    sem, checkpoint = pick_checkpoint(rows, "cohort")
    cohort = D.cohort(rows, sem, checkpoint)
    a, b, c, d = st.columns(4)
    a.metric("Students enrolled", len(cohort))
    b.metric(f"Risk flag (top {cfg['capacity']:.0%})", int(cohort["risk_flag"].sum()))
    c.metric("Watch list (likely to fail or leave)", int(cohort["watch"].sum()))
    d.metric("Anomaly flag", int(cohort["anomaly"].sum()))
    flagged = (cohort["risk_flag"] == 1) | (cohort["anomaly"] == 1)
    show = st.radio("Show", ["Flagged students", "Flagged and watch list", "Watch list only", "Anomaly flag only", "Everyone"], horizontal=True)
    keep = {"Flagged students": flagged, "Flagged and watch list": flagged | (cohort["watch"] == 1), "Watch list only": cohort["watch"] == 1,
            "Anomaly flag only": cohort["anomaly"] == 1, "Everyone": cohort["risk_flag"] >= 0}[show]
    table = cohort[keep].assign(risk_flag=lambda t: t["risk_flag"] == 1, watch=lambda t: t["watch"] == 1, anomaly=lambda t: t["anomaly"] == 1)
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "rank": "Rank", "student_id": "Student",
        "p": st.column_config.ProgressColumn("Dropout risk this semester", min_value=0.0, max_value=1.0, format="%.2f"),
        "need": st.column_config.ProgressColumn("Risk of failing or leaving", min_value=0.0, max_value=1.0, format="%.2f"),
        "risk_flag": "Risk flag", "watch": "Watch list", "anomaly": "Anomaly flag", "driver": "Main driver",
        "fee_share": st.column_config.NumberColumn("Fee-related share of risk", format="%.2f"), "route": "Route to"})
    st.caption("Risk flag: among the highest risks of the checkpoint. Watch list: students without the risk flag who are "
               f"more likely than not to fail the semester or leave (a second score, at least {cfg['watch_level']:.0%}). Anomaly flag: a sharp "
               "fall against the student's own record while the risk flag is off; it clears when a later checkpoint shows "
               "recovery. " + SUPPORT_NOTE)
    st.download_button("Download this list (CSV)", table.to_csv(index=False), file_name=f"cohort_S{sem}_{checkpoint}.csv")


def student_page() -> None:
    st.title("Student")
    st.warning(BANNER)
    cfg, rows, parts = data()
    sem, checkpoint = pick_checkpoint(rows, "student")
    cohort = D.cohort(rows, sem, checkpoint)
    label = lambda s: f"{s}  (rank {int(cohort.loc[cohort['student_id'] == s, 'rank'].iloc[0])} of {len(cohort)})"
    if st.session_state.get("student_id") not in set(cohort["student_id"]):      # e.g. after the checkpoint was changed
        st.session_state.pop("student_id", None)
    student = st.selectbox("Student (highest risk first)", cohort["student_id"].tolist(), format_func=label, key="student_id")
    now = cohort[cohort["student_id"] == student].iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Dropout risk this semester", f"{now['p']:.0%}")
    b.metric("Risk flag", "Yes" if now["risk_flag"] else ("Watch list" if now["watch"] else "No"))
    c.metric("Risk of failing or leaving", f"{now['need']:.0%}", help="A second score: the probability of failing the semester or leaving.")
    d.metric("Route to", now["route"] or "No action")
    st.caption(SUPPORT_NOTE)

    st.subheader("Risk over the checkpoints")
    history = D.history(rows, student)
    history = history[history["time"] <= (sem - 1) * len(CHECKPOINTS) + CHECKPOINTS.index(checkpoint)]
    long = history.melt(id_vars=["point", "time"], value_vars=["risk_academic", "risk_fee"], var_name="kind", value_name="risk")
    long["kind"] = long["kind"].map({"risk_academic": "Academic risk", "risk_fee": "Fee-related risk"})
    chart = alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
        x=alt.X("point:N", sort=history["point"].tolist(), title="Checkpoint", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("risk:Q", title="Risk of leaving this semester", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=["Academic risk", "Fee-related risk"], range=[BLUE, ORANGE])),
        tooltip=["point", "kind", alt.Tooltip("risk:Q", format=".1%")]).properties(height=280)
    st.altair_chart(chart, width="stretch")
    st.dataframe(history.assign(risk_flag=history["risk_flag"] == 1, anomaly=history["anomaly"] == 1)[
        ["point", "p", "risk_academic", "risk_fee", "risk_flag", "anomaly", "route"]], hide_index=True, width="stretch",
        column_config={"point": "Checkpoint", "p": st.column_config.NumberColumn("Risk", format="%.3f"),
                       "risk_academic": st.column_config.NumberColumn("Academic", format="%.3f"),
                       "risk_fee": st.column_config.NumberColumn("Fee-related", format="%.3f"),
                       "risk_flag": "Risk flag", "anomaly": "Anomaly flag", "route": "Route to"})

    st.subheader("Why: explanation breakdown")
    bars = D.breakdown(parts, student, sem, checkpoint)
    chart = alt.Chart(bars).mark_bar(cornerRadiusEnd=4, height=14).encode(
        y=alt.Y("part:N", sort=list(D.PART_LABELS.values()), title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("contribution:Q", title="Contribution to the risk, relative to the average student (logit)"),
        color=alt.Color("direction:N", title=None, scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[ORANGE, BLUE])),
        column=alt.Column("cause:N", title=None),
        tooltip=["cause", "part", alt.Tooltip("contribution:Q", format="+.2f")]).properties(height=190, width=380)
    st.altair_chart(chart)
    incomplete = parts[(parts["student_id"] == student) & (parts["sem_in_programme"] == sem) & (parts["checkpoint"] == checkpoint)]
    if (incomplete["explanation_incomplete"] == 1).any():
        st.error("Explanation incomplete: a large part of this prediction is not explained by the parts above.")
    else:
        st.caption(f"The unexplained part is {incomplete['residual_share'].max():.1%} of this prediction's contributions.")
    loaded, descriptions = reasons()
    if loaded is None:
        st.info("Per-feature reasons are not available: run `python -m stride.explain.breakdown all` first.")
    else:
        st.markdown("**Top reasons** (positive raises the risk, negative lowers it)")
        st.dataframe(D.top_reasons(loaded, student, sem, checkpoint, cfg["top_reasons"], descriptions), hide_index=True, width="stretch")

    st.subheader("Recent events this semester")
    st.dataframe(D.recent_events(events(), student, sem, checkpoint), hide_index=True, width="stretch")
    st.caption("Only events dated up to the selected checkpoint are shown or used.")


def fairness_page() -> None:
    st.title("Fairness audit")
    st.warning("Audit attributes (gender and others) are used for this audit only; they are never inputs of the model. "
               "Semesters 1-2 are the real layer; semesters 3-6 are simulated and shown as a method demonstration.")
    st.caption("STRIDE, dropout this semester. Gaps are male minus female with 95% bootstrap intervals; a gap whose "
               "interval includes zero is not established. Rows marked 0 under enough are too small to interpret.")
    for name, table in D.audit().items():
        st.subheader(name)
        if name in D.AUDIT_NOTES:
            st.caption(D.AUDIT_NOTES[name])
        st.dataframe(table.round(3), hide_index=True, width="stretch", height=38 + 35 * len(table))    # every row visible
    st.caption("Sources: `results/fairness_gaps_*.csv` (T13), `detection_delay_gaps_*.csv` (T14), `explanation_disparity.csv` (T20), "
               "`flags_gaps.csv` (T21), `recourse_gaps.csv` (T22). Other attributes and models are in those files.")


def models_page() -> None:
    st.title("Model comparison")
    st.warning("STRIDE next to the comparison models trained on the same checkpoint features. Semesters 1-2 are the real layer; "
               "the semi-synthetic layer is simulated and shown as a method demonstration.")
    st.caption("With the real fee flags. Cells are the value and its 95% bootstrap interval over students. Cross-validation: every "
               "student is predicted by models that did not train on them. Holdout: 885 students set aside from the start and "
               "tested once, after everything was fixed.")
    thesis = RESULTS_DIR / "thesis"
    if (thesis / "model_details.csv").exists():
        st.subheader("The models")
        details = pd.read_csv(thesis / "model_details.csv")
        st.dataframe(details, hide_index=True, width="stretch", height=38 + 35 * len(details))
    st.subheader("Accuracy of each model")
    for name, table in D.model_comparison().items():
        st.markdown(f"**{name}**")
        st.dataframe(table, hide_index=True, width="stretch")
    if (thesis / "model_scoreboard.csv").exists():
        st.subheader("STRIDE against each model")
        st.caption("Each comparison is one metric in one scope (headline checkpoint or all checkpoints, either label), as STRIDE minus "
                   "the other model with a 95% paired bootstrap interval. \"No difference\" means the interval includes zero.")
        board = pd.read_csv(thesis / "model_scoreboard.csv")
        st.dataframe(board, hide_index=True, width="stretch", height=38 + 35 * len(board))
        diffs = pd.concat([pd.read_csv(thesis / f"model_differences_{layer}.csv") for layer in ("real", "semi")], ignore_index=True)
        clear = diffs[diffs["verdict"] != "no difference"][["layer", "label", "scope", "source", "compared_with", "metric", "cell", "verdict"]]
        st.markdown("**Where there is a difference**")
        st.dataframe(clear, hide_index=True, width="stretch", height=38 + 35 * len(clear))
    for layer, title in (("real", "Real layer (semesters 1-2)"), ("semi", "Semi-synthetic layer: method demonstration")):
        figures = [RESULTS_DIR / "figures" / f"{kind}_{layer}.png" for kind in ("accuracy_progression", "reliability")]
        if all(f.exists() for f in figures):
            st.subheader(f"Accuracy at each checkpoint and calibration: {title}")
            for f in figures:
                st.image(str(f), width=900)
    st.caption("Sources: `results/accuracy_*.csv` (T12), `results/accuracy_holdout_*.csv` (final test), `results/figures/`.")
