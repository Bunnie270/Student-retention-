"""STRIDE decision-support prototype (T23).

    streamlit run src/stride/app/main.py        (or  .\\make.ps1 app)

Pages (sidebar): Cohort, Student, Fairness audit (stride.app.views, data from stride.app.dss) and
Score uploaded students: upload CSV files by dragging them onto the box or picking them from
disk, check them, choose the checkpoint to score at, and get each student's dropout risk.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from stride.app import scoring as S
from stride.features.visibility import ASSESSMENT_DAYS

CHECKPOINT_LABELS = {"seq1": "After Seq1 (day 45)", "seq2": "After Seq2 (day 90)", "exam": "After the exam (day 120)"}
BANNER = ("**Demonstration only.** The models were trained on a public dataset extended with simulated "
          "semesters. Scores for uploaded files have not been validated and must not be used for decisions "
          "about real students. Files are processed on this computer and are not saved.")


@st.cache_data(show_spinner=False)
def example_files() -> dict[str, bytes]:
    return {f"{name}.csv": table.to_csv(index=False).encode() for name, table in S.example_tables().items()}


@st.cache_data(show_spinner="Scoring students...")
def run_scoring(files: dict[str, bytes], sem: int, checkpoint: str) -> tuple[pd.DataFrame, dict]:
    tables, _ = S.read_upload(files)
    result = S.score(S.to_dataset(tables), sem, checkpoint)
    return result, dict(result.attrs)


def show_messages(messages: list[S.Message]) -> None:
    for level, show in (("error", st.error), ("warning", st.warning)):
        for m in [m for m in messages if m.level == level]:
            show(f"**{m.table}**: {m.text}")


def expected_files() -> None:
    with st.expander("Which files, and which columns?"):
        st.markdown(
            "Files are recognised by their columns, so file names do not matter. Marks are out of 20; "
            "an empty mark means the student was absent. Gender, nationality and other audit "
            "attributes are never used and are ignored if uploaded.")
        rows = [("students", "required", "One row per student"), ("enrolments", "required", "One row per student, semester and unit"),
                ("terms", "optional", "Units credited per semester"), ("fees", "optional", "Fees due, semesters 3-6"),
                ("payments", "optional", "Dated payments, semesters 3-6"), ("discipline", "optional", "Dated sanctions, semesters 3-6"),
                ("admin", "optional", "Dated admin events, semesters 3-6")]
        st.dataframe(pd.DataFrame([{"File": n, "Needed": need, "Content": what, "Columns": ", ".join(S.TEMPLATES[n])}
                                   for n, need, what in rows]), hide_index=True, width="stretch")
        st.caption("Empty templates with the right column names:")
        for column, name in zip(st.columns(len(S.TEMPLATES)), S.TEMPLATES):
            column.download_button(name, ",".join(S.TEMPLATES[name]) + "\n", file_name=f"{name}_template.csv",
                                   mime="text/csv", key=f"template_{name}")


def show_results(result: pd.DataFrame, info: dict) -> None:
    flagged10, flagged20 = (result["flag"] == "top 10%").sum(), (result["flag"] != "").sum()
    a, b, c = st.columns(3)
    a.metric("Students scored", f"{len(result):,}")
    b.metric("Flagged at 10% capacity", f"{flagged10:,}")
    c.metric("Flagged at 20% capacity", f"{flagged20:,}")
    if info.get("other_semesters_only"):
        st.warning(f"{info['other_semesters_only']:,} students have course-unit rows in other semesters but none in this "
                   "one, and were not scored. Check whether they are enrolled.")
    st.caption(
        f"Average of {info['n_models']} trained models ({info['runs']['main']}); trained on {result['trained_on'].iloc[0]}. "
        f"A student is flagged when their risk is above the level that marked the top 10% "
        f"({info['thresholds'][0.10]:.1%}) or top 20% ({info['thresholds'][0.20]:.1%}) of the project cohort at this checkpoint.")
    if not info["runs"]["horizon"]:
        st.caption("Two-semester risk is not available for semesters 3-6 without the fee flags.")
    view = result.rename(columns={
        "student_id": "Student", "risk_this_semester": "Risk this semester", "risk_two_semesters": "Risk within two semesters",
        "risk_dropout_academic": "Academic", "risk_dropout_admin": "Fee-related", "flag": "Flag", "main_driver": "Main driver"})
    columns = [c for c in ["Student", "Flag", "Risk this semester", "Academic", "Fee-related",
                           "Risk within two semesters", "Main driver"] if c in view.columns]
    bar = lambda: st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0)
    st.dataframe(view[columns], hide_index=True, width="stretch",
                 column_config={c: bar() for c in columns if c.startswith("Risk") or c in ("Academic", "Fee-related")})
    st.download_button("Download the scores (CSV)", result.to_csv(index=False, float_format="%.4f"),
                       file_name="stride_scores.csv", mime="text/csv")


def upload_page() -> None:
    st.title("STRIDE: score uploaded students")
    st.warning(BANNER)

    st.subheader("1. Add the files")
    uploaded = st.file_uploader("Drag CSV files here, or browse to select them", type="csv", accept_multiple_files=True)
    use_example = st.toggle("Use the built-in example files instead (40 students from the project data)")
    expected_files()
    files = example_files() if use_example else {f.name: f.getvalue() for f in uploaded or []}
    if not files:
        st.info("Add at least a students file and an enrolments file to continue.")
        return

    tables, read_messages = S.read_upload(files)
    st.dataframe(pd.DataFrame([{"File": m.table, "Result": m.text} for m in read_messages if m.level == "info"]),
                 hide_index=True, width="stretch")
    problems = [m for m in read_messages if m.level == "error"] + S.validate(tables)
    show_messages(problems)
    if any(m.level == "error" for m in problems):
        st.info("Fix the problems above and add the files again.")
        return

    st.subheader("2. Choose the checkpoint")
    ds = S.to_dataset(tables)
    semesters = sorted(int(s) for s in ds.enrolments["sem_in_programme"].unique())
    latest_sem, latest_checkpoint = S.latest_point(ds)
    left, right = st.columns(2)
    sem = left.selectbox("Semester", semesters, index=semesters.index(latest_sem))
    checkpoint = right.selectbox("Checkpoint", list(ASSESSMENT_DAYS), index=list(ASSESSMENT_DAYS).index(latest_checkpoint),
                                 format_func=CHECKPOINT_LABELS.get)
    st.caption("Anything in the files dated after this checkpoint is not used.")

    st.subheader("3. Scores")
    try:
        result, info = run_scoring(files, sem, checkpoint)
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return
    show_results(result, info)


def main() -> None:
    from stride.app import views as V
    st.set_page_config(page_title="STRIDE", layout="wide")
    pages = {"Cohort": V.cohort_page, "Student": V.student_page, "Fairness audit": V.fairness_page,
             "Model comparison": V.models_page, "Score uploaded students": upload_page}
    # a link can open a page directly: ?page=Student&sem=6&checkpoint=seq1&student=R00495
    link = st.query_params
    if "page" not in st.session_state and link.get("page") in pages:
        st.session_state["page"] = link["page"]
        prefix = {"Cohort": "cohort", "Student": "student"}.get(link["page"])
        if prefix and link.get("sem", "").isdigit():
            st.session_state[f"{prefix}_sem"] = int(link["sem"])
        if prefix and link.get("checkpoint") in ASSESSMENT_DAYS:
            st.session_state[f"{prefix}_checkpoint"] = link["checkpoint"]
        if link.get("student"):
            st.session_state["student_id"] = link["student"]
    choice = st.sidebar.radio("View", list(pages), key="page")
    st.sidebar.caption("STRIDE decision-support prototype. Simulated data only.")
    pages[choice]()


main()
