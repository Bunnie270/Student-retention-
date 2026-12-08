# STRIDE: Fairness-Aware, Explainable Student Retention DSS (Master's thesis)

## Project context
- **Goal:** predict, at each checkpoint of each semester (after Seq1, Seq2 and Exam), the risk that a student leaves. The prediction must be accurate, explainable to advisers, and audited for fairness across groups.
- **Main model:** STRIDE. It has a causal transformer over per-term event tokens with a cumulative-state token per term, and an additive discrete-time hazard head (static + history + recent + non-academic parts, plus a penalised neural residual).
  - *As built (final setting, 2026-12-08):* the residual is penalised to near zero (`residual_l2 = 0.25`) and the current-term summary features sit in the head, so the transformer and the state token no longer affect the prediction. STRIDE is in effect an additive hazard model over features and attention-weighted events, with complete explanations. See `NOTES.md`, "Final STRIDE setting".
- **Comparison models:** logistic regression, EBM, CatBoost and (optional) TabPFN, all trained on the same checkpoint features.
- **Timeline:** about two weeks. Work through the tasks in order; each task ends with tests passing and a short note in `NOTES.md`.
- **Status (2026-12-08):** T1-T25 are done; `NOTES.md` has an entry for each, and `README.md` describes how to reproduce everything (`make all`). TabPFN (optional) was not run. Results of the first STRIDE setting are archived in `results/l2_tuned/`.

## Data (`data/stride_real/`, from `stride_dataset_full.zip`)
- **Real layer** (`real_layer/`): semesters 1–2 of 4,424 real students (Realinho dataset). Course-level Seq1/Seq2/Exam marks are generated consistently with the real totals, **without using the outcome**.
- **Semi-synthetic layer** (`semi_layer/`): semesters 3–6, simulated so that each trajectory ends in the student's real outcome. It also adds dated fees (semesters 3–6), discipline and admin events.
- **Outcomes:** `semi_layer/outcomes_timed.csv` (status: dropout / graduated / censored; exit_sem; exit_reason; forced; layer).
- **Semester calendar:** day 0 to 135. Fees due on day 30, Seq1 on day 45, Seq2 on day 90, Exam on day 120, results on day 135.
- **Pass mark:** 10/20.

## Hard rules (never break)
1. **No leakage.** A checkpoint on day *d* of semester *k* sees only:
   - marks with assessment day ≤ *d* in semester *k*, and everything from earlier semesters;
   - payments, sanctions and events dated ≤ *d*.

   `final_mark`, `passed`, warnings and the semester grade become visible only after day 135. Never use final CGPA, total credits at exit or anything else that encodes the outcome.
2. **Audit attributes stay out of the model.** `audit_attributes.csv` (gender, nationality, international, special needs, marital status) is used **only** in the fairness audit, never as model input.
3. **Report the two layers separately.**
   - Headline accuracy and fairness results come from **real-layer checkpoints only (semesters 1–2)**, with the checkpoint after semester 1 as the main test.
   - Semi-synthetic results (semesters 3–6) are labelled "method demonstration" and never presented as real performance.
4. **Real fee flags have no date.** "Tuition fees up to date" and "Debtor" may have been recorded after the student left. Every real-layer result is run with and without them.
5. **Forced trajectories.** Students with `forced = 1` are included by default and excluded in a sensitivity run.
6. **Split by student.** The data has no intake year, so use stratified 5-fold cross-validation grouped by student_id. Hold out 20% of students as a final test set that is touched once.
7. **Reproducible.** Fixed seeds, 5 seeds for neural models, every result written to `results/` as CSV, and configs in `configs/`.

## Repository layout
```
data/            raw zip contents (read-only)
src/stride/      data/, features/, models/, eval/, fairness/, explain/, app/
configs/         yaml configs per experiment
tests/           pytest, especially leakage tests
results/         tables (csv) and figures (png/pdf) for the thesis
NOTES.md         one entry per finished task: what was done, key numbers, open issues
```

---

## Tasks

### Phase 1: Foundations (days 1–2)
- [x] **T1. Set up the environment.**
  - Python 3.11; `requirements.txt` with pandas, numpy, scikit-learn, torch, interpret, catboost, tabpfn (optional), scikit-survival, fairlearn, shap, dice-ml, optuna, mlflow, streamlit, pytest, pyyaml.
  - Unzip the data into `data/`. Add a `make test` target.
  - *Done when:* environment installs and `pytest` runs.
- [x] **T2. Write the data loaders.**
  - Load every CSV into typed DataFrames, with a single `Dataset` object exposing students, enrolments, terms, fees, payments, discipline, admin, outcomes and audit.
  - *Done when:* row counts match `verification.json` and `simulation_report.json`.
- [x] **T3. Build the checkpoint index.**
  - One row per (student, semester, checkpoint ∈ {seq1, seq2, exam}), only while the student is still enrolled (risk set).
  - Label: discrete-time event at that checkpoint's horizon. Main label: exit by the end of this semester. Secondary: exit within the next 2 semesters.
  - Competing events: dropout_academic, dropout_admin (unpaid fees), graduation. Censoring at the last observed semester.
  - *Done when:* risk-set sizes per semester are logged and the labels reconcile with outcomes.
- [x] **T4. Write leakage tests (before any features).**
  - Tests that fail if any feature at day *d* uses data dated after *d*, if exam or final marks appear at seq1/seq2 checkpoints, or if audit columns reach the model matrix.
  - *Done when:* the tests pass and a deliberately leaky feature makes them fail.

### Phase 2: Features (day 2)
- [x] **T5. Compute the feature families, all as of the checkpoint:**
  - **static:** programme, age, entry info, scholarship, evening attendance, parents' education/occupation, macro indicators;
  - **cumulative:** CGPA over completed semesters, credits earned, progress ratio (earned ÷ expected by this semester), outstanding failed units, resits attempted;
  - **current term:** Seq1/Seq2/Exam marks available so far, absent assessments;
  - **momentum:** current-term average minus CGPA, change from the previous term;
  - **pass-mark persistence:** count of consecutive failed terms and repeated fails of the same unit (absolute 10/20 rule, not relative to the student);
  - **own-baseline deviation:** current term vs the student's own history (feeds the anomaly flag);
  - **recovery history:** share of past setbacks followed by recovery;
  - **non-academic:** fee balance as of the checkpoint ÷ fees due so far, days overdue, scholarship disbursement late; disciplinary count by severity to date; late registration; academic warnings to date;
  - **real fee flags:** as a separate switchable group.
  - *Done when:* there is a feature dictionary in `results/feature_dictionary.csv` (name, family, availability rule) and the T4 tests still pass.
- [x] **T6. Build per-term event tokens for STRIDE.**
  - Triplets (time, type, value): assessment marks, absences ("expected but absent"), payments, sanctions, admin events. Plus one cumulative-state token per term.
  - *Done when:* there is a padded tensor dataset with masks, and a unit test shows no token after the checkpoint day.

### Phase 3: Models (days 3–7)
- [x] **T7. Train the comparison models.**
  - Logistic regression, EBM (`interpret`) and CatBoost on checkpoint rows as a discrete-time hazard (checkpoint index as a feature). TabPFN on the real layer if it fits.
  - *Done when:* cross-validated predictions are saved per checkpoint for every model.
- [x] **T8. Build the STRIDE encoder.**
  - Token embedding (type + value + time), a causal transformer over terms (no attention to the future), and a cumulative-state token per term.
  - *Done when:* it overfits a 100-student subset (sanity check).
- [x] **T9. Build the STRIDE head.** An additive hazard head:
  ```latex
  \operatorname{logit}\lambda_{k,h}(\ell) = \alpha_{k,h} + \sum_j f_{k,j}(s_j) + \sum_m q_{k,m}\big(c_m(\ell)\big) + \sum_{\tau \in \text{term}(\ell)} \omega_\tau\, g_k(x_\tau) + r_k\big(\Delta(\ell)\big) + n_k\big(z(\ell)\big) + \delta_{k,h}
  ```
  - Shape functions: static *f*, history *q*, recent events *g*, momentum *r*, non-academic *n*.
  - δ is a small neural residual with an L2 penalty.
  - Loss: discrete-time competing-risks likelihood over the risk set.
  - *Done when:* the per-part contributions sum exactly to the logit (unit test).
- [x] **T10. Train STRIDE.**
  - Light Optuna search (≤ 30 trials) on the validation folds; 5 seeds. Train on the GPU cluster if needed.
  - *Fallback:* if STRIDE isn't training properly by the end of day 7, replace the transformer with a GRU and keep everything else.
- [x] **T11. Run ablations.** Each of these removed in turn:
  - the momentum features;
  - the pass-mark persistence features;
  - the non-academic features;
  - the real fee flags;
  - the residual δ;
  - the cumulative-state token.

  *Done when:* there is an ablation table in `results/`.

### Phase 4: Evaluation (day 8)
- [x] **T12. Evaluate accuracy at every checkpoint.**
  - Metrics: AUROC and AUPRC, time-dependent C-index and integrated Brier score (scikit-survival), calibration (reliability plot, ECE), and recall at intervention capacity (top 10% and 20% flagged).
  - Bootstrap 95% CIs. Real and semi-synthetic layers in separate tables.
  - Sensitivity runs: without the fee flags, without `forced = 1` students, without the `curricular_missing` students.

### Phase 5: Fairness (day 9)
- [x] **T13. Group metrics per checkpoint.**
  - Recall at capacity, FNR gap, calibration by group and ABROCA, with bootstrap CIs. Groups: gender first, then nationality/international and special needs.
  - Intersections only where cells have ≥ 30 events.
- [x] **T14. Detection delay disparity.** For eventual dropouts: checkpoints until first flagged, compared by group.
- [x] **T15. Cumulative disadvantage test.** The risk gap between groups at equal current-term performance, tracked over semesters (does it widen?).
- [x] **T16. Proxy leakage probe.** A small classifier recovering each audit attribute from:
  - the feature matrix;
  - STRIDE's representation;
  - with and without the fee features.

  Report the probe AUROC.
- [x] **T17. Discipline bias test.**
  - Regenerate the semi layer with `--discipline-bias-male 1.5`.
  - Show that the audit detects it: unequal sanction rates at equal true conduct, and the change in risk gaps.
  - Compare with the 1.0 control run.

### Phase 6: Interpretability and flags (day 10)
- [x] **T18. Explanation breakdown per prediction** (static / history / recent / non-academic / residual).
  - Report the residual share and mark predictions above a fixed threshold as "explanation incomplete".
- [x] **T19. Faithfulness and stability checks.**
  - Faithfulness: deleting the top-contributing events vs random events.
  - Explanation continuity: rank stability of the top reasons across consecutive checkpoints and across seeds.
- [x] **T20. Explanation disparity.** The share of risk from static attributes vs grades, compared by group.
- [x] **T21. Two-flag logic.**
  - *Risk flag:* hazard above the capacity threshold.
  - *Anomaly flag:* sharp own-baseline deviation while risk stays low. It decays when the next checkpoint shows recovery.
  - Report how often anomalies become risk flags, overall and by group, and whether recovery is credited equally across groups.
- [x] **T22. Recourse with DiCE.**
  - Only future-actionable changes (past grades frozen).
  - Report recourse feasibility by group.

### Phase 7: DSS prototype (days 11–12)
- [x] **T23. Streamlit app.**
  - Cohort view: students ranked by risk, with risk and anomaly flags.
  - Student view: risk over checkpoints, the explanation breakdown, recent events.
  - Routing: fee-driven risk → financial aid; grade-driven risk → academic adviser. Disciplinary data is never used to deny support.
  - Fairness tab with the latest audit.
  - Synthetic/semi-synthetic data only; a banner stating that.

### Phase 8: Write-up support (days 13–14)
- [x] **T24. Thesis tables and figures.**
  - Export to `results/`: model comparison table, ablation table, fairness tables, detection-delay plot, cumulative-disadvantage plot, explanation examples (3 worked student cases: one-term setback, chronic failure, fee-driven risk).
- [x] **T25. Reproducibility.** One command (`make all`) regenerates every result; README with the steps and the limitations above.

## Working style for Claude Code
- Do one task at a time. Show the plan, then implement, then run the tests, then add the `NOTES.md` entry.
- Ask before changing any hard rule or the data-generation scripts.
- Prefer simple, readable code. This is a thesis: every number must be traceable to a script and a config.
