# NOTES

One entry per finished task: what was done, key numbers, open issues.

## Current results at a glance (updated 2026-12-09)

Start here. The entries below are in the order the work was done; several early ones are
superseded. Where an entry disagrees with this summary, this summary and the later entry are right.

**The model.** Final STRIDE = searched settings + `residual_l2 = 0.25` + current-term features in
the head. It is in effect an additive hazard model; the transformer adds nothing even when it is
allowed to (entries "Final STRIDE setting" and "does the sequence encoder add anything").
T10-T18 entries describe the first setting; their numbers are archived in `results/l2_tuned/`.

**Accuracy, real layer, with fee flags (STRIDE).**

| | cross-validation | holdout (tested once) |
|---|---|---|
| semester 1 exam: AUROC | 0.963 [0.949, 0.974] | 0.965 [0.950, 0.978] |
| semester 1 exam: AUPRC | 0.581 [0.510, 0.655] | 0.566 [0.422, 0.721] |
| all checkpoints: AUROC / AUPRC | 0.980 / 0.787 | 0.982 / 0.818 |
| two-semester label: AUROC | 0.907 | 0.900 |

Level with logistic regression and CatBoost on ranking, ahead of EBM; CatBoost's
cross-validated lead on AUPRC at the headline checkpoint is not confirmed on the holdout.
Semesters 3-6 are simulated: AUROC 0.992, a method demonstration only.

**Fairness.**
- Men are ranked less well at the semester-1 exam (AUROC gap -0.042), gone by semester 2. Cause
  found: failing men stay on far more often than failing women; the model scores both the same
  at equal marks (entry "why the models rank men less well").
- No gender gap in detection delay on the DSS flag, no model-made cumulative disadvantage,
  the entry profile is the proxy channel for audit attributes but is not used against groups on
  the this-semester label; it does raise the two-semester risk of men and non-single students.
- Biased sanction recording is visible in the data audit and barely moves risk gaps.
- International (94) and special-needs (42) students are too few to audit.

**Explanations.** Complete for every prediction (largest residual share 0.06). Event
contributions are faithful (deleting named events moves the prediction 3.6 times more than
random ones). Stable within a semester, rebuilt at each new one; two seeds agree on about half
of the top five reasons, so the DSS shows the 5-seed average.

**Flags, recourse, routing.**
- Anomaly flag: rare; the flagged group leaves at least twice as often as unflagged students.
- Recourse on STRIDE itself (T22 redone): within the mark gains flagged students actually make,
  about 12% (one assessment) to 15% (rest of the semester) can clear the flag in the real layer.
- Routing matches the simulated exit reason for 99% of flagged students who leave.
- Thresholds: conclusions hold across alternatives, except that recourse "feasibility" is a curve.

**Progression.** What the earlier semesters' record adds, measured with one model per semester:
in real semester 2 it matters right after Seq1 (AUPRC +0.023 [+0.008, +0.043]) and no longer by
the exam; more for the two-semester label; up to +0.05 AUPRC in simulated semester 5. Real but
modest: the current semester's marks carry most of the signal.

**Prototype.** Five pages (cohort, student, fairness audit, model comparison, upload); two
unseen upload sets in `demo_uploads/` score at AUROC 0.985 (real) without retraining;
screenshots in `results/screenshots/`.

**Flags against need (T14 revisited).** Judged against "leaves or fails the semester", 99% of
the top-10% flags in the real layer are on students in need; what counted as false alarms are
failing students who stay. But a tenth of the cohort cannot cover a fifth in need: 59% of
failing stayers are never flagged at 10%, 13% at 20%. The DSS therefore has a second tier, the
watch list: unflagged students who are more likely than not to fail the semester or leave, by a
second score trained on that outcome (entry "A second score"). With it 91% of failing stayers
are reached in the real layer and 8% of listed students were fine. The risk flag is unchanged.

**Reproducibility.** `make all` (26 steps) was run in one go on 2026-12-15/16 on the saved STRIDE
models: every numeric result file came out identical to the committed one. The six main STRIDE
runs were also retrained from scratch (150 fits): the four real-layer runs are bit-identical; the
two simulated-layer runs agree to 6 decimals in the averaged predictions (entry "Retraining
check").

**After the review of 2026-12-16** (entry "Review: exit rule, final outcome, recourse restated").
The semester-1 label is placed by a rule on semester-2 activity, not on semester-1 marks. A
rule-free label (final status dropout against graduate) gives STRIDE AUROC 0.930 at the
semester-1 exam (0.917 without fee flags), level with logistic regression, ahead of EBM and
CatBoost. On that label women who drop out are missed more often than men. The real-layer
recourse "within observed gains" rates are withdrawn as evidence (generated marks).

**After the second review of 2026-12-16** (entry "Second review"). At the exam checkpoint the need
label is computable from visible marks; the watch list's early-warning figure is its reach at
Seq1: 81% of failing stayers (risk flag alone 33%), not the 91% over the semester. Drafts of the
abstract and chapters 1, 3, 4 and 5 are in the repository (`THESIS_DRAFT.md`).

**Not done / open.** TabPFN (judged not necessary); retraining of the remaining training steps
(sensitivity runs, ablations, discipline bias, second score); a test on another institution's
data.

---

## T1. Environment (2026-11-21)

**Done**
- Python 3.11.9 venv in `.venv/` (created with `py -3.11 -m venv .venv`).
- `requirements.txt` (core packages, CPU torch), `requirements-optional.txt` (tabpfn, not installed),
  `requirements.lock.txt` (exact versions from `pip freeze`).
- Package skeleton `src/stride/{data,features,models,eval,fairness,explain,app}`, installed editable;
  `configs/`, `tests/`, `results/`.
- `Makefile` with `install` / `test`; `make.ps1` gives the same targets on Windows (no `make` installed).
- Data moved to `data/stride_real/` (`real_layer/` + `expand_real.py`).

**Key numbers**
- `pytest`: 22 passed (Python version, 14 package imports, 6 real-layer files, verification.json).
- Versions: numpy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, torch 2.15.0+cpu, interpret 0.7.3,
  catboost 1.2.10, scikit-survival 0.23.1, fairlearn 0.14.0, shap 0.49.1, optuna 5.1.0,
  mlflow 3.18.0, streamlit 1.67.0. `pip check`: no broken requirements.
- Raw row counts match `verification.json`: 4,424 students, 55,312 enrolment rows; 8,848 term rows.

**Open issues**
- No semi-synthetic layer (decision: proceed without it). Only semesters 1-2 exist; no dated fees,
  payments, discipline or admin events, no `outcomes_timed.csv`, no `simulation_report.json`.
  Affected: T2 (row-count check against simulation_report), T3 (dropout_admin competing event,
  exit semester), T5/T6 non-academic features and tokens, T17, hard rule 3. To be scoped per task.
- `outcomes.csv` has only `student_id, outcome, status` (no exit semester): T3 needs a decision on exit timing.
- TabPFN not installed (optional; needed only for T7).
- No data zip in the repo, so "unzip the data" was replaced by moving the provided folder.

## T2. Data loaders, first version (2026-11-21) - SUPERSEDED, see "T2 and T3 on both layers"

**Done**
- `src/stride/data/loaders.py`: `load_dataset()` returns a frozen `Dataset` with typed, snake_case
  tables `students`, `enrolments`, `terms`, `outcomes`, `audit`, plus the parsed `verification.json`.
- No semi layer: `fees`, `payments`, `discipline`, `admin` are empty typed tables
  (`has_semi_layer` is False), so later code can treat "no dated events" uniformly.
- `validate_dataset()` runs on load: unique student ids, same id set in students/outcomes/audit,
  no unknown ids or duplicate keys in enrolments/terms, semesters in {1, 2}, row counts equal to
  `verification.json`.
- Constants for later tasks: `PASS_MARK`, calendar days, `REAL_FEE_FLAGS`, `AUDIT_COLUMNS`.
- Tests: `tests/test_loaders.py` (12 tests); full suite 34 passed.

**Key numbers**
- Rows: students 4,424; enrolments 55,312; terms 8,848; outcomes 4,424; audit 4,424
  (students and enrolments match `verification.json`; `simulation_report.json` does not exist).
- Outcomes: graduated 2,209; dropout 1,421; censored (still enrolled) 794.
- 947 enrolment rows are "absent for all assessments" (marks NaN, passed = 0); marks are NaN only there.
- Terms reconcile with enrolments for every student-semester: passed, absent, and
  enrolled = passed + failed + absent.
- 180 students have `curricular_missing = 1`: zero units in both semesters, so no marks at all
  (77 dropout, 75 graduated, 28 censored).

**Open issues**
- `outcomes` has no exit semester: T3 must decide when each exit happens.
- `units_credited` is > 0 in 1,107 terms and is not part of enrolled = passed + failed + absent;
  how to count credited units in "credits earned" is a T5 decision.

## T3. Checkpoint index, binary version (2026-11-21) - SUPERSEDED, see "T2 and T3 on both layers"

**Decision (user, 2026-11-21)**
- Binary label: `y_dropout = 1` for dropout, `0` for "retained" (graduated + still enrolled).
- `outcomes` has no exit semester, so exit timing is unknown. Every student is in the risk set at
  all six checkpoints and the label is the EVENTUAL outcome. This replaces the T3 spec in CLAUDE.md
  (exit by end of this semester, exit within 2 semesters, competing events, censoring).

**Done**
- `src/stride/data/checkpoints.py`: `build_checkpoint_index()`, `student_labels()`, `make_splits()`,
  `risk_set_table()`; `python -m stride.data.checkpoints` writes the result files.
- `configs/data.yaml`: seed 7, holdout 20%, 5 folds, positive status = dropout.
- Results: `results/checkpoint_index.csv`, `results/splits.csv`, `results/checkpoint_risk_sets.csv`.
- Tests: `tests/test_checkpoints.py` (7 tests); full suite 41 passed.

**Key numbers**
- Index: 26,544 rows = 4,424 students x 6 checkpoints (sem 1-2 x seq1 day 45, seq2 day 90, exam day 120).
- Risk set at every checkpoint: 4,424 at risk, 1,421 dropout, 3,003 retained (rate 0.3212).
- Splits by student, stratified on the label: holdout 885 students (284 dropout, 0.3209);
  folds 0-4 have 707-708 students each, dropout rate 0.3206-0.3220.
- Headline checkpoint (hard rule 3): semester 1, exam (`MAIN_CHECKPOINT`).

**Open issues**
- Not a true discrete-time hazard: the label is constant across a student's checkpoints, so the
  risk set never shrinks. Affects T9 (competing-risks likelihood), T12 (C-index, integrated Brier
  score) and T14 (detection delay still works as "first checkpoint flagged").
- Students who had already left during semester 1-2 are still in later risk sets; their
  semester-2 inactivity (zero units / all absent) will be a strong, partly outcome-encoding signal.
  To be checked in T5 and reported at the semester-1 checkpoints as the cleaner result.
- No `forced` column in the real layer, so the hard-rule-5 sensitivity run has nothing to exclude.
- CLAUDE.md still describes the original T3 labels and the semi layer; not edited.

## Semi-synthetic layer generator (2026-11-21, not a numbered task)

**Decision (user, 2026-11-21)**
- The binary label of the first T3 is dropped; T3 goes back to the CLAUDE.md spec (exit semester,
  competing events). The original `stride_dataset_full.zip` / semi-layer script is not available,
  so a new generator was written. Its design choices are ours, not the original author's.
- Semesters 1-2 stay purely real: no simulated fees, discipline or admin events there, and a
  single `dropout` cause (the undated fee flags are not used to define the label).

**Done**
- `data/stride_real/simulate_semi.py` -> `data/stride_real/semi_layer/`
  (`outcomes_timed`, `enrolments`, `terms`, `fees`, `payments`, `discipline`, `admin`,
  `true_conduct`, `simulation_report.json`). Command, from `data/stride_real/`:
  `python simulate_semi.py --real real_layer --out semi_layer --seed 7`
- The layer uses the real outcome by construction: method demonstration only (hard rule 3).
- All parameters are in the `P` dict and echoed into `simulation_report.json`.

**Key numbers (seed 7, bias 1.0)**
- Rows: enrolments 101,231; terms 13,344; fees 13,344; payments 13,461; discipline 716; admin 3,374.
- Dropout exit semester: 220 / 430 / 429 / 176 / 113 / 53 for semesters 1-6
  (650 in the real layer, 771 in the semi layer). Graduated 2,209 and censored 794 at semester 6.
- Exit reason: dropout (sem 1-2) 650; dropout_academic 576; dropout_admin 195.
- forced = 1: 350 students (graduated 77, censored 95, dropout 178); includes all 180 with no
  curricular data.
- Checks, all true: graduates have no open units; censored have open units; admin dropouts end
  with an unpaid balance and nobody else does; no rows after exit.
- Same seed reproduces every file byte for byte. `--discipline-bias-male 1.5` changes only
  `discipline.csv` and `true_conduct.csv`: sanctions per true incident 0.79 male vs 0.51 female
  (control: 0.50 vs 0.51).

**Open issues**
- Exit-semester 1-2 timing is inferred from semester-2 inactivity, an assumption, not data.
- Unpaid balance identifies `dropout_admin` exactly, so semi-layer accuracy for that cause will be
  near perfect by construction.
- The loaders (T2) still expose empty fee/discipline/admin tables, and T3 is still the binary
  version: both to be redone on top of this layer.

## T2 and T3 on both layers (2026-11-21) - current version

**T2 loaders: done**
- `load_dataset()` now reads `real_layer/` and `semi_layer/`. `enrolments` and `terms` cover
  semesters 1-6 with a `layer` column; `outcomes` is `outcomes_timed`; `fees`, `payments`,
  `discipline`, `admin` hold the semi-layer events; `true_conduct` is audit-only.
- Validation on load: ids and keys, layer matches semester, no rows or events after `exit_sem`,
  events only in semesters 3-6, real counts equal `verification.json`, semi counts equal
  `simulation_report.json` (the T2 "done when" is now met in full).
- Rows: students 4,424; enrolments 156,543 (55,312 real + 101,231 semi); terms 22,192
  (8,848 + 13,344); fees 13,344; payments 13,461; discipline 716; admin 3,374.

**T3 checkpoint index: done**
- `src/stride/data/checkpoints.py`. Risk set of semester k = students with `exit_sem >= k`;
  three checkpoints per semester (days 45, 90, 120); 18 checkpoints in total.
- Main label `event` at the end of this semester: none / dropout (real layer, single cause) /
  dropout_academic / dropout_admin / graduation, with `event_code` and binary `y_dropout`.
- Secondary label `event_h`, `y_dropout_h`: exit by the end of semester k + 2
  (`configs/data.yaml: horizon_semesters`). `observed_h = 0` and `y_dropout_h` is NaN for
  still-enrolled students whose window runs past semester 6 (794 at semester 5 and at semester 6).
- Splits by student: 20% holdout, 5 folds, stratified on status and dropout exit semester, seed 7.
- Results: `results/checkpoint_index.csv` (65,916 rows), `results/splits.csv`,
  `results/checkpoint_risk_sets.csv`. Tests: full suite 51 passed.

**Risk set per semester (identical at the three checkpoints)**

| layer | sem | at risk | dropout | academic | admin | graduation | dropout rate | dropout within k+2 |
|---|---|---|---|---|---|---|---|---|
| real | 1 | 4,424 | 220 | - | - | 0 | 0.0497 | 1,079 |
| real | 2 | 4,204 | 430 | - | - | 0 | 0.1023 | 1,035 |
| semi | 3 | 3,774 | 429 | 318 | 111 | 0 | 0.1137 | 718 |
| semi | 4 | 3,345 | 176 | 132 | 44 | 0 | 0.0526 | 342 |
| semi | 5 | 3,169 | 113 | 89 | 24 | 0 | 0.0357 | 166 |
| semi | 6 | 3,056 | 53 | 37 | 16 | 2,209 | 0.0173 | 53 |

- Splits: holdout 885 students (284 dropout); folds 707-708 students, dropout rate 0.3206-0.3220.
- Headline checkpoint (hard rule 3): semester 1, exam; 220 events in 4,424 (5.0%).

**Open issues**
- Real-layer exit timing is inferred: exit after semester 1 = no evaluations and no passes in
  semester 2; exit after semester 2 = assessed in semester 2 but nothing passed. So the
  semester-2 label is partly a function of semester-2 marks (visible at the semester-2 exam
  checkpoint); the semester-1 label depends only on semester-2 data, which no semester-1
  checkpoint can see. Semester-2 results need this caveat.
- The secondary label at semesters 1-2 reaches into the semi layer (exits in semesters 3-4), so
  it mixes real features with a partly simulated label.
- Only 5% events at the headline checkpoint: expect wide confidence intervals.

## T4. Leakage tests (2026-11-21)

**Done**
- `src/stride/features/visibility.py`: `visible_data(ds, sem, day)` is the only sanctioned way
  for feature code to read data. On day d of semester k it exposes earlier semesters in full;
  current-semester units with seq1 / seq2 / exam only once their day <= d; never the current
  `final_mark`, `passed`, `exam_sittings`, `absent_all` or term aggregates (results day 135);
  payments, sanctions and admin events dated <= d; the fee schedule up to semester k; static
  attributes without `curricular_missing`. Outcomes, audit and true conduct are not in the view.
- `src/stride/features/leakage.py`: `check_no_leakage(build, ds, index)`. For each of the 18
  checkpoints it replaces everything invisible with garbage (`corrupt_future`: later marks,
  later semesters removed for half the students, later events, permuted outcomes / audit /
  conduct), recomputes the features and raises `LeakageError` naming the columns and checkpoints
  that changed. `check_feature_names` rejects audit, outcome and label column names.
- Feature-builder contract for T5: `build(ds, keys) -> DataFrame`, where `keys` has only
  student_id, sem_in_programme, checkpoint, day (labels are never passed in).
- `tests/test_leakage.py` (52 tests); full suite 103 passed.

**Key numbers**
- A clean example builder (10 features through `visible_data`) passes at all 18 checkpoints.
- 11 deliberately leaky features are each caught: current final mark (18 checkpoints), passed
  count (18), exam mark before the exam (12: every seq1 and seq2, never the exam checkpoint),
  current term aggregate (18), undated semester payments (10), current-semester warning (12),
  count of semesters on file (15), exit semester (18), audit attribute under another name (18),
  `curricular_missing` (18), and an audit column caught by name.
- The checker runs on a 300-student sample (seed 0), about 5 s per builder.

**Open issues**
- The checker proves features do not change when hidden data changes; it cannot detect leakage
  already inside the visible data (the semester-2 exit rule, the undated real fee flags, the
  outcome-driven semi layer). Those stay as documented caveats.
- `curricular_missing` is treated as hidden (it is derived from semesters 1-2). "No units this
  semester" is still available to features through the visible enrolments.
- T5 must call `check_no_leakage` on the real feature builder (the T5 "done when").

## T5. Feature families (2026-11-23)

**Done**
- `src/stride/features/build.py`: `build_features(ds, keys)` computes every family per checkpoint,
  reading only through `visible_data`. `FEATURES` is the feature dictionary;
  `feature_columns(exclude_families=..., fee_flags=...)` switches families and the real fee flags.
- `configs/features.yaml`: failed-term pass rate 0.5, setback drop 1.5 marks, own-sd floor 1.0.
- Results: `results/features.csv` (65,916 rows x 60 features), `results/feature_dictionary.csv`
  (name, family, kind, availability rule, description, layers, missing share per layer).
  Command: `python -m stride.features.build`.
- `tests/test_features.py` (14 tests) includes `check_no_leakage` on the real builder (passes at all
  18 checkpoints) and hand computations of CGPA, credits, so-far average, consecutive failed
  terms, fee balance, sanction and warning counts. Full suite 117 passed.
- Re-run on 2026-11-23 reproduced `features.csv` byte for byte.

**Key numbers**
- Features per family: checkpoint 2, static 15, cumulative 6, current term 11, momentum 4,
  pass-mark persistence 4, own-baseline deviation 2, recovery history 3, non-academic 11,
  real fee flags 2.
- Definitions: so-far mark = weighted mean of the assessments already sat (0.15 / 0.15 / 0.70,
  renormalised); one unit = one credit; failed term = fewer than half of its units passed;
  progress ratio = distinct units passed / distinct units attempted.
- Missing by design: non-academic features are NaN in semesters 1-2 (no dated events);
  history features are NaN in semester 1; `rec_recovery_share` needs two completed terms and a
  setback (80% NaN in the semi layer, always NaN in the real layer).
- Single-feature AUROC for dropout at the end of the semester: sem 1 seq1 `cur_seq1_mean` 0.936;
  sem 1 exam `cur_not_passing_share` 0.941; sem 2 exam 0.990; sem 4 exam 0.917.

**Open issues**
- Real-layer Seq1 / Seq2 marks are back-derived from the semester's final results
  (`expand_real.py`: seq = final mark + noise). A day-45 mark therefore already carries the
  end-of-semester result, which no real day-45 mark would. Early-checkpoint accuracy in
  semesters 1-2 is overstated, and Seq1, Seq2 and Exam checkpoints will look almost equally good.
  The leakage checker cannot see this (the marks are "visible"); it must be stated as a limitation.
- Semester-2 exam AUROC 0.99 is the inferred exit rule (left after semester 2 = passed nothing).
- Recovery history and momentum across terms carry no information in the real layer
  (`mom_prev_term_change` and the `rec_` term features are always NaN there).
- `cum_units_credited` kept as its own feature; credited units are not added to credits earned.
- Categorical static codes are stored as integers; encoding is a T7 decision per model.

## T6. Event tokens for STRIDE (2026-11-23)

**Done**
- `src/stride/features/tokens.py`:
  - `build_token_store(ds, keys)`: every student-term in full as (time, type, value, unit slot)
    tokens sorted by time, padded to L = 112, plus one cumulative-state vector per term.
  - `TokenDataset(store, keys)`: a torch Dataset over checkpoint rows. For day d of semester k it
    exposes all tokens of semesters < k and only the semester-k tokens with time <= d; semesters
    > k are never indexed; masked positions are zeroed. `batch(indices)` is the vectorised path;
    `__getitem__` works with the default DataLoader collate.
- Token types (15 + padding): seq1/seq2/exam mark, seq1/seq2/exam absent, final mark (day 135),
  fee due (day 30), payment self / scholarship, sanction minor / major, late registration,
  scholarship late, academic warning (day 135).
- Values: mark / 20; payment / fee due that semester; 1 for flags. Time is returned as day / 135.
- Cumulative-state token (24 dims): the 6 cumulative and 4 pass-mark features at the start of
  the term, units and retake units enrolled that term, each with a missing flag.
- `configs/tokens.yaml`: max_tokens_per_term 112, max_terms 6.
- Results: `results/token_store.npz`, `results/token_summary.csv`.
  Command: `python -m stride.features.tokens`.
- `tests/test_tokens.py` (14 tests); full suite 131 passed.

**Key numbers**
- Store: 21,972 student-terms x 112 tokens; longest term 104 tokens, mean about 30.
- Dataset: 65,916 checkpoint rows; batch shapes type/unit/value/time/token_mask [B, 6, 112],
  term_mask [B, 6], state [B, 6, 24].
- Real-layer rows carry only mark, absence and final-mark tokens; fee, payment, sanction and
  admin tokens appear from semester 3.
- The "no token after the checkpoint day" test and the corrupted-future test both fail when the
  time mask is switched off (checked by mutation), and pass with it.

**Open issues**
- Same caveat as T5: real-layer Seq1 / Seq2 mark tokens are back-derived from final results.
- A past term's tokens include its final marks, so a unit shows up to four mark tokens; the
  encoder (T8) can use the unit slot to link them.
- Unit slots are positions within a term, not unit identities: a re-taken unit is not linked to
  its earlier attempt except through the cumulative-state token.
- Static attributes are not tokens; the STRIDE head takes them from the T5 feature matrix.

## T7. Comparison models (2026-11-23)

**Done**
- `src/stride/models/baselines.py`: logistic regression, EBM (`interpret`) and CatBoost as pooled
  discrete-time hazard models on checkpoint rows, with `ck_semester` and `ck_position` as features.
- Runs (`configs/baselines.yaml`, seed 7): real layer with fee flags, real layer without fee
  flags, semi layer; each for `y_dropout` (end of this semester) and `y_dropout_h` (by semester
  k + 2). Layers are trained separately (hard rule 3).
- 5-fold cross-validation grouped by student on the 3,539 development students. The 885
  holdout students are not used anywhere in T7.
- Preprocessing: logistic regression = median imputation with missing indicators, standardised
  numerics, one-hot categoricals (codes seen < 20 times grouped); EBM and CatBoost take NaN and
  categorical codes natively. Columns with no value in a layer are dropped (46 features in the
  real layer, 44 without flags, 60 in the semi layer).
- Results: `results/baseline_cv_predictions.csv` (143,064 rows: one per run and development
  risk-set row, with y and p_logreg, p_ebm, p_catboost) and `results/baseline_cv_summary.csv`.
  Command: `python -m stride.models.baselines` (about 55 minutes on this machine).
- `tests/test_baselines.py` (13 tests); full suite 144 passed.
- TabPFN not run: it is optional, not installed, and the pooled real layer (20,706 training
  rows) is above its intended size.

**Key numbers (out-of-fold, pooled over checkpoints; sanity summary, CIs come in T12)**

| run | label | events / rows | logreg AUROC | EBM AUROC | CatBoost AUROC |
|---|---|---|---|---|---|
| real, flags | y_dropout | 1,560 / 20,706 | 0.978 | 0.971 | 0.982 |
| real, no flags | y_dropout | 1,560 / 20,706 | 0.978 | 0.972 | 0.981 |
| real, flags | y_dropout_h | 5,073 / 20,706 | 0.906 | 0.890 | 0.882 |
| real, no flags | y_dropout_h | 5,073 / 20,706 | 0.893 | 0.877 | 0.865 |
| semi (method demonstration) | y_dropout | 1,851 / 32,025 | 0.989 | 0.986 | 0.993 |
| semi (method demonstration) | y_dropout_h | 3,072 / 28,215 | 0.954 | 0.934 | 0.951 |

- Headline checkpoint (semester 1, exam; 176 events in 3,539), `y_dropout`: CatBoost 0.969,
  logreg 0.961, EBM 0.957 with flags; 0.967 / 0.959 / 0.958 without.
- Semester 1 by checkpoint (CatBoost, flags): seq1 0.960, seq2 0.963, exam 0.969.
- Fee flags: no effect on the main label (at most 0.002 AUROC); +0.013 to +0.017 on the
  two-semester label.

**Open issues**
- These AUROCs are inflated by the known data artefacts: real-layer Seq1 / Seq2 marks are derived
  from the final results (hence seq1 is nearly as good as exam), and the semester-2 exit rule is
  a function of semester-2 marks (0.98-0.99 there). The two-semester label is the less
  artefact-driven number.
- Logistic regression is the best model on the two-semester label; the boosted models may be
  overfitting with default settings. No hyperparameter tuning was done for the baselines.
- Holdout predictions and models refit on all development students are left for T12.

## T8. STRIDE encoder (2026-11-28)

**Done**
- `src/stride/models/encoder.py`, class `StrideEncoder`:
  1. Token embedding: e = E_type[type] + value * V_type[type] + W_time * time + E_unit[unit slot],
     so the meaning of `value` depends on the token type.
  2. Term pooling: learned attention weights omega over the visible tokens of each term
     (they sum to 1 within a term); the pooled vector is the term's events token.
  3. Causal transformer over the term sequence state_1, events_1, state_2, events_2, ...
     (one cumulative-state token and one events token per term) with a causal mask and padding
     mask, so the representation of term s depends only on terms <= s.
  - Outputs: `repr` [B, d] at the checkpoint's semester, `term_repr` [B, S, d], and `token_emb`,
    `token_weight`, `token_mask` for the additive head (T9).
  - `use_state_token: false` removes the cumulative-state tokens (T11 ablation).
- `configs/stride.yaml`: d_model 64, 4 heads, 2 layers, feed-forward 128, dropout 0.1
  (77,825 parameters), and the overfit-check settings.
- Results: `results/encoder_overfit_sanity.csv`. Command: `python -m stride.models.encoder`.
- `tests/test_encoder.py` (12 tests); full suite 156 passed.

**Key numbers**
- Overfit check (the T8 "done when"): 100 development students, 1,518 checkpoint rows, 93
  dropout events, encoder + linear probe on `y_dropout`, dropout off, 150 epochs, seed 7.
  Training loss 0.214 -> 0.0056 (target < 0.05), accuracy 99.7%, AUROC 1.000.
  Re-run on 2026-11-28 reproduced the curve byte for byte.
- Tests cover: no attention to the future (changing term j leaves terms < j unchanged, with and
  without the state token); values under the masks cannot change the output; a row gives the
  same output alone or in a batch; token weights sum to 1; gradients reach every parameter.

**Open issues**
- Speed on CPU: the 100-student check takes about 4 minutes (roughly 1.7 s per epoch for 1,518
  rows). A training fold has about 28,000 rows, so expect on the order of 30 s per epoch; the
  T10 search (up to 30 Optuna trials, 5 folds, 5 seeds) will be slow without a GPU or a
  reduced search.
- The overfit check memorises training rows only; it says nothing about generalisation.
- The probe is a temporary linear layer; the additive hazard head replaces it in T9.

## T8 follow-up: faster encoder (2026-11-28)

**Why** The first encoder spent about 80% of each training step embedding padding (only 26% of
the padded token slots of a batch hold real tokens). No GPU on this machine (Intel UHD 620,
i5-8365U, 4 cores).

**Done** (all three leave the outputs unchanged; max difference 1e-6 against the first version)
- Only real, visible tokens are embedded; pooling is a per-term softmax over a flat token list.
- The transformer runs only up to the latest semester present in the batch.
- A term instance shared by several rows of a batch is embedded once. `TokenDataset.batch` now
  returns `term_key` [B, S] (student-term + visibility level), and
  `TokenDataset.student_batches()` builds batches from whole students so that sharing happens.
- Encoder outputs for the head: `token_emb` [N, d], `token_weight_flat`, `token_segment`,
  `term_segment` [B, S], `token_index`.

**Key numbers** (training step, old encoder with random batches = 1.0x; best of 5 repeats)
- Real layer (semesters 1-2): 1.31 -> 0.36 ms per row, 3.7x (3.1x with random batches).
- Semi layer (semesters 3-6): 1.46 -> 0.86 ms per row, 1.7x (1.3x with random batches).
  Tokens embedded per batch fall about 3.8x there; what remains is the transformer over terms.
- Overfit check re-run with the final encoder: final train loss 0.0052, accuracy 99.8% (passes).
- Estimated epoch on a training fold: about 6 s real layer (16,500 rows), about 22 s semi layer
  (25,600 rows).

**Open issues**
- Timings on this laptop vary by 20-30% between runs.
- Further speed needs hardware (GPU cluster / Colab) or a smaller search in T10, not more code.
- A bug in the first version of `term_key` (day-45 visibility collided with "whole term") was
  caught by the equivalence check; `test_equal_term_keys_mean_identical_content` now guards it.

## T9. STRIDE additive hazard head (2026-11-28)

**Done**
- `src/stride/models/head.py`:
  - `AdditiveHazardHead`: eta_k = intercept alpha_{k,h} + static f + history q + recent
    (sum over current-term tokens of omega_tau g_k(x_tau)) + momentum r + non-academic n +
    residual delta. Each part is returned separately and the logit is defined as their sum.
  - Shape functions: one small one-input network per numeric feature (evaluated together), a
    lookup table per categorical feature, and a learned contribution for a missing value.
  - `TabularPrep`: standardisation and category vocabularies fitted on training rows only.
  - `competing_risks_nll` and `hazards`: discrete-time competing risks with "no event" as the
    reference outcome; one cause reduces to logistic regression.
  - `Stride`: encoder + head.
- Parts and feature families: static = static; history = cumulative, pass-mark persistence,
  recovery history; momentum = momentum, own-baseline deviation; non-academic = non-academic,
  real fee flags; recent = tokens of the current term; time index h = semester x checkpoint
  position (18 values). Current-term mark features (`cur_`) are not head inputs: the marks enter
  as tokens.
- `configs/stride.yaml` `head`: hidden 16, token_hidden 32, residual_hidden 32, use_residual,
  residual_l2 0.01 (penalty mean(delta^2), applied in T10).
- `tests/test_head.py` (12 tests); full suite 171 passed.

**Key numbers**
- The T9 "done when": the seven parts sum to the logit exactly (`torch.equal`), with every part
  active; per-feature contributions sum to their part and per-token contributions sum to the
  recent part (within 1e-4 / 1e-5).
- The recent part does not change when earlier terms change; tabular parts do not change when
  tokens change; history reaches the prediction through the residual and the history features.
- 15 optimisation steps on a small semi-layer sample cut the loss by more than 40% and every
  parameter receives a gradient.

**Open issues**
- Number of causes is a T10 decision: real layer = 1 cause (dropout); semi layer = 3 causes
  (dropout_academic, dropout_admin, graduation). The plan is one model per layer, like the
  comparison models.
- The encoder's history representation enters only through the residual delta. If delta is
  penalised hard or switched off, history is carried by the cumulative features alone.
- omega depends on all tokens of the current term (softmax), so a token's contribution is
  omega_tau * g(x_tau), not g alone; T18 explanations must report it that way.
- Not trained yet: no accuracy numbers until T10.

## T10. Training STRIDE (2026-11-28)

**Done**
- `src/stride/models/train.py`: `search` (Optuna), `cv` (cross-validation), `collect`;
  `python -m stride.models.train all` runs everything and resumes from saved fits.
- One model per layer (hard rule 3): real layer 1 cause (dropout); semi layer 3 causes
  (dropout_academic, dropout_admin, graduation). Real layer with and without fee flags (rule 4).
- Training: AdamW, batches of whole students (about 256 rows), gradient clipping 1.0, intercepts
  started at the training base rates, loss = competing-risks NLL + residual_l2 * mean(delta^2),
  fixed number of epochs (no early stopping on the evaluation fold).
- Search: validation NLL on fold 0, TPE sampler seed 7, median pruning. 20 trials real layer
  (4 complete, 16 pruned), 10 trials semi layer (4 complete, 6 pruned): 30 trials in total.
  Chosen settings in `configs/stride_best_real.yaml` and `configs/stride_best_semi.yaml`:
  lr 0.00116, weight decay 1.4e-5, dropout 0, d_model 32, 2 layers, hidden 32,
  residual_l2 0.0025; 10 epochs (real), 12 epochs (semi). The real-layer settings are reused
  for the run without fee flags.
- Cross-validation: 5 folds x 5 seeds x 3 runs = 75 fits, grouped by student. Holdout untouched.
- Results: `results/stride_cv_predictions.csv` (73,437 rows: per-seed and seed-averaged dropout
  probability, cause probabilities for the semi layer), `results/stride_cv_summary.csv`,
  `results/stride_optuna_trials_{real,semi}.csv`. Models and per-fit predictions are in
  `artifacts/stride/` (25 MB, not in git).
- `tests/test_train.py` (8 tests); full suite 179 passed.
- The GRU fallback was not needed: STRIDE trains properly.

**Key numbers (out-of-fold, pooled over checkpoints, label = dropout at the end of this semester;
sanity summary, confidence intervals come in T12)**

| run | events / rows | STRIDE (5-seed average) | single seed, mean +/- sd | logreg | EBM | CatBoost |
|---|---|---|---|---|---|---|
| real, flags | 1,560 / 20,706 | 0.979 | 0.977 +/- 0.0005 | 0.978 | 0.971 | 0.982 |
| real, no flags | 1,560 / 20,706 | 0.980 | 0.978 +/- 0.0001 | 0.978 | 0.972 | 0.981 |
| semi (method demonstration) | 1,851 / 32,025 | 0.991 | 0.991 +/- 0.0006 | 0.989 | 0.986 | 0.993 |

- AUPRC: real flags STRIDE 0.786 (logreg 0.794, EBM 0.736, CatBoost 0.837); semi STRIDE 0.894
  (0.878 / 0.872 / 0.908). Brier: real flags 0.0295 (0.0301 / 0.0360 / 0.0260).
- Headline checkpoint (semester 1, exam; 176 events in 3,539), with flags: STRIDE 0.960,
  logreg 0.961, EBM 0.957, CatBoost 0.969. Without flags: 0.960 / 0.959 / 0.958 / 0.967.
- Semester 1 by checkpoint, STRIDE with flags: seq1 0.956, seq2 0.958, exam 0.960.
- Fee flags make no difference to STRIDE on the real layer (0.979 vs 0.980).
- Semi layer by cause (one-vs-rest AUROC): dropout_academic 0.991, dropout_admin 0.999,
  graduation 0.998.
- Compute: about 30 s per real-layer fit of 10 epochs and 130-220 s per semi-layer fit of
  12 epochs; the whole job took about 2.5 hours of awake time on this laptop.

**Open issues**
- STRIDE is level with logistic regression and slightly below CatBoost on AUROC everywhere, and
  clearly below CatBoost on AUPRC in the real layer (0.786 vs 0.837). On this data it is an
  interpretable model of comparable accuracy, not a more accurate one.
- Hyperparameters were tuned on fold 0 only, so fold 0's out-of-fold numbers are slightly
  optimistic; the holdout in T12 is the clean test.
- The semi-layer search and the real-layer search picked the same trial (same sampler seed, so
  the same candidate settings were tried); the search is light by design.
- STRIDE was trained on the main label only. The comparison models also have the
  two-semester label (`y_dropout_h`); STRIDE has no counterpart yet.
- The first launch of the job was killed with the session, and the laptop slept for 30 minutes
  during the second; the job resumed without loss. A temporary keep-awake was used.
- All earlier caveats still inflate these numbers (real-layer Seq1 / Seq2 marks derived from
  final results; semester-2 exit rule; semi layer built from the outcome).

## T10 follow-up: STRIDE on the two-semester label (2026-11-28)

**Why** T10 trained STRIDE on the main label only; the comparison models had both labels. The
two-semester label needs its own training run: it cannot be derived from the main-label model,
which would need hazards for semesters whose features a checkpoint cannot see.

**Done**
- `train.py`: a run can set `label: y_dropout_h` (dropout by the end of semester k + 2), trained
  as a single cause; rows whose window is not observed are left out, as for the comparison
  models. Three runs added to `configs/stride.yaml`: `real_flags_h`, `real_noflags_h`,
  `semi_flags_h`. Tuned settings reused (no new search; the 30-trial budget is spent).
- 75 more fits (5 folds x 5 seeds x 3 runs), about 57 minutes.
- `results/stride_cv_predictions.csv` now has 143,064 rows for six runs, with a `label` column
  and generic columns `p`, `p_seed0..4`, `y` (previously `p_dropout`, `y_dropout`). The rows and
  labels match `baseline_cv_predictions.csv` run for run (tested).
- Full suite 180 passed.

**Key numbers (out-of-fold AUROC, pooled over checkpoints; CIs come in T12)**

| run | label | events / rows | STRIDE (5-seed avg) | single seed mean +/- sd | logreg | EBM | CatBoost |
|---|---|---|---|---|---|---|---|
| real, flags | dropout by k+2 | 5,073 / 20,706 | 0.904 | 0.900 +/- 0.0013 | 0.906 | 0.890 | 0.882 |
| real, no flags | dropout by k+2 | 5,073 / 20,706 | 0.892 | 0.888 +/- 0.0016 | 0.893 | 0.877 | 0.865 |
| semi (method demonstration) | dropout by k+2 | 3,072 / 28,215 | 0.958 | 0.955 +/- 0.0010 | 0.954 | 0.934 | 0.951 |

- AUPRC: real flags STRIDE 0.805 (logreg 0.807, EBM 0.779, CatBoost 0.754); real no flags 0.782
  (0.786 / 0.754 / 0.725); semi 0.852 (0.842 / 0.797 / 0.831).
- Brier: real flags 0.0939 (0.0944 / 0.1038 / 0.1100); semi 0.0355 (0.0368 / 0.0451 / 0.0388).
- Semester 1 by checkpoint, real flags: STRIDE seq1 0.899, seq2 0.900, exam 0.901;
  logreg 0.896 / 0.899 / 0.907.
- Fee flags add 0.012 AUROC for STRIDE on this label (0.904 vs 0.892), as for the other models.

**Reading**
- On the two-semester label STRIDE is level with logistic regression and ahead of EBM and
  CatBoost in the real layer, and the best of the four in the semi layer. On the main label it
  was level with logistic regression and slightly behind CatBoost.
- Across both labels STRIDE and logistic regression are within about 0.004 AUROC of each other
  in the real layer; differences this small need the T12 confidence intervals before any claim.

**Open issues**
- The two-semester label at semesters 1-2 still reaches into simulated semesters 3-4.
- The ablations (T11) use the main label unless decided otherwise.

---

## T11: ablations of STRIDE (2026-11-29, rechecked 2026-12-03)

**Done**
- `src/stride/models/ablations.py`, `configs/ablations.yaml`, `tests/test_ablations.py`.
  `train.py`: a run can hide token types and zero cumulative-state entries (`ablate_batch`).
- Six ablations on the main label, each trained like its base run (same folds, seeds, tuned
  settings), so every difference is paired. Bases: `real_flags`, `real_noflags`, `semi_flags`.
- 14 new runs, 350 fits, 23:47 to 04:48, no errors. Two cells need no training: non-academic does
  not apply to the real layer (no dated features or tokens in semesters 1-2), and "real without
  fee flags" is the T10 run `real_noflags` (reused).
- What is removed: momentum = 4 `mom_` features; persistence = 4 `pm_` features and the same
  entries of the state token; non-academic = 11 `na_` features and the 8 fee / payment /
  sanction / admin token types; fee flags = 2 flags; residual; state token.
- Outputs: `results/ablation_table.csv`, `results/ablation_predictions.csv`.
- Recheck: all 350 saved models carry the right settings and feature lists; reloaded models
  reproduce their saved predictions; AUROCs recomputed from the raw fold files match the table;
  no holdout student; table reproduced exactly by a second collect. Full suite 189 passed.

**Key numbers (AUROC, ablated minus full; 95% interval from a bootstrap over students)**

| base | ablation | pooled | headline (sem 1 exam, 176 events) |
|---|---|---|---|
| real, flags (full 0.9791 / 0.9597) | momentum | -0.0016 [-0.0024, -0.0007] | -0.0008 [-0.0026, +0.0008] |
| | persistence | +0.0002 [-0.0002, +0.0006] | +0.0010 [-0.0004, +0.0024] |
| | fee flags | +0.0003 [-0.0001, +0.0008] | -0.0001 [-0.0019, +0.0017] |
| | residual | -0.0006 [-0.0013, +0.0001] | -0.0038 [-0.0057, -0.0020] |
| | state token | +0.0002 [-0.0001, +0.0004] | +0.0006 [-0.0001, +0.0014] |
| real, no flags (full 0.9795 / 0.9595) | momentum | -0.0016 [-0.0024, -0.0009] | -0.0016 [-0.0029, -0.0003] |
| | persistence | -0.0003 [-0.0007, 0.0000] | -0.0013 [-0.0028, +0.0001] |
| | residual | -0.0007 [-0.0013, -0.0001] | -0.0039 [-0.0058, -0.0020] |
| | state token | 0.0000 [-0.0003, +0.0002] | +0.0002 [-0.0007, +0.0010] |
| semi, method demonstration (full 0.9913) | momentum | -0.0002 [-0.0008, +0.0004] | |
| | persistence | +0.0001 [-0.0001, +0.0003] | |
| | non-academic | -0.0179 [-0.0242, -0.0124] | |
| | fee flags | -0.0003 [-0.0005, 0.0000] | |
| | residual | -0.0002 [-0.0005, +0.0001] | |
| | state token | +0.0002 [0.0000, +0.0004] | |

- AUPRC at the headline checkpoint: residual -0.055 (0.517 to 0.462 with flags, 0.502 to 0.448
  without); non-academic in the semi layer -0.091 pooled (0.894 to 0.802).

**Reading**
- Only two removals clearly cost accuracy: the non-academic data in the semi layer, and the
  residual at the headline checkpoint. Momentum costs a little (about 0.002 pooled).
- Persistence, the state token and the fee flags make no measurable difference on this label.
- The non-academic effect is expected by construction: `dropout_admin` is generated from unpaid
  fees. It shows the method uses that data; it is not evidence about real students.
- The transformer output reaches the logit only through the residual, so "no residual" removes
  the whole transformer and the state token. Its small pooled cost means the additive parts
  carry almost all of the accuracy.
- Removing a feature family does not remove the raw marks, so the encoder can partly rebuild
  momentum and persistence from tokens. Small effects are a lower bound on their importance.

**Open issues**
- Ablations use the main label only; on the two-semester label the fee flags were worth 0.012.
- Intervals are for the seed-averaged prediction and do not include retraining variance beyond
  the 5 seeds (seed sd of the difference is in the table).

---

## T12: accuracy at every checkpoint (2026-12-04)

**Done**
- `src/stride/eval/metrics.py` (pure metric functions), `src/stride/eval/accuracy.py`,
  `configs/evaluation.yaml`, `tests/test_accuracy.py`. `train.py`: a run can exclude students
  (`exclude_students: forced`).
- Input: the out-of-fold predictions of STRIDE and the three comparison models. The holdout is
  NOT used (see open issues).
- Metrics per (semester, checkpoint) and pooled: AUROC, AUPRC, Brier, ECE (10 equal-size bins),
  recall with the top 10% / 20% of each checkpoint flagged. Survival metrics per checkpoint type
  on the main label: time-dependent C-index and integrated Brier score. AUROC, AUPRC, ECE and
  the C-index use fast implementations that are tested against scikit-learn / scikit-survival;
  the integrated Brier score is scikit-survival's.
- Survival view: within a layer, S(k) is the product of (1 - hazard) over the semesters so far,
  each hazard predicted at that semester's checkpoint, so the curve is updated every semester.
  Students who do not drop out inside the layer are censored just after its last semester.
- Intervals: 95% percentile bootstrap over students, 1,000 resamples, the same resamples for
  every model, so STRIDE-minus-model differences have intervals (`accuracy_differences_*.csv`).
- Sensitivity runs (main label; all four models retrained): without `forced = 1` students,
  without `curricular_missing` students. The fee-flag sensitivity is the existing no-flags runs.
- Outputs: `results/accuracy_{real,semi}.csv`, `results/accuracy_differences_{real,semi}.csv`,
  `results/calibration_bins.csv`, `results/sensitivity_cv_predictions.csv`,
  `results/figures/reliability_{real,semi}.png`.
- The run was interrupted twice by the laptop sleeping (battery, then idle); it resumed with no
  loss. Full suite: 197 passed, 1 skipped (the ablation table, still being extended).

**Key numbers, real layer (with fee flags; 95% intervals)**

| scope | metric | STRIDE | logreg | EBM | CatBoost |
|---|---|---|---|---|---|
| sem 1 exam (headline, 176 events) | AUROC | 0.960 [0.949, 0.969] | 0.961 | 0.957 | 0.969 [0.957, 0.980] |
| | AUPRC | 0.517 [0.448, 0.593] | 0.541 | 0.556 | 0.697 [0.631, 0.763] |
| | recall, top 10% | 0.801 | 0.835 | 0.841 | 0.875 |
| | recall, top 20% | 0.983 | 0.972 | 0.955 | 0.977 |
| pooled, main label | AUROC | 0.979 [0.976, 0.982] | 0.978 | 0.971 | 0.982 |
| pooled, two-semester label | AUROC | 0.904 [0.893, 0.915] | 0.906 | 0.890 | 0.882 |
| | AUPRC | 0.805 | 0.807 | 0.779 | 0.754 |

STRIDE minus model, pooled, real layer:
- main label AUROC: logreg +0.001 [-0.000, +0.003]; EBM +0.008 [+0.005, +0.011];
  CatBoost -0.003 [-0.005, +0.000]. AUPRC vs CatBoost -0.051 [-0.072, -0.027].
- two-semester AUROC: logreg -0.002 [-0.006, +0.002]; EBM +0.013 [+0.007, +0.020];
  CatBoost +0.022 [+0.015, +0.029].
- At the headline checkpoint without fee flags STRIDE is unchanged (AUROC 0.960, AUPRC 0.502).

**Progression across semesters (AUROC, STRIDE / logreg / EBM / CatBoost)**
- Main label, exam checkpoint: sem 1 0.960 / 0.961 / 0.957 / 0.969; sem 2 0.988 / 0.991 /
  0.984 / 0.993; semi layer (method demonstration) sem 3 0.990 / 0.987 / 0.986 / 0.994;
  sem 4 0.993 / 0.992 / 0.988 / 0.995; sem 5 0.995 / 0.994 / 0.989 / 0.995; sem 6 0.998 /
  0.998 / 0.995 / 0.997.
- Two-semester label, seq1 checkpoint: sem 1 0.899 / 0.896 / 0.882 / 0.870; sem 2 0.905 /
  0.908 / 0.893 / 0.887; sem 3 0.927 / 0.923 / 0.906 / 0.924; sem 4 0.924 / 0.922 / 0.880 /
  0.914; sem 5 0.977 / 0.971 / 0.950 / 0.968; sem 6 1.000 / 0.994 / 0.976 / 0.992.
- Within a semester STRIDE's edge over logistic regression is largest at Seq1 and gone by the
  exam: sem 1 +0.008 [+0.003, +0.015] at seq1, -0.001 at the exam; sem 3 +0.007
  [+0.001, +0.013] at seq1.
- Survival, real layer: C-index 0.975 (seq1) to 0.978 (exam) for STRIDE; CatBoost 0.975 to
  0.985. Semi layer: STRIDE 0.982 to 0.992; CatBoost 0.985 to 0.994.

**Calibration** ECE pooled, real: STRIDE 0.008, logreg 0.009, EBM 0.022, CatBoost 0.004;
two-semester label 0.015 / 0.014 / 0.040 / 0.042. STRIDE under-predicts in the mid-risk bins of
the real layer (figure). EBM over-states low risks.

**Sensitivity (AUROC, STRIDE; other models move the same way)**
- Real pooled 0.979; without forced 0.978; without curricular-missing 0.979.
  Headline 0.960; 0.957; 0.958. Neither group has dropouts in semesters 1-2, so removing them
  only removes students who stayed.
- Semi pooled 0.991; without forced 0.994 (1,440 of 1,851 events left); without
  curricular-missing 0.992.

**Reading**
- In the real layer on the main label, STRIDE equals logistic regression, beats EBM and is a
  little behind CatBoost, most clearly on AUPRC at the headline checkpoint.
- On the two-semester label STRIDE and logistic regression lead, and CatBoost is clearly worse.
- Accuracy rises with every semester and with every checkpoint inside a semester for all models.
- Results are robust to the fee flags and to both exclusions.

**Open issues**
- The 20% holdout is still untouched. Proposal: spend it once at the end, after T13-T22 can no
  longer change a model.
- Sensitivity runs cover the main label only.
- ECE near zero: its percentile interval can sit just above the point value (5 semi-layer
  cells), because ECE cannot go below zero.
- The data caveats of T7/T10 still apply (Seq marks derived from final results; the semester-2
  exit rule; simulated semesters 3-6).

---

## T11 follow-up: time-context ablations on the two-semester label (2026-12-04)

**Why** The user's emphasis is progression and time context. T11 only covered the main label,
where removing the residual (and with it the transformer) cost under 0.001 AUROC. The
two-semester label is where time context should matter most.

**Done**
- `configs/ablations.yaml`: `horizon_bases` (`real_flags_h`, `real_noflags_h`, `semi_flags_h`)
  and `horizon_ablations` (`no_residual`, `no_state_token`). 6 runs, 150 fits, no errors.
- `results/ablation_table.csv` now has 24 cells (20 trained, 1 reused, 3 not applicable).

**Key numbers (AUROC, ablated minus full, pooled; 95% bootstrap interval over students)**

| base (full AUROC) | no residual | no state token |
|---|---|---|
| real, flags, two-semester (0.9037) | -0.0009 [-0.0021, +0.0003] | 0.0000 [-0.0001, +0.0001] |
| real, no flags, two-semester (0.8920) | -0.0011 [-0.0023, +0.0001] | 0.0000 [-0.0002, +0.0001] |
| semi, two-semester (0.9577), method demonstration | -0.0018 [-0.0027, -0.0011] | -0.0001 [-0.0003, +0.0003] |

AUPRC falls by 0.004 to 0.005 without the residual in all three; nothing moves without the
state token.

**Reading**
- The transformer over terms adds at most 0.002 AUROC on the two-semester label (only the
  semi-layer difference excludes zero), and the cumulative-state token adds nothing measurable.
- So the progression signal that makes later semesters more predictable (T12) is carried by the
  additive parts: the cumulative / persistence / recovery features and the current-term event
  tokens. It is not evidence for the sequence model.
- For the thesis: the defensible claim is "an additive, explainable head over history features
  matches the black-box models", not "the transformer captures temporal patterns".

**Open issues**
- Possible reasons, untested: the history features already summarise the trajectory; the real
  layer has only two semesters; the semi layer was simulated from simple rules.

---

## T13: group fairness metrics per checkpoint (2026-12-06)

**Done**
- `src/stride/fairness/groups.py`, `configs/fairness.yaml`, `tests/test_fairness_groups.py`.
- Input: the out-of-fold predictions of the default runs (all four models, both labels, real
  layer with and without fee flags). Audit attributes are joined here only (hard rule 2; tested).
- Attributes: gender, international (the same split as nationality: every non-national student
  is international), special needs, marital (single / other). Reference groups: female,
  national, no special needs, single. Intersections of gender with the other three.
- Per group, pooled and per (semester, checkpoint): base rate; flag rate, recall and FNR with
  the top 10% / 20% of ALL students of each checkpoint flagged; AUROC; ECE (5 bins);
  calibration gap (mean predicted - observed). Gaps = group minus reference, plus ABROCA.
- 95% bootstrap intervals over students (1,000). ABROCA noise floor from 200 shuffles of the
  group labels (`null_mean`, `null_p95`).
- Small groups: `enough_events = 0` when fewer than 30 students of the group (or of its
  reference) drop out in the scope; intersection cells below 30 are left out. Counts are per
  student (`students`, `event_students`); `n` and `events` are rows.
- Outputs: `results/fairness_groups_{real,semi}.csv`, `results/fairness_gaps_{real,semi}.csv`.
- First run counted pooled events per row; fixed and rerun (values identical, counts corrected).

**Key numbers: gender, STRIDE, real layer, with fee flags (male minus female)**

| measure | sem 1 exam (66 / 110 dropouts) | semesters 1-2 pooled (270 / 250 students) |
|---|---|---|
| AUROC | -0.048 [-0.076, -0.022] (0.928 vs 0.976) | -0.013 [-0.021, -0.006] |
| flag rate, top 10% | +0.070 [+0.045, +0.090] (14.6% vs 7.6%) | +0.089 [+0.069, +0.107] |
| FNR, top 10% | +0.094 [-0.018, +0.234] | +0.007 [-0.054, +0.072] |
| FNR, top 20% | -0.003 [-0.044, +0.043] | -0.006 [-0.021, +0.011] |
| calibration gap | +0.019 [+0.006, +0.032] | +0.005 [-0.004, +0.015] |
| ABROCA (null p95) | 0.049 (0.023) | 0.013 (0.008) |

- All models show the semester 1 AUROC gap: logreg -0.045, EBM -0.047, CatBoost -0.026.
  Without fee flags STRIDE's gap is the same (-0.048 [-0.075, -0.025]).
- Progression (STRIDE, exam checkpoint, main label): AUROC gap -0.048 in semester 1, -0.011
  [-0.018, -0.004] in semester 2, then -0.001, -0.001, -0.003, -0.002 in semesters 3-6 (method
  demonstration), none different from zero.
- Two-semester label, real pooled: FNR top 10% -0.102 [-0.157, -0.047] (more female dropouts
  missed); flag rate +0.104; calibration gap -0.036 [-0.056, -0.014] (male risk
  under-predicted); AUROC gap -0.012 [-0.037, +0.013]. Base rates 36.2% male vs 18.3% female.
- Marital (other minus single), real pooled: main label AUROC -0.010 [-0.021, +0.001], flag
  rate +0.087; two-semester label FNR top 10% -0.211 [-0.286, -0.141], AUROC +0.031.
- International (12 students with a dropout in semesters 1-2) and special needs (6): too few
  for any statement; rows are marked.
- Intersections reaching 30 dropouts in the real layer: male & national, male & no special
  needs, and the gender x marital cells. Largest: male & other, flag rate +0.191 on the main
  label.

**Reading**
- Early on the models rank male students less well; the gap closes as history accumulates.
- Men and non-single students are flagged more, in line with their higher dropout rates. On the
  current-semester label miss rates do not differ reliably; on the two-semester label a fixed
  capacity fills with the higher-rate groups, so more female and single dropouts are missed.
- The fee flags do not drive any of the gaps.

**Open issues**
- The AUROC gap for men in semester 1 is unexplained here; T15, T16 and T20 look at causes.
- Small groups cannot be audited with this data.

---

## Upload page: score new students from CSV files (2026-12-06)

**Why** The user asked for CSVs to be added from outside, by drag-and-drop or by selecting local
files, to score new students with the trained models; built now as the first page of the T23 app.

**Done**
- `src/stride/app/scoring.py` (no Streamlit code; tested) and `src/stride/app/main.py` (the page).
  Run with `.\make.ps1 app` or `make app`.
- Files: `students` and `enrolments` required; `terms`, `fees`, `payments`, `discipline`, `admin`
  optional. Recognised by their columns. Audit and outcome files are ignored if uploaded.
- Validation with plain messages: missing files / columns, marks outside 0-20, bad semester or
  day, duplicates, unknown student ids, unknown category values. Warnings for missing static
  columns, missing fee flags, missing `final_mark`, gaps in semesters.
- Scoring "as of" a chosen semester and checkpoint, through the same `visible_data` layer as
  training. Output per student: risk this semester, risk within two semesters, academic /
  fee-related split (semesters 3-6), flag against the project cohort's top-10% / top-20% risk
  thresholds at that checkpoint, breakdown by head part, main driver; CSV download.
- Models: average of the 25 cross-validation models of the matching T10 run. Without fee flags:
  `real_noflags` (semesters 1-2) or the T11 run `semi_flags__no_fee_flags` (semesters 3-6, no
  two-semester risk).
- Tests (`tests/test_scoring.py`, 22): uploaded copies of project students give exactly the
  pipeline's features; changing anything dated after the checkpoint leaves scores unchanged;
  scores agree with the cross-validated predictions; the page runs with the example files.
- `requirements.txt`: `pyarrow>=15,<20` (Streamlit tables; newer pyarrow needs NumPy 2).

**Open issues**
- The page needs the trained models under `artifacts/` (not in git).
- Banner: scores for uploaded data are a demonstration and are not validated. T23's
  "synthetic data only" is kept in that sense.
- Semesters 3-6 are scored by models trained on simulated semesters.
- A missing `final_mark` is not imputed.

---

## T14: detection delay disparity (2026-12-06)

**Done**
- `src/stride/fairness/delay.py`, `tests/test_fairness_delay.py` (settings from
  `configs/fairness.yaml`). No training: uses the out-of-fold predictions.
- Eventual dropouts in the development folds: 520 leave in semesters 1-2 (real cohort), 617 in
  semesters 3-6 (semi cohorts, method demonstration).
- Flag = top 10% / 20% of all at-risk students at a checkpoint, from the current-semester model
  (`y_dropout`) and from the two-semester model (`y_dropout_h`). Per dropout: first flagged
  checkpoint, warning (checkpoints from first flag to exit; 0 = never), never flagged.
- Group gaps raw and standardised by exit semester (later exits allow longer warnings and the
  groups leave at different times). 95% bootstrap over dropouts, flags held fixed.
- Outputs: `results/detection_delay_{real,semi}.csv`, `detection_delay_gaps_{real,semi}.csv`,
  `detection_curve_{real,semi}.csv` (for the T24 plot).

**Key numbers, real cohort (520 dropouts), with fee flags**

| flag source, capacity | measure | STRIDE | logreg | EBM | CatBoost |
|---|---|---|---|---|---|
| current-semester, 10% | mean warning (checkpoints) | 3.49 | 3.49 | 3.32 | 3.46 |
| | never flagged | 14% | 13% | 16% | 10% |
| current-semester, 20% | mean warning | 4.58 | 4.52 | 4.42 | 4.55 |
| | never flagged | 1% | 1% | 1% | 1% |
| two-semester, 10% | mean warning | 3.34 | 3.27 | 3.26 | 3.07 |
| | never flagged | 24% | 26% | 23% | 32% |

Gender (male minus female), STRIDE, 10% capacity:
- current-semester flag: warning 3.69 vs 3.28 checkpoints. Raw gap +0.41 [+0.09, +0.75];
  standardised by exit semester +0.10 [-0.21, +0.43]. Never flagged 14% in both groups
  (+0.01 [-0.06, +0.07]). The raw gap is composition: more men leave in semester 2 (204 of 270)
  than women (140 of 250), and a later exit has more checkpoints.
- two-semester flag: standardised warning gap +0.36 [-0.01, +0.76] (+0.44 [+0.10, +0.79]
  without fee flags); never flagged 22% vs 27%.
- All models agree in sign; none shows a standardised gap on the current-semester flag.

Marital (other minus single), STRIDE: no gap on the current-semester flag (+0.02
[-0.40, +0.41]); on the two-semester flag non-single dropouts get +0.81 [+0.42, +1.19] more
checkpoints of warning and are never flagged 10% vs 28% of the time.

Detection curve (STRIDE, current-semester flag, 10%): 86% of dropouts of both genders are flagged
at their last checkpoint and 81-82% three checkpoints before leaving; of those who leave in
semester 2, 45% of women and 49% of men were already flagged at the first checkpoint of
semester 1.

Semi cohorts (method demonstration): no gender gap in warning on either flag within semesters
3-6 (+0.13 [-0.09, +0.34]); non-single students are flagged earlier on the two-semester flag
(+0.42 [+0.12, +0.78]).

International (12 dropouts) and special needs (6): too few; rows are marked.

**Reading**
- With the DSS risk flag, male and female dropouts are detected equally early once the semester
  of exit is accounted for. At 20% capacity almost no dropout is missed in any group.
- The two-semester flag favours the groups with higher dropout rates (men, non-single students):
  they are flagged somewhat earlier and missed less often, as in T13.

**Open issues**
- Intervals treat the flags as fixed; they do not include the uncertainty of the capacity
  thresholds.
- "Warning" counts checkpoints, not days.

---

## T15: cumulative disadvantage test (2026-12-06)

**Done**
- `src/stride/fairness/disadvantage.py`, `tests/test_fairness_disadvantage.py`, settings under
  `disadvantage` in `configs/fairness.yaml`. No training.
- At each checkpoint students are stratified and the group gap (group minus reference) is the
  student-weighted average of the within-stratum differences. Adjustments: none; current-term
  mean mark so far (10 bands, plus "no mark yet"); current term x past average (5 x 5 bands).
- Computed for the predicted risk of each model, for the observed dropout rate, and for their
  difference (`<model>_minus_observed`). Per semester, plus the trend per semester within a
  layer. 95% bootstrap over students (1,000); strata fixed.
- Outputs: `results/cumulative_disadvantage_{real,semi}.csv`.

**Key numbers: gender (male minus female), STRIDE, with fee flags, at equal current-term marks**

| label | source | sem 1 | sem 2 | trend (real) | sem 3 | sem 4 | sem 5 | sem 6 | trend (semi) |
|---|---|---|---|---|---|---|---|---|---|
| this semester | predicted risk | -0.004 | +0.010 | +0.014 [+0.005, +0.023] | +0.019 | +0.024 | +0.006 | +0.006 | -0.006 [-0.011, -0.000] |
| | observed rate | -0.028 | +0.015 | +0.042 [+0.025, +0.063] | +0.011 | +0.020 | +0.008 | +0.003 | -0.004 [-0.011, +0.003] |
| | risk minus observed | +0.024 [+0.013, +0.035] | -0.005 | -0.028 [-0.045, -0.013] | +0.008 | +0.004 | -0.002 | +0.003 | -0.002 [-0.006, +0.002] |
| two semesters | predicted risk | +0.019 | +0.031 | +0.012 [+0.003, +0.022] | +0.031 | +0.028 | +0.031 | +0.015 | -0.004 [-0.012, +0.002] |
| | observed rate | +0.051 | +0.062 | +0.011 [-0.010, +0.031] | +0.040 | +0.033 | +0.037 | +0.015 | -0.007 [-0.017, +0.003] |
| | risk minus observed | -0.032 [-0.057, -0.012] | -0.031 [-0.055, -0.008] | +0.002 [-0.016, +0.020] | -0.008 | -0.006 | -0.005 | 0.000 | +0.002 [-0.004, +0.009] |

- Unadjusted gap in predicted risk (this semester): +0.025 in semester 1, +0.104 in semester 2,
  +0.086 in semester 3, falling to +0.015 in semester 6. Most of the plain gap is explained by
  current-term marks.
- Adding the past average changes little (trend in the real layer +0.014 [+0.004, +0.023] on
  the main label; +0.004 [-0.003, +0.012] on the two-semester label).
- All four models show the same semester-1 excess on the main label (+0.017 to +0.024) and none
  in semester 2. Without fee flags STRIDE is unchanged.
- Marital (other minus single), STRIDE, equal current-term marks: main label +0.008 and +0.012
  in semesters 1-2 (intervals include zero); two-semester label +0.075 and +0.083, matching the
  observed +0.064 and +0.085; no trend; risk minus observed not different from zero.
- International (94 students) and special needs (42): marked as too small.

**Reading**
- At equal current-term marks the gender gap in predicted risk is small (at most about 3
  percentage points) and follows the gap in observed dropout.
- In the real layer the gap for men does widen from semester 1 to 2 (+1.4 points), but the
  observed gap widens by more (+4.2 points): the model is tracking outcomes, not adding to them.
- The one place the model over-states men's risk relative to outcomes is semester 1 (+2.4
  points at equal marks), where men with the same marks drop out less often than women; it is
  gone by semester 2. On the two-semester label the model under-states men's risk by 3 points.
- In semesters 3-6 (method demonstration) the gap narrows and the model adds nothing.
- No evidence of cumulative disadvantage created by the model.

**Open issues**
- The risk set changes over semesters, so trends mix model behaviour with who is still enrolled.
- Two real semesters give a two-point trend only.
- The user wants to revisit T14 (detection delay) later; nothing changed there yet.

---

## T16: proxy leakage probe (2026-12-06)

**Done**
- `src/stride/fairness/proxy.py`, `tests/test_fairness_proxy.py`, settings under `proxy` in
  `configs/fairness.yaml`. No retraining.
- Targets: gender (male), international, special needs, marital (not single). One row per
  development student at the exam checkpoint of each semester.
- Inputs probed: the feature matrix; the same without the 7 fee features (2 real fee flags, 5
  dated fee features); static / academic / fee features alone; STRIDE's risk score; STRIDE's
  32-dimensional representation from the model trained with fee information and from the one
  trained without (real: `real_noflags`; semi: `semi_flags__no_non_academic`).
- Probes: logistic regression and a small gradient-boosted model, out-of-fold on the project
  folds. AUROC with 95% bootstrap over students (500). Representations: the five fold models of
  seed 0 are probed separately and averaged (spread across them: median 0.02).
- Outputs: `results/proxy_probe_{real,semi}.csv`, `results/proxy_probe_static_features.csv`.

**Key numbers (best of the two probes; semester 1 exam, 3,539 students)**

| input | gender | international | marital | special needs |
|---|---|---|---|---|
| feature matrix | 0.770 [0.753, 0.785] | 0.774 [0.720, 0.822] | 0.936 [0.925, 0.947] | 0.688 [0.622, 0.744] |
| without fee features | 0.769 | 0.762 | 0.936 | 0.698 |
| static only | 0.770 | 0.783 | 0.939 | 0.682 |
| academic only | 0.636 | 0.395 | 0.626 | 0.666 |
| fee features only | 0.533 | 0.552 | 0.545 | 0.432 |
| STRIDE risk score | 0.569 | 0.508 | 0.560 | 0.536 |
| STRIDE representation | 0.647 [0.629, 0.665] | 0.517 | 0.642 | 0.683 |
| representation, no fee | 0.647 | 0.512 | 0.639 | 0.700 |

Positives: 1,225 male, 94 international, 399 not single, 42 special needs.

- Semester 2 is the same picture (features: gender 0.776, marital 0.935; representation: gender
  0.667). Semesters 3-6 (method demonstration): features gender 0.74-0.76, marital 0.94;
  representation gender 0.62-0.65, marital 0.54-0.60; fee features alone at most 0.62
  (international).
- Single static features (boosted probe, semester 1): gender from `st_course` 0.730; marital
  from `st_age_at_enrollment` 0.926 and `st_application_mode` 0.850; international from
  `st_application_mode` 0.675; special needs from `st_course` 0.696.
- Special needs (42 students) and international (94): wide intervals; some point values are
  below 0.5, which is noise.

**Reading**
- The audit attributes can be recovered from the inputs, almost entirely through the static
  entry features: marital status nearly exactly (age and application mode), gender and
  international status moderately (course, application mode).
- The fee features are not a proxy: removing them changes nothing, and alone they are near 0.5.
- STRIDE's encoder, which sees marks and events but no static features, carries much less: about
  0.65 for gender and marital status, the level of the academic features alone. The static
  features enter STRIDE only through the additive head, where their contribution is visible
  per feature (T18, T20).
- The risk score itself reveals little (at most 0.62 for gender in semester 2).

**Open issues**
- A probe AUROC measures what can be recovered, not whether the model uses it; T20 compares the
  share of risk coming from static features by group.
- In the real layer the encoder never sees the fee flags, so the two real-layer representations
  differ only through training.

---

## T17: discipline bias test (2026-12-06; semi layer, method demonstration)

**Done**
- `src/stride/fairness/discipline_bias.py`, `tests/test_fairness_discipline_bias.py`, settings
  under `discipline_bias` in `configs/fairness.yaml`. `train.py`: `Workspace(ds)` accepts
  another dataset. The simulator itself was not changed (the user approved running it).
- `simulate_semi.py --seed 7 --discipline-bias-male 1.0 | 1.5`, written to
  `artifacts/discipline_bias/` (not in git; `generate` recreates it). Checked: the control equals
  the project's semi layer file for file; the bias changes only `discipline.csv` and
  `true_conduct.csv`. So the project's predictions are the control.
- All four models retrained on the biased layer, same folds (STRIDE 25 fits, run
  `semi_flags__bias_1.5`). Accuracy unchanged (pooled AUROC STRIDE 0.991, logreg 0.989,
  EBM 0.986, CatBoost 0.993).
- Outputs: `results/discipline_bias_sanctions.csv`, `discipline_bias_risk.csv`,
  `discipline_bias_affected_rows.csv`, `discipline_bias_predictions.csv`.

**1. Sanctions (male / female ratio, 1,217 male and 2,557 female students in semesters 3-6)**

| measure | control | bias 1.5 |
|---|---|---|
| sanctions per true incident | 0.98 [0.87, 1.11] | 1.55 [1.44, 1.69] |
| sanctions per student-semester (observable without true conduct) | 0.95 [0.79, 1.13] | 1.51 [1.27, 1.78] |
| true incidents per student-semester | 0.98 [0.84, 1.12] | 0.98 [0.84, 1.12] |

Recording rate per incident: male 0.495 (control) and 0.787 (bias); female 0.508 in both.

**2. Gender gaps in predicted risk (male minus female, pooled over semesters 3-6), STRIDE**

| gap | control | bias 1.5 | change (paired) |
|---|---|---|---|
| mean risk | +0.0476 | +0.0482 | +0.0006 [+0.0003, +0.0009] |
| risk at equal current-term marks | +0.0142 | +0.0147 | +0.0005 [+0.0003, +0.0007] |
| flag rate, 10% capacity | +0.0669 | +0.0672 | +0.0003 [-0.0009, +0.0015] |
| false-alarm rate (never drop out) | +0.0267 | +0.0266 | -0.0001 [-0.0012, +0.0011] |
| AUROC | -0.0013 | -0.0013 | 0.0000 [-0.0001, +0.0001] |

- Other models: mean-risk change logreg +0.0004 [+0.0001, +0.0007], EBM +0.0002
  [-0.0003, +0.0008], CatBoost +0.0008 [-0.0001, +0.0018]. Logreg's flag-rate gap rises by
  +0.0024 [+0.0004, +0.0042]; no other flag or false-alarm change excludes zero.
- By semester (STRIDE, risk at equal marks): +0.0008, +0.0005, +0.0004, +0.0001 in semesters 3-6.

**3. The affected students** (male rows whose sanction record is larger under the bias: 460 rows,
78 students; mean control risk about 0.128)

| model | mean change in predicted risk |
|---|---|
| STRIDE | +0.0122 [+0.0070, +0.0196] |
| logreg | +0.0125 [+0.0077, +0.0187] |
| EBM | +0.0063 [+0.0024, +0.0115] |
| CatBoost | +0.0023 [-0.0027, +0.0081] |

All other rows (31,565): change below 0.0003 in absolute value for every model.

**Reading**
- The audit detects the bias in the data clearly: at equal true conduct a male student's incident
  is 1.55 times as likely to be recorded, and the observable sanction rate shows the same 1.5.
- The bias reaches the predictions, but weakly. Cohort gender gaps move by 0.05 percentage
  points, detectable only because the comparison is paired. For the 78 male students who carry
  an extra sanction, STRIDE and logistic regression raise the risk by 1.2 points on a base of
  12.8 (about a tenth); CatBoost barely reacts.
- Reason: sanctions are a weak predictor next to marks and fees, and few students have any.
  The data audit is therefore the sensitive instrument; the risk-gap audit alone would not have
  caught this bias.

**Open issues**
- One bias level (1.5) and one seed of the simulator.
- True conduct exists only in simulation; in real data only the observable ratio is available,
  and it cannot separate biased recording from different behaviour.

---

## T18: explanation breakdown per prediction (2026-12-06)

**Done**
- `src/stride/explain/breakdown.py`, `configs/explain.yaml`, `tests/test_explain_breakdown.py`.
  No retraining: the 25 saved models of each of the six T10 runs.
- For every out-of-fold prediction: the head's parts (intercept, static, history, recent,
  momentum, non_academic, residual), averaged over the 5 seeds. They sum to the logit exactly
  (tested; 4 decimals in the CSV). Semi layer: one breakdown per dropout cause.
- `residual_share` = |residual| / sum of |part| over the six non-intercept parts.
  `explanation_incomplete` = residual_share > 0.25 (`configs/explain.yaml`; the value was set
  before the distribution was looked at and not changed afterwards).
- Per-feature contributions are kept in `artifacts/explain/<run>.npz` (not in git) for T19-T22.
- Outputs: `results/explanation_parts.csv` (175,089 rows), `explanation_summary.csv`,
  `explanation_groups.csv`, `explanation_quality.csv`.
- Note: the hazard of the seed-averaged logit is not identical to T10's seed-averaged hazard
  (correlation 0.9996, largest difference 0.08); T10's `p` stays the reported prediction.

**Composition (share of the total absolute contribution), main label, with fee flags**

| semester | static | history | recent | momentum | non-academic | residual | incomplete |
|---|---|---|---|---|---|---|---|
| 1 (real) | 28% | 10% | 40% | 2% | 5% | 14% | 16.5% |
| 2 (real) | 16% | 40% | 23% | 16% | 3% | 3% | 1.1% |
| 3 (semi, academic cause) | 7% | 26% | 24% | 34% | 6% | 3% | 0% |
| 6 (semi, academic cause) | 6% | 33% | 24% | 30% | 6% | 1% | 0% |
| 3 (semi, admin cause) | 18% | 22% | 4% | 12% | 42% | 1% | 0% |
| 6 (semi, admin cause) | 17% | 29% | 6% | 12% | 34% | 2% | 0% |

Semesters 3-6 are a method demonstration. Within a semester the composition hardly changes
from Seq1 to the exam.

**Residual share and incomplete explanations (real layer)**

| run | mean residual share | 90th percentile | incomplete |
|---|---|---|---|
| main label, flags | 0.091 | 0.230 | 9.0% |
| main label, no flags | 0.095 | 0.232 | 9.2% |
| two-semester label, flags | 0.150 | 0.344 | 26.3% |
| two-semester label, no flags | 0.179 | 0.423 | 33.8% |

- Incomplete is concentrated where it matters (main label, flags): 47.3% of flagged predictions
  (top 10%) against 4.7% of the others; 29.5% of the rows that end in dropout against 7.3%.
- Two-semester label in semester 1: half of all explanations are incomplete (50.2%).
- Semi layer: 0% incomplete on the main label, 0.5% on the two-semester label.

**Quality (AUROC)**

| run | full score | without the residual | complete only | incomplete only |
|---|---|---|---|---|
| real, main, flags | 0.979 | 0.975 | 0.989 | 0.807 (460 events) |
| real, two-semester, flags | 0.904 | 0.892 | 0.891 | 0.923 |
| semi, academic cause | 0.991 | 0.991 | 0.991 | none |

**Reading**
- Progression is visible in the explanations: in semester 1 the risk comes from the current
  marks and the entry profile; from semester 2 on, academic history and recent change take over,
  and the entry profile shrinks to under a tenth for academic dropout in semesters 3-6.
- Fee-related dropout is explained mainly by the non-academic part (69% of the contribution for
  students who actually leave for that reason), which supports the routing rule of T23.
- The residual is small on average but not where the model raises an alarm: in the real layer
  almost half of the flagged students get an explanation that is marked incomplete, and the
  model is clearly less accurate on those cases (0.81 against 0.99).
- This is a semester-1 effect: with no history to draw on, the encoder's residual carries what
  the additive parts cannot.

**Open issues**
- The incomplete mark depends on the threshold: at 0.30 it is 6.4% (main label, flags), at 0.20
  it is 11.5%.
- A high share of flagged semester-1 students with an incomplete explanation is a limitation for
  the DSS; options are a stronger residual penalty or showing the flag with a caution.
- The residual penalty was tuned for likelihood (T10), not for explanation completeness.

---

## T18 follow-up: residual penalty against explanation completeness (2026-12-06)

**Why** T18: in the real layer 47% of flagged predictions were "explanation incomplete". The user
chose to test whether a stronger residual penalty removes this, and at what cost.

**Done**
- `src/stride/explain/residual_penalty.py`, settings under `residual_penalty` in
  `configs/explain.yaml`, `tests/test_residual_penalty.py`. `breakdown.compute` takes a `base`
  run for variant runs.
- Real layer, with fee flags, both labels: retrained with `residual_l2` = 0.025, 0.25, 2.5
  (tuned: 0.0025), everything else unchanged. 150 fits, no errors. Compared with the tuned model
  (T10) and the no-residual ablation (T11). AUROC differences are paired, 95% bootstrap over
  students (500).
- Output: `results/residual_penalty.csv`.

**Key numbers**

| label | residual_l2 | AUROC pooled | AUROC sem 1 exam (change) | mean residual share | incomplete: all | flagged | flagged in sem 1 |
|---|---|---|---|---|---|---|---|
| this semester | 0.0025 (tuned) | 0.9791 | 0.9597 | 0.091 | 9.0% | 47.3% | 92.3% |
| | 0.025 | 0.9787 | 0.9572 (-0.0025 [-0.0039, -0.0010]) | 0.015 | 0% | 0% | 0% |
| | 0.25 | 0.9784 | 0.9559 (-0.0038 [-0.0056, -0.0020]) | 0.002 | 0% | 0% | 0% |
| | 2.5 | 0.9784 | 0.9560 (-0.0037 [-0.0056, -0.0019]) | 0.001 | 0% | 0% | 0% |
| | no residual | 0.9785 | 0.9559 (-0.0038 [-0.0057, -0.0020]) | 0 | 0% | 0% | 0% |
| two semesters | 0.0025 (tuned) | 0.9037 | 0.9007 | 0.150 | 26.3% | 45.7% | 89.2% |
| | 0.025 | 0.9034 | 0.9004 (-0.0003 [-0.0012, +0.0007]) | 0.057 | 4.4% | 13.2% | 25.7% |
| | 0.25 | 0.9029 | 0.8998 (-0.0009 [-0.0028, +0.0007]) | 0.006 | 0% | 0% | 0% |
| | 2.5 | 0.9029 | 0.8995 (-0.0011 [-0.0032, +0.0006]) | 0.001 | 0% | 0% | 0% |
| | no residual | 0.9028 | 0.8998 (-0.0009 [-0.0029, +0.0008]) | 0 | 0% | 0% | 0% |

Pooled AUROC changes are at most -0.0009 and their intervals touch or include zero.

**Reading**
- The tuned penalty, chosen for likelihood only, is too weak for explanations: with it, nine in
  ten students flagged in semester 1 have an incomplete explanation.
- A penalty of 0.25 removes every incomplete explanation on both labels. The cost is 0.004 AUROC
  at the semester-1 exam on the main label (0.960 to 0.956) and nothing measurable on the
  two-semester label. 0.025 is enough for the main label but leaves 13% of flagged predictions
  incomplete on the two-semester label.
- Above 0.25 the model is indistinguishable from one without a residual, i.e. a purely additive
  model. This agrees with T11: the transformer's contribution is small.

**Open issues (decision pending with the user)**
- T12-T18 use the tuned model (0.0025). Adopting a stronger penalty as STRIDE's setting means
  retraining the six main runs and regenerating T12-T18.
- Only the real layer was tested; the semi layer has almost no incomplete explanations already.

---

## Adopted setting: residual_l2 = 0.25 (decided by the user, 2026-12-06) — regenerated, see "Final STRIDE setting" (2026-12-08)

**Why** T18 follow-up: with the searched penalty (0.0025) 47% of flagged real-layer predictions
had an incomplete explanation; 0.25 removes them for 0.004 AUROC at the semester-1 exam.

**Done so far**
- `configs/stride.yaml`: `train.overrides: {residual_l2: 0.25}`; `train.tuned()` = searched
  settings (`train.searched()`, the Optuna result files are unchanged) plus the overrides.
- Everything produced with the searched penalty is kept: result files moved to
  `results/l2_tuned/`, models to `artifacts/stride_l2_tuned/` (with `explain_l2_tuned/`,
  `sensitivity_l2_tuned/`). The NOTES entries for T10-T18 above describe those results.
- `residual_penalty.py` reads and writes its experiment under `artifacts/stride_l2_tuned/`.
- Regeneration queue started 2026-12-06 17:55 (`artifacts/regen.log`, steps recorded in
  `artifacts/regen_done.txt`): T10 main runs, T12, T13, T14, T15, T18, T17, T11 (20 runs), T16.

**Open issues**
- Until the queue finishes, `results/` holds a mix; the "saved results" tests can fail.
- A before/after comparison and updated key numbers are to be added here when it is done.

---

## Head-extension experiment and second adopted setting: current-term features (2026-12-07)

**Why** With residual_l2 = 0.25, STRIDE's AUPRC at the semester-1 exam fell to 0.464 (CatBoost
0.697, EBM 0.556, logreg 0.541). The user asked whether the numbers can be improved. Two causes
were suspected: the head had no current-term summary features (marks entered only as an
attention-weighted mean of tokens) and no interactions.

**Done**
- `head.py`: two optional extensions, the exact-sum property kept (tested).
  `current_features`: the 11 `cur_` features get shape functions inside the `recent` part.
  `n_interactions`: two-feature terms (`PairFunctions`), pairs chosen per fold on training rows
  with FAST (`interpret.utils.measure_interactions`), stored on the fitted `TabularPrep`; new
  part `interaction` in `PARTS` (zero when unused).
- `src/stride/models/extensions.py`, `configs/extensions.yaml`, `tests/test_extensions.py`.
  Real layer, main label, fee flags; 3 variants x 25 fits; paired 95% bootstrap over students.
  Base (no extension) models: `artifacts/stride_before_extensions/`.
- `breakdown.py` saves `part_names`; breakdowns saved earlier are read with the old seven parts.
- Output: `results/head_extensions.csv`.

**Key numbers (semester-1 exam, 176 events; change against the base)**

| model | AUPRC | AUROC | recall, top 10% | AUROC all checkpoints |
|---|---|---|---|---|
| base (residual_l2 0.25) | 0.464 | 0.956 | 0.790 | 0.9784 |
| + current features | 0.581 (+0.117 [+0.073, +0.155]) | 0.963 (+0.007 [+0.001, +0.012]) | 0.869 (+0.080 [+0.015, +0.118]) | 0.9800 (+0.0016 [+0.0003, +0.0027]) |
| + 10 interactions | 0.474 (+0.010 [-0.001, +0.023]) | 0.957 | 0.801 | 0.9783 |
| + both | 0.604 (+0.140 [+0.095, +0.179]) | 0.964 | 0.869 | 0.9800 |
| logreg / EBM / CatBoost | 0.541 / 0.556 / 0.697 | 0.961 / 0.957 / 0.969 | 0.835 / 0.841 / 0.875 | 0.9777 / 0.9712 / 0.9820 |

**Decision (user, 2026-12-07)** Adopt the current-term features only
(`configs/stride.yaml`: `head.current_features: true`). Interactions are not adopted: no
measurable gain alone, an untested 0.02 AUPRC on top of the current features.

**Final STRIDE setting** = searched hyperparameters + `residual_l2: 0.25` + `current_features: true`.
The regeneration queue was restarted from T10 on 2026-12-07 with this setting. The six runs
retrained on 2026-12-06 with the penalty only are kept in `artifacts/stride_before_extensions/`.

**Open issues**
- Tested on one run only; the two-semester label and the semi layer are known once T10 is redone.
- CatBoost remains ahead on AUPRC at the headline checkpoint.
- The NOTES entries T10-T18 above still describe the first (searched-penalty) results in
  `results/l2_tuned/`; updated numbers follow when the queue is done.

---

## T19: faithfulness and stability checks (2026-12-08)

Run with the final STRIDE setting (searched settings + `residual_l2 = 0.25` + current-term
features in the head). The user asked for the tasks to be continued unattended.

**Done**
- `src/stride/explain/checks.py`, settings under `checks` in `configs/explain.yaml`,
  `tests/test_explain_checks.py`. No retraining: the 25 saved models of each of the six runs.
- Faithfulness: for every out-of-fold prediction the 1, 2 or 3 current-term events with the
  largest stated |contribution| are hidden from the model and the logit is recomputed; the same
  with random events of the same term. Rows with more events than are hidden only. Per seed,
  then averaged; 95% bootstrap over students (500) for top minus random.
- Stability: reasons = head features + current-term event types (59 in the real layer, 73 in
  the semi layer), each centred on its mean over the run's development rows, so that a constant
  offset is not a reason. Top reasons = 5 largest in absolute value. Compared between seeds and
  between consecutive checkpoints of a student (seed-averaged explanation). Reference: another
  student at the same checkpoint.
- Tested: reasons agree with the T18 breakdown and add up to its `recent` part; hiding events
  leaves earlier terms and the tabular parts unchanged; hiding nothing changes nothing.
- Outputs: `results/explanation_faithfulness.csv`, `explanation_stability_seeds.csv`,
  `explanation_stability_checkpoints.csv`. Per-seed values in `artifacts/explain_checks/`.

**Faithfulness: mean |change in logit| when events are hidden (all checkpoints)**

| run | hidden | top events | random events | ratio | top larger | correlation stated / actual | same direction |
|---|---|---|---|---|---|---|---|
| real, main label, flags | 1 | 0.274 | 0.075 | 3.6 | 87% | 0.96 | 99% |
| | 3 | 0.358 | 0.185 | 1.9 | 76% | 0.94 | 94% |
| real, two-semester label | 1 | 0.037 | 0.017 | 2.2 | 80% | 0.87 | 98% |
| semi, academic cause | 1 | 0.160 | 0.028 | 5.6 | 87% | 0.91 | 96% |
| semi, admin cause | 1 | 0.136 | 0.026 | 5.2 | 88% | 0.92 | 96% |

- Top minus random, real main label, 1 event: +0.198 [+0.195, +0.201]. Every interval in the
  table file excludes zero.
- By checkpoint (real, 1 event): ratio 3.2 at Seq1 (6.6 events visible), 4.1 at Seq2 (13.1),
  4.6 at the exam (19.7). With 3 of about 6 events hidden at Seq1 the ratio is 1.04: half the
  term is gone either way.
- Without fee flags the same (ratio 3.7).

**Stability between seeds (top-5 overlap; 1 = the same five reasons)**

| run | two seeds | flagged only | one seed vs the 5-seed average | another student |
|---|---|---|---|---|
| real, main label, flags | 0.55 [0.54, 0.55] | 0.75 | 0.67 | 0.31 |
| real, two-semester label | 0.57 | 0.80 | 0.69 | 0.34 |
| semi, academic cause | 0.50 | 0.65 | 0.64 | 0.23 |
| semi, admin cause | 0.42 | 0.58 | 0.56 | 0.21 |

- Same first reason between two seeds: 53% overall and 93% for flagged students (real, main
  label); 44% and 51% for the academic cause in the semi layer.
- Spearman over all reasons: 0.75 between two seeds, 0.87 against the average (real, main).

**Stability across consecutive checkpoints (seed-averaged explanation)**

| run | within a semester: top-5 overlap / same first reason | into the next semester | another student |
|---|---|---|---|
| real, main label, flags | 0.80 / 81% | 0.40 / 48% | 0.28 |
| real, two-semester label | 0.89 / 79% | 0.54 / 51% | 0.34 |
| semi, academic cause | 0.75 / 71% | 0.38 / 29% | 0.23 |
| semi, admin cause | 0.77 / 72% | 0.47 / 38% | 0.19 |
| semi, two-semester label | 0.88 / 88% | 0.46 / 38% | 0.20 |

- Flagged students (real, main label): 0.85 overlap, same first reason 95% at the next checkpoint.
- The mean change in the risk (logit) is 0.74 within a semester and 1.90 into the next one
  (real, main label): the explanation moves most where the prediction moves most.

**Reading**
- The event contributions are faithful: hiding the events the model names changes the
  prediction several times more than hiding random ones, almost always in the stated direction,
  and by about the stated amount.
- Explanations are continuous within a semester and are largely rebuilt when a new semester
  starts (new marks replace the old term's; last term moves into history). They stay well above
  the between-student reference. For the thesis: the explanation follows the progression, it
  does not carry one story from term to term.
- Seed stability is moderate. Two training runs agree on about half of the top five reasons for
  an average student, and on three quarters (and on the first reason 93% of the time) for flagged
  students in the real layer. The DSS shows the 5-seed average, which each seed agrees with more
  closely (0.67; flagged 0.83).

**Open issues**
- Low seed agreement for unflagged students: their contributions are small and close together,
  so the order of the top reasons is easily swapped. A single-seed explanation should not be
  shown; the average should.
- Deletion covers events only. Tabular feature contributions are exact by construction, which is
  not the same as being causal.
- Centring: T18's parts are not centred (they sum to the logit as trained). The parts have
  non-zero means (for example `recent` -1.8 in the real layer), so T18's shares measure distance
  from zero, not from the average student. T20 should state which it uses.
- Events of earlier terms have no stated contribution (they act through the residual only,
  which is now near zero).

---

## T20: explanation disparity (2026-12-08)

Final STRIDE setting; no retraining (uses the T18 breakdowns in `artifacts/explain/`).

**Done**
- `src/stride/explain/disparity.py`, `disparity` in `configs/explain.yaml`,
  `tests/test_explain_disparity.py`. Groups and reference levels from `configs/fairness.yaml`;
  audit attributes joined here only (hard rule 2).
- Sources: static (entry profile); grades = history + recent + momentum; non-academic.
- Per prediction: share of each source (raw as in T18, and centred on the average development
  row), signed centred contribution in logit units, and whether static is the largest part.
  Group minus reference, pooled, flagged only (top 10%) and per semester; 95% bootstrap over
  students (500). Groups under 100 students are marked (`enough_students = 0`).
- Outputs: `results/explanation_disparity.csv`, `results/explanation_disparity_features.csv`
  (the static features behind the static gap).

**Key numbers, real layer, with fee flags (centred; group minus reference)**

| label | comparison | static share | static, logit | grades, logit |
|---|---|---|---|---|
| this semester | male - female | 14.4% vs 16.1%: -1.7 [-2.5, -0.9] | -0.04 [-0.09, +0.00] | +1.50 [+1.24, +1.76] |
| | other - single | 13.4% vs 15.8%: -2.4 [-3.5, -1.2] | -0.06 [-0.13, +0.00] | +0.88 [+0.51, +1.35] |
| two semesters | male - female | 19.0% vs 20.3%: -1.3 [-2.2, -0.3] | +0.23 [+0.19, +0.26] | +0.81 [+0.70, +0.92] |
| | other - single | 22.1% vs 19.6%: +2.5 [+1.1, +3.9] | +0.56 [+0.51, +0.62] | +0.60 [+0.43, +0.80] |

- Flagged students, main label: static is 5.5% (male) and 6.7% (female) of the contribution,
  grades 92% and 91%; static is never the largest part of a flagged prediction in either group.
- Flagged students, two-semester label: static share +3.5 points [+2.0, +5.1] for non-single
  students (14.9% vs 11.4%) and +1.9 [+0.6, +3.5] for men; static adds +0.24 logit
  [+0.14, +0.34] and +0.15 [+0.06, +0.24] respectively.
- Per semester the gaps are the same in semesters 1 and 2 (static, logit: -0.04 and -0.04 for
  gender on the main label; +0.22 and +0.23 on the two-semester label).
- Without fee flags: the same (static, logit: gender -0.04, marital -0.06, main label).
- Static features behind the gender gap (main label, logit): scholarship holder +0.14
  [+0.11, +0.17] (men hold fewer scholarships), course -0.08, application order -0.07; they
  cancel. Marital: application order -0.16, scholarship +0.11, age at enrolment +0.08.
- International (94 students) and special needs (42): marked as too small. Special needs: no
  gap whose interval excludes zero. International, main label: static share -3.3 points
  [-5.3, -1.3] and non-academic share +1.7 [+0.6, +2.8]; the static contribution in logit
  units does not differ (-0.02 [-0.13, +0.09]). Not interpreted further at this size.
- Semi layer (method demonstration): academic cause, static +0.09 logit [+0.05, +0.12] for men
  and grades +0.96; admin cause, static +0.39 [+0.29, +0.48] for non-single students and
  non-academic +0.44 [+0.26, +0.63] for men. Static share gaps are within 1.2 points.
- Raw shares (as in T18) can point the other way (gender, main label: +1.5 points [+0.6, +2.3])
  because the static part has a large offset shared by everyone; the centred reading is used.

**Reading**
- For the DSS risk flag (this semester) the higher predicted risk of men and of non-single
  students comes from their grades. The entry profile explains a slightly smaller share of their
  risk and does not raise it. The static features that proxy the audit attributes (T16) are not
  used against these groups on this label.
- On the two-semester label the entry profile does raise the predicted risk of men (+0.23
  logit) and more so of non-single, older students (+0.56, about as much as their grades). This
  matches the observed outcome gaps (T13, T15), but it is risk attributed to who the student
  is at entry, not to what they did. For the DSS this argues for showing the static share next
  to a two-semester flag.
- Explanations do not differ in kind between groups among flagged students on the main label.

**Open issues**
- A share says where the model's risk comes from, not whether that is justified.
- `recent` includes the few non-mark events of the current term (payments, sanctions).
- Centring is on the pooled average student of the run; a per-checkpoint average would change
  the levels slightly, not the group differences in the signed contributions.

---

## T21: two-flag logic (2026-12-08)

Final STRIDE setting; no retraining (out-of-fold predictions of the main-label runs).

**Done**
- `src/stride/explain/flags.py`, `flags` in `configs/explain.yaml`, `tests/test_flags.py`.
- Risk flag: top 10% by STRIDE's risk at each checkpoint (as T12-T14).
- Anomaly flag: risk flag off and `dev_own_baseline_z <= -1.5` (so-far mark at least 1.5 own
  standard deviations below the own past mean) or `dev_absent_share_change >= 0.40`. It stays
  on until a checkpoint shows recovery (z >= -0.5 and absent change < 0.20), then decays. If the
  risk flag comes on, the anomaly has become a risk flag. Thresholds were set from the feature
  distributions before outcomes were looked at, and not changed.
- The own baseline needs a completed semester: no anomaly flag in semester 1. The real layer
  therefore has three checkpoints (semester 2); semesters 3-6 are a method demonstration.
- Episodes (one anomaly from raise to end) with outcome became_risk / recovered / left / open.
  By group with 95% bootstrap over students (500); comparisons with fewer than 30 episodes on a
  side are marked (`enough = 0`).
- Outputs: `results/flags_rows.csv` (per row, for the DSS), `flags_summary.csv`,
  `flags_groups.csv`, `flags_gaps.csv`.

**Key numbers**

| | real layer, semester 2 | semi layer, semesters 3-6 (demonstration) |
|---|---|---|
| rows with the anomaly flag on | 5.9% (249 students) | 0.8% (112 students) |
| dropout this semester: anomaly / no flag / risk flag | 4.8% / 1.9% / 82.8% | 12.3% / 0.7% / 48.4% |
| episodes | 252 | 115 |
| became a risk flag | 0.8% [0.0, 2.0] | 13.0% [7.8, 19.4] |
| recovered (flag decayed) | 5.6% [2.8, 8.7] | 76.5% [68.2, 83.5] |
| left without a risk flag | 5.2% [2.8, 8.0] | 8.7% [4.3, 14.8] |
| still on at the last checkpoint seen | 88.5% | 1.7% |
| checkpoints until recovery | 1.3 (14 episodes) | 2.1 (88 episodes) |
| change in risk (logit) at recovery | -1.75 [-2.36, -1.18] | -4.66 [-5.21, -4.07] |

- Real layer without fee flags: the same (252 episodes; 14 recovered, 14 left, 1 became risk).
- Real layer by gender: an anomaly is raised on 4.1% of men's eligible rows and 2.4% of women's
  (+1.7 points [+0.8, +2.6]). Outcomes do not differ reliably (recovered 4.6% vs 6.3%,
  -1.7 [-6.8, +3.5]; left 7.3% vs 3.5%, +3.8 [-1.7, +9.6]). Marital: 19 episodes for non-single
  students, marked.
- Semi layer by gender (27 male episodes, below 30, marked): recovered 56% vs 83% for women
  (-27 points [-47, -8]), became risk 26% vs 9%, dropout later 41% vs 11%. When the flag does
  decay the risk falls by the same amount (-4.63 vs -4.67 logit; gap +0.04 [-1.67, +1.57]) for a
  similar rise in marks (+1.9 vs +2.4 points).
- Anomaly rates do not differ by gender or marital status in the semi layer.

**Reading**
- The anomaly flag marks a group at raised risk that the risk flag does not cover: 2.5 times
  the dropout rate of unflagged students in the real layer, 17 times in the semi layer, far
  below the risk-flag group. It is a "look at this student" signal, not a second risk flag.
- With one real semester the flag has no time to resolve (88% still on when the data end); the
  life cycle of a flag (raise, persist, decay or escalate) can only be shown over semesters 3-6.
  This is the progression argument again: the pattern needs several semesters.
- Recovery is credited equally where it can be checked: once marks return to the own baseline
  the flag decays by the same rule for everyone and the model's risk falls by the same amount
  for men and women. What differs in the simulation is how often men recover, which is an
  outcome difference, not a difference in credit.

**Open issues**
- Few episodes: 14 recoveries in the real layer, 27 male episodes in the semi layer. Group
  statements on recovery are indicative only.
- The z-score uses one past semester in semester 2, with a floor on the standard deviation, so
  it is noisier there than later.
- The flag is defined on marks and absences only; a sudden fee or conduct change does not raise it.
- The thresholds are a design choice; no sensitivity run yet.

---

## Final STRIDE setting: T10-T18 regenerated, before and after (2026-12-08)

**Read this first.** The entries T10-T18 above were written with the first setting (searched
hyperparameters, residual penalty 0.0025). Their numbers are kept in `results/l2_tuned/`. The
files in `results/` now come from the final setting:
searched hyperparameters + `residual_l2 = 0.25` + current-term summary features in the head
(`configs/stride.yaml`). T19 onwards use the final setting only. Where a number below differs
from an earlier entry, this entry is the current one.

**Done**
- Queue of ten steps, run unattended 2026-12-07 10:28 to 2026-12-08 01:03, no failures:
  T10 training (6 runs x 25 fits), T12 sensitivity and evaluation, T13, T14, T15, T18, T17,
  T11 (20 ablation runs), T16. Comparison models were not retrained (unchanged).
- Every regenerated table was compared with its archived version.
- Full test suite rerun on the regenerated results: 275 tests, no failures, none skipped (the
  saved-results test of T22 was left out because its run had not finished).

**Accuracy (T10, T12), STRIDE, with fee flags**

| measure | first setting | final setting |
|---|---|---|
| semester 1 exam: AUROC | 0.960 [0.949, 0.969] | 0.963 [0.949, 0.974] |
| semester 1 exam: AUPRC | 0.517 [0.448, 0.593] | 0.581 [0.510, 0.655] |
| semester 1 exam: recall, top 10% | 80% [75, 87] | 87% [80, 92] |
| semester 1 exam: ECE | 0.013 | 0.006 |
| real pooled: AUROC / AUPRC | 0.979 / 0.786 | 0.980 / 0.787 |
| real pooled, two-semester label: AUROC | 0.904 | 0.907 [0.897, 0.917] |
| semi pooled (demonstration): AUROC / AUPRC | 0.991 / 0.893 | 0.992 / 0.907 |

- Against the comparison models at the semester 1 exam (AUPRC, STRIDE minus model): logreg
  +0.040 [-0.014, +0.088], EBM +0.025 [-0.046, +0.087], CatBoost -0.116 [-0.182, -0.058].
  CatBoost stays ahead on AUPRC at the headline checkpoint.
- Two-semester label, real pooled AUROC: level with logreg, above EBM (+0.016) and CatBoost (+0.025).
- Sensitivity runs (real pooled AUROC): default 0.980, without forced 0.978, without
  curricular_missing 0.979.

**Ablations (T11): change in AUROC when a component is removed**

| removed | real pooled | semester 1 exam | semi pooled |
|---|---|---|---|
| momentum features | -0.0007 [-0.0011, -0.0002] | -0.0001 | 0.0000 |
| pass-mark persistence | -0.0001 | 0.0000 | +0.0001 |
| non-academic features | n/a | n/a | -0.0176 [-0.0235, -0.0124] |
| real fee flags | 0.0000 | -0.0010 [-0.0023, +0.0004] | -0.0003 [-0.0006, -0.0001] |
| residual | 0.0000 | +0.0001 | 0.0000 |
| cumulative-state token | 0.0000 | 0.0000 | 0.0000 |

- Two-semester label: residual and state token 0.0000 in both layers (was up to -0.002).
- With the first setting the residual was worth 0.004 AUROC and 0.055 AUPRC at the semester 1
  exam. With the strong penalty it carries nothing, and the current-term features in the head
  more than replace it.
- Consequence for the thesis: in the final model the causal transformer reaches the prediction
  only through the residual, which is now near zero. The final STRIDE is in effect an additive
  model over features and attention-weighted events. Its accuracy does not depend on the
  transformer or the state token; its explanations are complete by construction.

**Fairness (T13-T17): conclusions unchanged**

| finding (STRIDE, real layer, flags) | first setting | final setting |
|---|---|---|
| gender AUROC gap, semester 1 exam | -0.048 [-0.076, -0.022] | -0.042 [-0.076, -0.012] (0.935 vs 0.977) |
| gender AUROC gap, semester 2 exam | -0.011 [-0.018, -0.004] | -0.010 [-0.017, -0.003] |
| gender flag-rate gap, top 10%, pooled | +0.089 | +0.086 [+0.068, +0.105] |
| gender FNR gap, top 10%, pooled | +0.007 [-0.054, +0.072] | +0.015 [-0.041, +0.076] |
| two-semester label: gender FNR gap, top 10% | -0.102 [-0.157, -0.047] | -0.111 [-0.164, -0.057] |
| dropouts never flagged, 10% capacity (T14) | 14% | 10% |
| mean warning, 10% capacity (checkpoints) | 3.49 | 3.59 |
| gender warning gap, standardised by exit semester | +0.10 [-0.21, +0.43] | +0.00 [-0.30, +0.34] |
| two-semester flag: same gap | +0.36 [-0.01, +0.76] | +0.46 [+0.09, +0.86] |
| risk gap at equal marks, sem 1 / sem 2 (T15) | -0.004 / +0.010 | -0.005 / +0.008 |
| risk minus observed at equal marks, sem 1 | +0.024 [+0.013, +0.035] | +0.023 [+0.012, +0.034] |
| probe AUROC for gender from the representation (T16) | 0.647 | 0.651 [0.632, 0.669] |
| probe AUROC for gender from the risk score | 0.569 | 0.594 [0.572, 0.612] |
| discipline bias: risk change of the 78 affected students (T17) | +0.0122 | +0.0116 [+0.0062, +0.0192] |

- Semesters 3-6 (demonstration): gender AUROC gaps 0.000 to -0.002, none different from zero.
- T14: the two-semester flag now gives men a longer warning with an interval that excludes
  zero (with fee flags as well as without). Still no gap on the DSS flag.
- T16: feature-matrix probes are identical (they do not involve STRIDE): gender 0.770,
  marital 0.936. Representation and risk-score probes moved by at most 0.03 in the real layer
  and 0.06 in the semi layer (marital, semester 6: 0.52 to 0.58); the reading is the same.
- T17: sanction ratios are data, unchanged (1.55). The gender flag-rate gap now rises by
  +0.0018 [+0.0006, +0.0031] under the bias (was +0.0003, interval including zero): still small.

**Explanations (T18): the part that changed**

| semester, main label, flags | static | history | recent | momentum | non-academic | residual | incomplete |
|---|---|---|---|---|---|---|---|
| 1 (real) | 22% | 12% | 59% | 3% | 5% | 0.1% | 0% |
| 2 (real) | 15% | 30% | 40% | 12% | 4% | 0.1% | 0% |
| 3 (semi, academic cause) | 12% | 13% | 39% | 18% | 17% | 0.1% | 0% |
| 6 (semi, academic cause) | 11% | 24% | 36% | 16% | 13% | 0.1% | 0% |
| 3 (semi, admin cause) | 16% | 19% | 15% | 10% | 40% | 0.1% | 0% |
| 6 (semi, admin cause) | 16% | 23% | 18% | 9% | 33% | 0.0% | 0% |

- No prediction is marked "explanation incomplete" in any of the six runs (largest residual
  share 0.06; threshold 0.25). With the first setting 47% of flagged real-layer predictions were.
- `recent` is now the largest part because the current-term summary features sit in it.
- The progression reading of T18 holds: from semester 1 to 2 history rises from 12% to 30% and
  momentum from 3% to 12% while static and recent fall; in semesters 3-6 history keeps growing
  for academic dropout (13% to 24%).
- Students who leave for a fee-related reason: the non-academic part is 68% of the contribution.
- The score without the residual has the same AUROC as the full score in every run.

**Open issues**
- The thesis text should describe STRIDE as it now is (additive, transformer not contributing),
  and give the first-setting results as the comparison that motivated the change.
- The upload page scores with the models in `artifacts/stride/`, which are now the final ones.
- Holdout (20%) still untouched.

---

## T22: recourse with DiCE, first version on a CatBoost stand-in (2026-12-08) - SUPERSEDED, see "T22 redone on STRIDE"

**Done**
- `src/stride/explain/recourse.py`, `recourse` in `configs/explain.yaml`, `tests/test_recourse.py`.
- Cases: students with STRIDE's risk flag at Seq1 or Seq2, looked at the next checkpoint of the
  same semester (Seq2 or exam). Target: risk below that checkpoint's flag threshold.
- Actionable only: the mean mark at the next assessment (0-20), units missed at it (0 to units
  enrolled), and the unpaid fee share (down to 0; dated fees exist in semesters 3-6 only).
  Frozen: entry profile, past semesters, marks already obtained this semester, sanctions, the
  undated real fee flags.
- Design decision (mine, the user was away): DiCE runs on a tabular **recourse model**, not on
  STRIDE. STRIDE reads events, and a counterfactual has to be a consistent state. The recourse
  model is CatBoost (T7 settings) without the nine features derived from current marks or tied
  to the fee balance, cross-fitted on the project folds. DiCE: random sampling, 5 counterfactuals
  per student, the one with the lowest mark kept. An exact scan over the mark (no absence, no
  unpaid fee) checks whether any recourse exists.
- Feasible = a counterfactual whose mark is at most 4 points above the mean of the student's
  previous assessment this semester.
- Outputs: `results/recourse_cases.csv`, `recourse_groups.csv`, `recourse_gaps.csv`,
  `recourse_model.csv`.

**Recourse model against the full CatBoost (pooled, out-of-fold)**

| layer | AUROC recourse / full | AUPRC recourse / full |
|---|---|---|
| real, flags | 0.977 / 0.982 | 0.807 / 0.837 |
| real, no flags | 0.976 / 0.981 | 0.803 / 0.828 |
| semi (demonstration) | 0.990 / 0.993 | 0.889 / 0.908 |

**Key numbers**

| | real, flags | real, no flags | semi (demonstration) |
|---|---|---|---|
| cases (flagged at the previous checkpoint) | 1,382 (560 students) | 1,382 | 2,138 (977 students) |
| already below the threshold at the next checkpoint | 8.8% | 8.3% | 11.4% |
| of the rest: any recourse exists (exact scan) | 8.2% [6.4, 9.9] | 9.9% | 10.7% [9.1, 12.8] |
| DiCE finds a counterfactual | 9.3% [7.4, 11.0] | 10.7% | 9.8% [8.2, 11.7] |
| feasible (at most +4 points) | 5.2% [3.9, 6.6] | 6.9% | 9.0% [7.3, 10.9] |
| mark needed / gain over the previous assessment | 10.5 / +3.8 | 10.0 / +3.2 | see below |

- DiCE and the exact scan agree on 99% of cases (19 found by DiCE only, 25 by the scan only).
- By checkpoint (real, flags; share with a counterfactual): semester 1 Seq2 20%, semester 1 exam
  11%, semester 2 Seq2 5%, semester 2 exam 2%. Semi: 20% at semester 3 Seq2 down to 2% at the
  semester 6 exam. The later in the semester and in the programme, the less can be changed.
- Semi layer: 73% of the counterfactuals pay down the fee balance; with the fee paid, the mark
  asked for is low (mean 5.4), so a "mark needed" is not meaningful there. In the real layer no
  fee action exists and every counterfactual is a higher mark (5% also fewer absences).
- By group (real, flags): gender, feasible 4.7% vs 5.9%, -1.2 points [-3.9, +1.3]; recourse
  exists -2.1 [-5.6, +1.4]. Marital (other - single): feasible 8.9% vs 4.5%, +4.4 [+0.5, +8.6]
  with fee flags, but +2.6 [-1.9, +7.1] without them.
  Semi: gender +1.8 [-1.4, +5.2], marital +4.1 [-2.0, +10.0]. International and special needs:
  below 30 students with a case, marked.

**Reading**
- For a student who is already flagged, the next assessment alone rarely lifts the flag: about
  one in ten has any counterfactual, one in twenty a feasible one in the real layer. The flag
  rests mostly on what is already fixed (marks so far this semester, the record).
- Recourse shrinks with time: it is largest at the first flag of semester 1 and almost gone by
  the semester 2 exam. For the DSS this argues for acting on the first flag.
- Where fees are dated (simulation), the usual recourse is financial, which supports routing
  fee-driven risk to financial aid (T23).
- Feasibility does not differ by gender. For non-single students it is higher with the fee
  flags and not reliably so without them: no firm difference.

**Open issues**
- Recourse is computed on a tabular stand-in, not on STRIDE. A counterfactual is therefore a
  statement about the comparison model's flag; it is not checked against STRIDE.
- The horizon is one assessment. Recourse over a whole semester (several assessments) or into
  the next semester is not covered.
- "Lowest mark" picks the fee-paying counterfactual when one exists; other selection rules
  would describe the semi layer differently.
- DiCE's random method gives valid, not minimal, counterfactuals; the needed mark is an upper
  estimate (the exact scan gives the lower one in `min_mark_exact`).

---

## T23: Streamlit DSS prototype (2026-12-08)

**Done**
- `src/stride/app/dss.py` (data and routing, no Streamlit), `src/stride/app/views.py` (pages),
  `src/stride/app/main.py` (sidebar: Cohort, Student, Fairness audit, Score uploaded students),
  `configs/app.yaml`, `tests/test_dss.py`. Run with `.\make.ps1 app`.
- Data shown: the semi-synthetic layer only (run `semi_flags`, semesters 3-6, out-of-fold
  predictions of the development students). Every page carries a banner saying the data are
  simulated. The outcome and the audit attributes are never loaded into the cohort or student
  views (tested).
- Cohort: semester and checkpoint selectors; students ranked by risk; risk flag (top 10%),
  anomaly flag (T21), main driver, fee-related share of the risk, route; filter and CSV download.
- Student: risk over the checkpoints up to the selected one (academic and fee-related), the
  explanation breakdown per dropout cause relative to the average student (T18 parts), the
  incomplete mark, the top five per-feature reasons with their dictionary description, and the
  events of the current semester dated up to the checkpoint (from the T6 token store; tested for
  no later event).
- Routing (`dss.route`): fee-related share of the predicted risk at least 0.60 -> financial aid;
  at most 0.40 -> academic adviser; in between -> both; an anomaly flag -> academic adviser.
  Sanctions are not an argument of the rule, and every flagged student gets a route (tested).
  Over all checkpoints: 2,901 rows to the adviser, 539 to financial aid, 10 to both.
- Fairness audit page: the latest T13, T14, T20, T21 and T22 tables for gender, each row
  labelled real (semesters 1-2) or semi-synthetic (demonstration).
- Fixed: the `app` target of `make.ps1` contained a corrupted character since the upload page
  was added and could not start the app.
- The reported risk is T10's seed-averaged `p`; the split into academic and fee-related risk
  uses the proportions of the T18 breakdown, so the two always add up to `p`.

**Checked**
- 8 tests in `tests/test_dss.py`, including each page rendered with Streamlit's test runner
  without errors; the app was also started once and answered on its port.
- Not done: nobody has looked at the pages in a browser yet. Layout and chart appearance are
  unverified.

**Open issues**
- Routing thresholds (0.60 / 0.40) are a design choice without a study behind them.
- Sanctions are still model inputs and can raise a student's risk, which only leads to more
  support in this design; T17 showed the effect of biased recording is small.
- The student view explains with the 5-seed average, as T19 recommends.
- The upload page still scores with all trained runs and has its own, separate flag thresholds.

---

## T24: thesis tables and figures (2026-12-08)

**Done**
- `src/stride/eval/thesis.py`, `configs/thesis.yaml`, `tests/test_thesis.py`. One command,
  `python -m stride.eval.thesis`; it reads result files only and computes no new numbers.
- Tables in `results/thesis/`:
  - `model_comparison_{real,semi}.csv`: all four models, both labels, with and without fee
    flags, at the semester 1 exam and over all checkpoints; AUROC, AUPRC, recall at 10% and
    20%, ECE, C-index, integrated Brier score, each as "value [lo, hi]".
  - `ablation.csv` (T11) and `fairness_{real,semi}.csv` (T13: gender and marital gaps for
    STRIDE at the exam of each semester and pooled).
  - `case_<name>.csv` and `case_<name>_reasons.csv` for the three worked cases.
- Figures in `results/figures/` (PNG, 200 dpi), one per layer, the semi layer titled
  "method demonstration":
  - `accuracy_progression_*`: AUROC at each checkpoint, four models, band for STRIDE.
  - `detection_delay_*`: share of eventual dropouts already flagged, by gender (T14).
  - `cumulative_disadvantage_*`: gender gap at equal current-term marks per semester, predicted
    against observed, with intervals (T15).
  - `explanation_progression_*`: composition of the prediction per semester (T18).
  - `case_one_term_setback`, `case_chronic_failure`, `case_fee_driven_risk`.
- Worked cases are simulated students of the semi layer, chosen by fixed rules
  (`choose_cases`, tested):
  - one-term setback, R04018: an anomaly flag for the three checkpoints of semester 3 that
    decays, never a risk flag; top reasons are the own-baseline deviation and the fall against
    the CGPA.
  - chronic failure, R03325: risk flag at nine consecutive checkpoints from semester 4, routed
    to the academic adviser each time; top reasons are the share of units not passing and the
    outstanding failed units.
  - fee-driven risk, R00495: routed to financial aid from semester 5; fee-related risk rises
    to nearly 100% in semester 6 while the academic risk stays near zero.
- Colours: the validated palette of the dataviz skill (five slots for the composition
  figure, checked with its validator). Every figure was opened and checked; fixed along the way:
  overlapping end labels, a cut-off axis label, ticks above 100%, a clipped legend.

**Open issues**
- The chronic-failure case has the risk flag at low absolute risk (3-5%): in semesters 4-5 few
  students leave, so the top 10% includes modest risks. Worth a sentence in the thesis.
- The progression figures are the ones that carry the thesis emphasis (patterns that need
  several semesters); the real layer has two semesters only.
- No PDF versions yet; `savefig` can write them if the thesis template needs vector figures.

---

## T25: reproducibility (2026-12-08)

**Done**
- `src/stride/pipeline.py`: the ordered list of 20 steps (T3 to T24), each
  `python -m <module>`; `--list`, `--from <step>`, `--only <step>`, `--experiments`.
  `make all` / `.\make.ps1 all` runs it. New targets: `all`, `experiments`, `thesis`, `steps`.
- Training steps skip fits already on disk, so an interrupted run continues with the same
  command; deleting `artifacts/` retrains from scratch.
- `README.md` rewritten: what the project is, data layers, the rules, setup, how to reproduce,
  which step writes which files, the prototype, and the limitations.
- `tests/test_pipeline.py`: every step is an importable module with a `main`; the order
  respects what each step reads; selection and listing work.
- Full test suite: 293 tests, no failures, none skipped.

**Not part of `make all` (stated in the README)**
- The semi-synthetic data (simulator, seed 7) and the hyperparameter search (its outcome is in
  `configs/stride_best_{real,semi}.yaml`).
- `results/l2_tuned/` (archive of the first setting) and the two side experiments
  (`make experiments`).

**Open issues**
- `make all` has not been run end to end in one go from an empty `artifacts/` folder (about
  16 hours here). Every step has been run by its own command, most of them in the unattended
  queue of 2026-12-07, in nearly the same order.
- Durations in `pipeline.py` are measured for the long steps (T10, T11, T12, T13, T17) and
  estimates for the short ones.
- `CLAUDE.md` still describes the original plan (transformer as the main model, task boxes
  unticked); it was not edited.
- Still open from earlier: the holdout evaluation (once, at the end), TabPFN, and the
  user's wish to revisit T14.

---

## T22 redone on STRIDE: recourse with DiCE without a stand-in model (2026-12-08)

The user did not want another model next to STRIDE. This replaces the first version; its
numbers (recourse for about 1 in 10) described the CatBoost stand-in, not STRIDE, and are withdrawn.
`results/recourse_model.csv` is removed.

**Done**
- `src/stride/explain/recourse.py` rewritten, `tests/test_recourse.py` rewritten, `recourse` in
  `configs/explain.yaml`. No model other than STRIDE (tested).
- A counterfactual is written into a copy of the student's records and STRIDE's inputs are
  rebuilt with the project's own builders (features and event tokens). It is scored by the five
  STRIDE models that did not train on the student and compared with STRIDE's flag threshold.
  An unchanged copy reproduces the cross-validated risk (largest difference 0.00005).
- Actionable: mean mark at the next assessment (every unit shifted by the same amount, clipped
  to 0-20); attending the units that were missed (they get the target mark); paying the
  outstanding fees on the checkpoint day (semi layer). Frozen: everything dated earlier (tested:
  entry profile, history, Seq1 marks, sanctions and fee flags do not change).
- STRIDE is evaluated on a grid per student (mark 0 to 20 in steps of 1, attend yes/no, pay
  yes/no; kept in `artifacts/recourse/`) and DiCE (random sampling) searches it; the lowest-mark
  counterfactual is kept. DiCE and the complete grid agree on every case.
- Two readings of reachability: `feasible` (needed mark at most 4 points above the previous
  assessment's mean) and `within_observed` (at most the 95th percentile of the gains flagged
  students actually made: +2.0 points in the real layer, +1.8 in the semi layer).
- Same cases as before: 1,382 (real, 560 students) and 2,138 (semi, 977 students).

**Key numbers (of the flagged students still above the threshold at the next checkpoint)**

| | real, flags | real, no flags | semi (demonstration) |
|---|---|---|---|
| already below the threshold | 10.1% | 9.7% | 12.1% |
| a counterfactual exists | 98.4% [97.3, 99.2] | 98.2% | 81.6% [79.6, 83.8] |
| feasible (at most +4 points) | 43.3% [40.7, 46.1] | 42.3% | 47.6% [44.8, 50.4] |
| within what flagged students actually achieved | 12.3% [10.6, 14.4] | 12.3% | 21.8% [19.6, 24.1] |
| mark needed / gain over the previous assessment | 11.3 / +4.7 | 11.3 / +4.7 | 12.7 / +3.8 |

- By checkpoint, real layer (feasible / within observed): semester 1 Seq2 35% / 10%, semester 1
  exam 56% / 17%, semester 2 Seq2 29% / 9%, semester 2 exam 54% / 13%.
- Semi layer: a counterfactual exists for 97% at the semester 3 exam, falling to 71% at
  semester 6 Seq2; 307 of the 1,535 counterfactuals belong to students with unpaid fees.
- What actually happened to the flagged students (real layer, flags): 952 of 1,382 stayed
  within 1 point of their previous assessment, 60 gained 2 to 4 points, 3 gained more than 4,
  and 5 reached a mean of 10. The flag went off for 9% of those within 1 point, 18% of those who
  gained 1 to 2 and 30% of those who gained 2 to 4.
- By group (real, flags): a counterfactual exists equally often (gender +1.2 points
  [-0.6, +3.2]) and `feasible` does not differ (-3.6 [-8.5, +1.7]). `within_observed` is lower
  for men, 10.4% vs 14.6% (-4.2 [-8.1, -0.6]); without fee flags -3.5 [-7.5, +0.2]. Marital: no
  difference. Semi layer: no group difference.

**Reading**
- STRIDE says almost every flagged student could clear the flag with a high enough mark at the
  next assessment (about 11 out of 20). STRIDE is additive: a higher mark lowers the risk
  whatever came before.
- That answer is mostly an extrapolation. Flagged students almost never make such jumps in this
  data (5 of 1,382 reached 10), so the model is not tested there. Within the range that does
  occur, about one in eight has recourse in the real layer and one in five in the semi layer.
- The stand-in gave "one in ten" for a different reason: a tree model does not extend a trend
  beyond the data. The two models agree where there is data and differ where there is none.
- For the thesis: report `within_observed` as the recourse rate and the 98% as what the model
  would say beyond the data, with this caveat. Recourse statements about within-semester marks
  also rest on course-level marks that are generated, even in the real layer.

**Open issues**
- The even shift over units and "a missed unit gets the target mark" are assumptions.
- One assessment ahead only.
- The gender difference in `within_observed` (men about 4 points lower) is borderline and
  disappears without the fee flags; not established.

---

## Holdout evaluation: the final test, done once (2026-12-08)

Approved by the user. Hard rule 6: the 20% holdout (885 students) was not used for anything
before this. The script was committed before it was run (commit 23b8f49) and refuses to run
again. **No model, setting or analysis may be changed on the strength of these results.**

**Done**
- `src/stride/eval/holdout.py`, `tests/test_holdout.py` (the code path was tested on a pretend
  holdout made of development students).
- Every model trained once on all development students with the settings in `configs/`:
  STRIDE (final setting, 5 seeds, hazards averaged), logistic regression, EBM, CatBoost. Six
  runs: real layer with and without fee flags, semi layer, both labels.
- Evaluated with the T12 metrics and bootstrap (1,000 resamples of students).
- Outputs: `results/holdout_predictions.csv`, `accuracy_holdout_{real,semi}.csv`,
  `accuracy_differences_holdout_{real,semi}.csv`, `holdout_vs_cv.csv`.

**STRIDE, with fee flags: holdout against cross-validation**

| scope | measure | holdout | cross-validation |
|---|---|---|---|
| semester 1 exam (885 students, 44 dropouts) | AUROC | 0.965 [0.950, 0.978] | 0.963 |
| | AUPRC | 0.566 [0.422, 0.721] | 0.581 |
| | recall, top 10% | 82% [69, 94] | 87% |
| | ECE | 0.002 | 0.006 |
| real layer, all checkpoints | AUROC / AUPRC | 0.982 [0.975, 0.987] / 0.818 [0.760, 0.867] | 0.980 / 0.787 |
| real layer, two-semester label | AUROC | 0.900 [0.877, 0.923] | 0.907 |
| semi layer (demonstration) | AUROC / AUPRC | 0.992 / 0.926 [0.893, 0.953] | 0.992 / 0.907 |

- Of the 200 holdout-against-CV comparisons in `holdout_vs_cv.csv` (4 models, 5 metrics), the
  cross-validated value lies inside the holdout interval in 94%. The exceptions are ECE values
  near zero (STRIDE and logreg on the two-semester label; holdout ECE 0.02 against 0.01) and
  EBM, which does slightly better on the holdout.
- Semester 1 exam, all models (AUROC): STRIDE 0.965, CatBoost 0.965, logreg 0.964, EBM 0.961.
  AUPRC: CatBoost 0.587, STRIDE 0.566, logreg 0.510, EBM 0.466.
- STRIDE minus CatBoost, semester 1 exam AUPRC: -0.021 [-0.144, +0.108]. In cross-validation it
  was -0.116 [-0.182, -0.058]; CatBoost's own AUPRC there is 0.587 on the holdout against 0.697
  in cross-validation. The holdout does not confirm CatBoost's lead, and with 44 dropouts it
  cannot rule it out either.
- STRIDE minus EBM: AUPRC +0.100 [+0.011, +0.210] at the semester 1 exam, +0.038
  [+0.003, +0.073] over all checkpoints.
- Two-semester label, real layer, all checkpoints (AUROC): STRIDE above CatBoost by +0.016
  [+0.004, +0.029] and above EBM by +0.015 [+0.001, +0.030]; level with logreg (+0.008
  [-0.001, +0.018]).

**Reading**
- The cross-validated results hold on students the models never saw: the estimates did not
  come from tuning to the development students.
- On the holdout the four models are indistinguishable in ranking at the headline checkpoint.
  STRIDE is at least as accurate as the glass-box alternatives and gives a complete breakdown.
- Calibration on the two-semester label is a little worse on the holdout than in
  cross-validation (ECE about 0.02).

**Limits**
- 44 dropouts at the headline checkpoint: intervals are wide (AUPRC +/- 0.15).
- The holdout students come from the same cohort and institution; this is not a test on new
  intakes or elsewhere.
- Fairness and explanation analyses were not repeated on the holdout: its groups are too small
  (about 22 dropouts per gender at the headline checkpoint).
- ECE's percentile interval can sit above the point value near zero (as noted in T12).

## Housekeeping (2026-12-08)
- `CLAUDE.md`: STRIDE described as built, status line added, tasks ticked; hard rules untouched.
- TabPFN not run: not installed, real-layer folds have about 16,500 training rows against the
  roughly 10,000 it is built for, no GPU, gated weights download. Left to the user.
- README updated for the holdout result.

---

## Unseen upload sets: testing the trained models without retraining (2026-12-09)

Asked for by the user: a dataset that mimics an institution's upload, without outcomes.

**Done**
- `src/stride/app/unseen.py` (`make`, `check`, `all`), `unseen` in `configs/app.yaml`,
  `tests/test_unseen.py`. Nothing is trained.
- Students: the holdout students. They are real and no saved model was trained on them (the
  app scores with the 25 cross-validation models of each run). Genuinely new real students
  cannot be created; this is the closest honest stand-in. The holdout had already been used
  once for the final test; here it only supplies inputs, and nothing is tuned on the result.
- Each set is an export "as of" a checkpoint: new anonymous ids (U0001...), earlier semesters in
  full, the current semester only up to the checkpoint (later marks, final marks and later
  events left out), no later semester, no outcomes, no audit attributes.
  - `demo_uploads/institution_A_semester2_after_seq1/` (real layer, 841 students)
  - `demo_uploads/institution_B_semester5_after_seq2/` (simulated semesters: method
    demonstration, 634 students)
- Answer keys are kept outside the upload folders, in `artifacts/unseen_key/` (not in git).
- `check` scores the files through the upload page's own code (read, validate, convert, score)
  and compares with the key: `results/unseen_upload_check.csv`, `unseen_upload_scores.csv`.
- Upload page: now says how many students in the students file have no course-unit rows in the
  chosen semester and were therefore not scored (they were skipped silently before).

**Key numbers**

| set | label | students | dropouts | AUROC | AUPRC | caught in top 10% / 20% |
|---|---|---|---|---|---|---|
| A: semester 2 after Seq1 (real) | this semester | 802 | 86 | 0.985 | 0.878 | 74% / 99% |
| | within two semesters | 802 | 195 | 0.906 | 0.809 | 37% / 67% |
| B: semester 5 after Seq2 (simulated) | this semester | 634 | 23 | 0.996 | 0.960 | 96% / 100% |
| | within two semesters | 475 | 33 | 0.988 | 0.927 | 91% / 97% |

- Set A agrees with the holdout test at the same checkpoint (AUROC 0.986 [0.979, 0.992], AUPRC
  0.877), although the models differ: there, models retrained on all development students;
  here, the saved cross-validation models, untouched.
- Calibration carries over: mean predicted risk 10.9% against 10.7% observed in set A, 3.9%
  against 3.6% in set B.
- Flags by the project's own threshold: 11.4% of set A and 12.0% of set B are flagged "top 10%",
  so a threshold learned on one cohort flags roughly, not exactly, a tenth of another.
- 39 of the 841 students of set A have no course-unit rows at all (the `curricular_missing`
  students) and cannot be scored. None of them left in that semester.
- Tested: no outcome or audit column in any file; ids anonymous; only holdout students; nothing
  dated after the checkpoint; and the scores from the cut-off files equal the scores from the
  same students' complete records to 1e-6.

**Limits**
- Same institution and cohort as the training data: this tests unseen students, not a new
  institution. Another institution's coding of entry attributes, marks and fees would differ.
- Set B is simulated, as everything in semesters 3-6.
- An institution that uploads students without course-unit rows gets no score for them.

---

## Screenshots of every page and a model comparison page (2026-12-09)

Asked for by the user.

**Done**
- New app page **Model comparison** (`views.models_page`, `dss.model_comparison`): STRIDE next to
  logistic regression, EBM and CatBoost, as "value [95% interval]" for AUROC, AUPRC, dropouts
  caught in the top 10% and 20%, and calibration error. Cross-validation and the one-time
  holdout test side by side, for the headline checkpoint, all real-layer checkpoints, the
  two-semester label and the semi layer (labelled method demonstration), followed by the
  accuracy-progression and reliability figures. Read from `results/accuracy_*.csv` and
  `results/accuracy_holdout_*.csv`; no new numbers.
- `src/stride/app/screenshots.py` (`python -m stride.app.screenshots`): starts its own copy of
  the app, opens each page in the installed Chrome through Playwright, waits until the page has
  finished computing and saves the whole page to `results/screenshots/`:
  `01_cohort`, `02_student_highest_risk`, `03_student_fee_driven`, `04_student_one_term_setback`
  (the two T24 worked cases), `05_fairness_audit`, `06_model_comparison`,
  `07_upload_institution_A`, `08_upload_institution_B` (the two unseen upload sets, scored).
- Pages can be opened by link, e.g. `?page=Student&sem=5&checkpoint=seq1&student=R00495`.
- `.streamlit/config.toml`: light theme, so screenshots look the same on any machine.
- `playwright` added to `requirements-optional.txt` (it uses the installed Chrome).
- Every screenshot was opened and checked. Fixed on the way: a truncated chart label, an
  oversized figure, fairness tables cut off at ten rows.
- Correction to the previous entry: students without any course-unit row were not skipped
  silently by the upload page; the file check already reported them. The extra message added
  yesterday now appears only for students who have rows in other semesters but none in the
  chosen one.

**Open issues**
- The cohort table shows its first ten rows in the screenshot (it scrolls in the app).
- The thesis figures in `results/figures/` are separate files, not screenshots.

---

## Refinement: why the models rank men less well at the semester-1 exam (2026-12-09)

Closes the open issue of T13 ("the AUROC gap for men in semester 1 is unexplained").

**Done**
- `src/stride/fairness/gender_gap.py`, `tests/test_gender_gap.py`. No training: cross-validated
  predictions of all four models at the headline checkpoint, real layer, with fee flags.
- Students are banded by their current-term mean mark (no mark, below 8, 8 to 10, 10 to 12, 12
  or more). `auroc_adjusted`: men reweighted to women's mix of bands, separately among dropouts
  and among stayers. 95% bootstrap over students (500).
- Outputs: `results/gender_gap_semester1.csv`, `results/gender_gap_semester1_mix.csv`.

**Key numbers (STRIDE; female / male)**

| measure | female | male | male minus female |
|---|---|---|---|
| AUROC | 0.977 | 0.935 | -0.042 [-0.078, -0.015] |
| AUROC with women's mix of bands | 0.977 | 0.973 | -0.005 [-0.011, +0.011] |
| stayers with failing marks (below 10) | 15.7% | 32.2% | +16.5 points [+13.1, +19.0] |
| dropout rate among students below 8 | 42.7% | 23.7% | -18.9 points [-27.4, -10.2] |
| mean predicted risk among students below 8 | 0.33 | 0.31 | -0.02 [-0.05, +0.02] |
| dropouts who were passing | 1 of 110 | 1 of 66 | no difference |

- The mix among dropouts is the same for both genders (87% and 85% are below 8). The
  difference is among stayers: twice as many male stayers have failing marks.
- Every model: the gap disappears after the adjustment (logreg -0.006 [-0.014, +0.008], EBM
  -0.008 [-0.024, +0.011], CatBoost +0.002 [-0.006, +0.019]).

**Reading**
- The gap is not about "quiet" dropouts and not about the model scoring men differently: at
  failing marks men and women get the same risk. It comes from the outcomes. A failing mark is
  followed by leaving for 43% of women and 24% of men, so among men many failing students stay,
  and they are ranked next to the leavers. Poor marks simply separate leavers from stayers less
  well for men in semester 1.
- This matches T15 (at equal marks the model over-states men's semester-1 risk by 2 points
  relative to outcomes) and explains why the gap closes in semester 2: by then the record
  itself tells persistent strugglers from leavers.
- Consequence for the DSS: in semester 1 a risk flag on a male student with failing marks is
  more often a false alarm. That costs adviser time, not fairness of treatment; the flag still
  leads to support.

**Open issues**
- Why failing men stay more often is not in this data.
- One checkpoint and one cohort; 66 male dropouts.

---

## Refinement: sensitivity of the chosen thresholds (2026-12-09)

**Done**
- `src/stride/explain/sensitivity.py`, `tests/test_design_sensitivity.py`. No training. Varies
  the single values chosen in T21 (anomaly flag), T23 (routing) and T22 (recourse feasibility).
- Output: `results/design_sensitivity.csv` (`adopted = 1` marks the configured setting).

**Anomaly flag (T21): raise at -1.0 / -1.5 / -2.0 own sd; recover at 0 / -0.5 / -1.0**

| | real layer, semester 2 | semi layer (demonstration) |
|---|---|---|
| episodes | 516 / 252 / 144 | 479 / 115 / 43 |
| dropout rate, anomaly against no flag | 2.1 to 2.7 times in every setting | 8 to 29 times |
| episodes still open at the end | 78% to 93% | 0% to 9% |
| recovered | 1% to 16% | 51% to 77% |

- The reading of T21 holds for every setting: the anomaly group leaves at least twice as often
  as unflagged students; in the real layer most episodes cannot resolve within one semester.
  Only the number of flags changes, by a factor of about 3.5 across the range.

**Routing (T23): cut-offs from 0.5 / 0.5 to 0.8 / 0.2 (semi layer, 3,207 flagged rows)**
- Share sent to financial aid 16% to 17%, to the adviser 82% to 83%, to both 0% to 1.4%.
- New check against the simulated exit reason: of the 401 flagged rows of students who then
  left for unpaid fees, 98.8% were routed to financial aid; of the 1,195 who left for academic
  reasons, 99.4% to the adviser (adopted setting; 98.5% to 99.8% across settings).
- The cut-offs hardly matter, because the fee-related share of the risk is almost always near
  0 or near 1.

**Recourse (T22)**
- "Feasible" depends strongly on the limit: at most +2 / +3 / +4 / +5 / +6 points gives 13% /
  26% / 43% / 59% / 71% in the real layer (24% to 63% in the semi layer).
- "Within observed": 90% / 95% / 99% quantile of the gains flagged students made (+1.6 / +2.0 /
  +2.9 points) gives 9% / 12% / 25% in the real layer (18% / 22% / 31% semi).

**Reading**
- T21 and T23 do not depend on the thresholds chosen. The routing rule is also right about why
  students leave, as far as the simulation can show.
- T22's feasibility rate is not a single number: it is a curve in the mark gain one is willing
  to call achievable. The thesis should show the curve; the data-grounded range is roughly one
  in ten to one in four in the real layer.

**Open issues**
- The routing check uses simulated exit reasons; the real layer has no dated fees and no reason.

---

## Refinement: does the sequence encoder add anything when it is allowed to? (2026-12-09)

The question behind the thesis framing. In the final STRIDE the transformer reaches the prediction
only through the residual, which is penalised to near zero, so T11's "the encoder contributes
nothing" could have meant "it was not allowed to". The final model is not changed by this
experiment (the holdout has been used).

**Done**
- `src/stride/models/encoder_value.py`, `configs/encoder_value.yaml`, `tests/test_encoder_value.py`.
- "Free encoder": the final model retrained with the residual penalty the search had chosen
  (0.0025 instead of 0.25); nothing else differs (tested). Same folds and seeds; 100 fits on
  four runs (both labels, both layers). Models in `artifacts/stride_encoder_value/`.
- Paired difference to the final model with 95% bootstrap over students (500), overall, at the
  semester-1 exam and per semester; explanation completeness as in T18.
- Output: `results/encoder_value.csv`.

**Key numbers (free encoder minus final model)**

| run | scope | AUROC | AUPRC |
|---|---|---|---|
| real, this semester | all checkpoints | +0.0001 [-0.0000, +0.0002] | +0.002 [+0.000, +0.004] |
| | semester 1, after the exam | +0.0005 [-0.0000, +0.0009] | +0.009 [+0.003, +0.015] |
| | semester 2 | +0.0001 | +0.002 [-0.001, +0.004] |
| real, two semesters | all checkpoints | 0.0000 [-0.0000, +0.0000] | 0.000 |
| semi, this semester (demonstration) | all checkpoints | +0.0001 [+0.0000, +0.0002] | +0.001 [+0.000, +0.002] |
| | semesters 3, 4, 5, 6 | +0.0001, +0.0001, 0.0000, +0.0002 | +0.001, 0.000, +0.001, +0.002 |
| semi, two semesters | all checkpoints | +0.0007 [+0.0003, +0.0013] | +0.001 [+0.000, +0.003] |
| | semester 6 | +0.0009 [-0.0000, +0.0031] | +0.007 [-0.000, +0.022] |

- The model without any residual (T11) has the same AUROC as the final model to four decimals
  in every scope.
- Even when it is free, the model barely uses the residual: its mean share of the contribution
  is 1% to 4% (0.1% in the final model), and almost no explanation becomes "incomplete" (0% in
  three runs, 0.06% in the fourth).
- No growth with the semester: the encoder is not worth more where more terms of history exist.

**Reading**
- It has nothing to add. Given the same information as additive features (entry profile,
  cumulative record, current-term summaries, momentum, non-academic) plus attention-weighted
  events, a causal transformer over the terms improves ranking by at most 0.0005 AUROC and
  about 0.01 AUPRC at the headline checkpoint, and nothing elsewhere.
- This also explains the first setting: there the residual was worth 0.004 AUROC and 0.055
  AUPRC at the semester-1 exam, because the current-term summaries were missing from the
  additive part and the encoder stood in for them. Once they are in the head, the encoder's
  contribution is gone even with the weak penalty.
- The strong penalty therefore costs nothing: it removes a 1-4% unexplained part for free.

**What this means for the thesis**
- State the result plainly: the sequence encoder did not earn its place. The contribution of
  STRIDE is the additive discrete-time hazard model with (a) hand-built progression features
  (cumulative, persistence, recovery, momentum, own-baseline), (b) event tokens with attention
  weights, and (c) exact, complete explanations, at the accuracy of the best glass-box models.
- "Time context" is carried by the progression features, not by the transformer. Whether those
  features matter is a separate question, answered by the progression experiment below.
- A negative result with a clean test is worth reporting: three settings (weak penalty without
  current-term features, weak penalty with them, strong penalty with them) tell the whole story.

**Limits**
- Two real semesters: a sequence model has little sequence to work with there. In the simulated
  semesters the trajectories come from a simulator that may not contain the kind of order
  effects a transformer could exploit.
- One architecture and one search budget (30 trials); no claim about sequence models in general.

---

## Refinement: recourse over the rest of the semester (2026-12-09)

**Done**
- `recourse.py`: a second horizon, `rest` (config `recourse.horizons`). A student flagged after
  Seq1 is judged after the exam, with BOTH remaining assessments (Seq2 and the exam) moved to
  the target mark; attendance and fee payment as before. The one-assessment horizon (`next`) is
  unchanged and its numbers are identical to the earlier run. `horizon` is a new column in
  `results/recourse_{cases,groups,gaps}.csv`.
- Tested: both remaining assessments change, Seq1 and earlier semesters do not; the unchanged
  copy reproduces STRIDE's risk (0.00005) for the new cases too.
- Cases: 691 (real), 1,069 (semi).

**Key numbers (of the students still flagged at the point of judgement)**

| | real, one assessment | real, rest of semester | semi, one assessment | semi, rest of semester |
|---|---|---|---|---|
| a counterfactual exists | 98.4% | 99.7% | 81.6% | 86.8% |
| feasible (at most +4 points) | 43.3% | 59.8% [55.9, 64.2] | 47.6% | 55.4% [52.3, 58.7] |
| within observed gains | 12.3% | 15.4% [12.8, 18.2] | 21.8% | 25.6% [22.8, 28.2] |
| mark needed / gain over Seq1 | 11.3 / +4.7 | 10.5 / +4.0 | 12.7 / +3.8 | 12.1 / +3.3 |

- The bound for "within observed" is tighter over two assessments (+1.7 points in the real
  layer against +2.0): students' marks move even less over the semester as a whole.
- By gender, rest of semester: no difference (real: feasible -3.0 points [-10.6, +4.4], within
  observed -2.3 [-7.7, +3.3]; semi: -2.8 and +0.9, intervals include zero).

**Reading**
- Acting on both remaining assessments lowers the mark that is needed (10.5 instead of 11.3)
  and raises the 4-point feasibility from 43% to 60%. Inside the range of gains that flagged
  students actually achieve, it moves recourse only from 12% to 15% in the real layer.
- The earlier conclusion stands: the model says a sustained pass-level performance clears the
  flag, and almost no flagged student in this data delivers one. For the DSS, an early flag is
  worth more than a late one, but marks alone rarely reverse it within the semester.

**Open issues**
- As before: even spread over units, target mark for missed units, generated course marks.
- A horizon into the next semester is still not covered.

---

## Refinement: what the earlier semesters add, semester by semester (2026-12-09)

The thesis emphasis ("patterns establish over several semesters"), asked of the data directly.

**Done**
- `src/stride/models/progression.py`, `configs/progression.yaml`, `tests/test_progression.py`.
- For each semester k >= 2, two STRIDE models trained on that semester's rows only: full, and
  without the earlier semesters' academic record (cumulative, pass-mark persistence, recovery
  history, momentum, own-baseline deviation; those state-token entries zeroed). The change from
  Seq1 to Seq2 within the current semester is present information and is kept. Same folds, seeds
  and settings; 16 runs of 25 fits in `artifacts/stride_progression/`.
- Paired difference with 95% bootstrap over students (500), per semester and checkpoint.
- Outputs: `results/progression_value.csv`, `results/figures/progression_value_semi.png` (+ pdf).
- Two designs were discarded. (1) Removing the whole momentum family also removed the Seq1-to-Seq2
  change of the current semester. (2) Removing the history from the single model fitted across
  semesters failed its own check: in semester 1, where all 18 removed features are constant or
  missing (verified), the reduced model was still worse (AUPRC -0.07), so that design measured
  model flexibility as well as information. Per-semester models share nothing across semesters.
  `train.py` gained `keep_features` for this.

**Key numbers: without the earlier record minus full**

| layer, label | semester | after Seq1: AUROC / AUPRC | after the exam: AUROC / AUPRC |
|---|---|---|---|
| real, this semester | 2 | -0.004 [-0.006, -0.003] / -0.023 [-0.043, -0.008] | +0.001 [-0.000, +0.002] / +0.009 [-0.005, +0.023] |
| real, two semesters | 2 | -0.008 [-0.012, -0.003] / -0.017 [-0.024, -0.009] | -0.003 [-0.007, +0.002] / -0.005 [-0.011, +0.002] |
| semi, this semester | 3 | -0.002 [-0.005, +0.001] / -0.017 [-0.032, -0.003] | -0.003 [-0.006, -0.001] / -0.016 [-0.028, -0.004] |
| | 4 | 0.000 / -0.016 [-0.046, +0.014] | -0.001 / -0.015 [-0.037, +0.010] |
| | 5 | -0.007 [-0.012, -0.002] / -0.052 [-0.082, -0.022] | -0.006 [-0.011, -0.002] / -0.043 [-0.071, -0.016] |
| | 6 | -0.003 / -0.009 [-0.087, +0.065] | -0.002 / -0.037 [-0.110, +0.022] |

Levels, real semester 2 after Seq1: AUROC 0.986 full, 0.982 without; AUPRC 0.861 and 0.838.

**Reading**
- The earlier record does add to the prediction, and it adds most when it should: right after
  Seq1, before the current semester has produced many marks. By the exam of real semester 2 the
  semester's own marks have replaced it entirely.
- It matters more for the longer horizon (dropout within two semesters), where the current
  semester alone says less.
- The size is modest: about 0.02 AUPRC in the one real semester that can be tested, up to 0.05
  in simulated semester 5. In this data the current semester's marks carry most of the signal.
- No steady growth with the semester in the simulation (clear in semesters 3 and 5, not in 4 and
  6, where there are few dropouts).

**What this means for the thesis**
- "Progression matters" can be claimed for early-in-semester warning and for the longer horizon,
  with these numbers. It cannot be claimed as "most of the pattern": the data do not show that.
- Together with the encoder experiment: time context is carried by the hand-built progression
  features; they earn a small, measurable place; a sequence model on top of them does not.
- The explanation side of progression is independent of this and stands (T18: history and
  recent change take over the explanation from semester 2 on).

**Limits**
- One real semester with any history (semester 2, one earlier semester). The interesting case,
  several real semesters of history, is not in the data.
- Per-semester models have fewer training rows than the pooled final model; levels differ
  slightly from the final model's, the paired differences are like for like.

---

## T14 revisited: flags judged against need, not only against leaving (2026-12-09)

The user's concern with T14: it looks at dropouts only, but students who fail and stay are also
students the DSS should bring forward; scored against "did the student leave?" such a flag
counts as a false alarm.

**Done**
- `src/stride/fairness/need.py`, `tests/test_need.py`. No training: the out-of-fold flags of T21.
- Each student-semester is "leaves", "stays, failed the semester" (passed fewer than half of the
  enrolled units, the project's own rule of T5) or "stays, passed". In need = the first two.
  The semester's outcome is used only to judge the flags.
- Flags: risk flag at 10% and at 20% capacity, anomaly flag, either.
- Outputs: `results/flags_vs_need_summary.csv` (who is flagged, what the flagged are, ranking
  quality for each target), `flags_vs_need_detection.csv` (per student-semester: flagged at Seq1,
  in the semester, never; per semester), `flags_vs_need_gaps.csv` (by group, 95% bootstrap).

**Key numbers, real layer, with fee flags (6,902 student-semesters: 520 leave, 816 fail and stay, 5,566 pass)**

| | top 10% flagged | top 20% flagged |
|---|---|---|
| flagged students who leave | 61% | 37% |
| flagged students who fail and stay | 38% | 48% |
| flagged students who were fine | 0.7% | 15% |
| leavers flagged in the semester | 89% | 99% |
| failing stayers flagged in the semester (at Seq1) | 41% (33%) | 87% (78%) |
| failing stayers never flagged | 59% | 13% |
| students who pass, ever flagged | 0.3% | 5.7% |

- Students in need are 19% of the cohort at a checkpoint (7.5% leave, 11.8% fail and stay): more
  than a 10% capacity can hold.
- The risk score ranks need almost as well as leaving: AUROC 0.974 for "in need" against 0.980
  for leaving; among stayers it separates failing from passing at 0.959. The model was trained
  on leaving only.
- By semester (top 10%): 51% of failing stayers are flagged in semester 1, 24% in semester 2
  (there the leavers alone nearly fill the capacity).
- Anomaly flag: 69% of its flags are on students who pass; it reaches 6% of failing stayers.
  With either flag, coverage of failing stayers rises only from 41% to 47%.
- By group, failing stayers flagged in the semester: gender +6.1 points [-1.5, +14.3] at 10%,
  -1.3 [-6.4, +3.6] at 20%; marital +2.8 [-6.5, +13.6]. No difference among leavers. Among
  students who pass, men carry a flag slightly more often at 20% capacity (7.2% vs 5.0%,
  +2.2 [+0.8, +3.7]). International and special needs: marked as too small.
- Without fee flags: the same picture.

**Semi layer (method demonstration)**
- Top 10%: 50% of flagged leave, 27% fail and stay, 23% were fine; failing stayers flagged in
  the semester 38% (75% at 20% capacity). AUROC for need 0.941 against 0.993 for leaving.
- Students who pass are flagged more often when male (+1.8 points [+0.6, +2.8] at 10%).

**Reading**
- The flags are better than the accuracy tables suggested. In the real layer practically every
  flagged student either leaves or fails the semester; "false alarms" in T12's sense are
  students who need the adviser anyway.
- The limit is capacity, not ranking. One student in five is in need and one in ten is flagged;
  the model puts leavers first, so most failing stayers fall below the line. At 20% capacity
  87% of them are reached, and 85% of the flags are still on students in need.
- Failing stayers are flagged about equally across groups. The anomaly flag is not a way to
  find them: it marks a change against the own record, and most failing stayers were failing
  already.
- For the DSS: if the aim includes students who should be at risk on their record, the
  capacity is the setting to raise (or a second list ranked by the same score among unflagged
  students). A second model trained on "fails the semester" is possible but not needed for
  ranking: the present score already separates failing from passing stayers at 0.96.

**Open issues**
- "Failed the semester" is one definition of need; a mean mark below 10 or outstanding failed
  units would give other counts.
- The capacity of 10% was fixed in the task list; this entry does not change it anywhere.
- Flags are thresholded per checkpoint over all enrolled students, as before.

---

## Watch list: a second tier in the DSS (2026-12-09)

Decided by the user after "T14 revisited".

**Done**
- The risk flag is unchanged (top 10% at a checkpoint), so every earlier result holds.
- New: a **watch list** = the students ranked next by the same score, up to 20% of the cohort
  (`watch_capacity` in `configs/app.yaml`). Never both: a student has the risk flag, or is on the
  watch list, or neither (tested; together they are exactly the top 20%).
- `dss.py`: `watch` column in the cohort and history data; `route(..., watch=)` routes
  watch-list students by the same rule as flagged ones (financial aid / adviser / both).
  Sanctions are still not an argument, and every listed student gets a route (tested).
- Cohort page: a "Watch list" count, a column, and filters "Flagged and watch list" and "Watch
  list only". Student page: the flag reads "Watch list" for such a student.
- Fairness page: a table "Who the flags reach, judged against need", for the flag list (10%) and
  with the watch list (20%), per layer.
- Thesis tables: `results/thesis/flags_against_need_{real,semi}.csv`.
- Screenshots retaken. Full suite: 321 tests pass.

**Key numbers (from "T14 revisited")**
- Real layer: failing stayers reached in the semester 41% with the flag alone, 87% with the watch
  list; leavers 89% and 99%. With the watch list 15% of listed students were fine, against 0.7%.
- Semi layer (what the app shows): 38% and 75%; 43% of listed students were fine, against 23%.
- In the app's data the watch list routes 2,769 rows to the adviser, 404 to financial aid and 28
  to both.

**Open issues**
- The watch list doubles the adviser's list. Whether an institution can act on 20% is its call;
  the 10% flag remains the first priority.
- The upload page still shows its own "top 10% / top 20%" flags from project thresholds; it was
  not changed.

---

## Watch list by risk level instead of a fixed share (2026-12-09)

Decided by the user. Supersedes the size rule of the previous entry ("the next 10%"); everything
else in that entry stands.

**Why.** A fixed 20% suits a cohort in which a fifth is in need (real layer: 19%). In the
simulated semesters fewer are (21%, 14%, 12%, 8% in semesters 3-6), so a fixed 20% must list
students who are fine: 43% of listed rows there, and at least 29% even with a perfect ranking.

**Done**
- `need.py`: `watch_levels` compares lists defined by a risk level (0.5% to 10%) with the fixed
  top 20% and with the flag alone, overall and per semester:
  `results/flags_vs_need_watch_levels.csv`.
- Adopted: `watch_risk: 0.02` in `configs/app.yaml` (replaces `watch_capacity`). Watch list =
  no risk flag and predicted risk of leaving this semester of at least 2%. The level was chosen
  as the one that reproduces the top 20% in the real layer; it is a design choice.
- `dss.py`, cohort page, fairness page (table "Who the lists reach, judged against need", per
  semester) and tests updated; screenshots retaken.

**Key numbers (risk flag + watch list)**

| | listed | failing stayers reached | leavers reached | listed who were fine |
|---|---|---|---|---|
| real layer, fixed top 20% | 20.0% | 87% | 99% | 15% |
| real layer, risk of at least 2% | 19.7% | 86% | 99% | 14% |
| semi layer, fixed top 20% | 20.0% | 75% | 99% | 43% |
| semi layer, risk of at least 2% | 13.7% | 56% | 99% | 29% |
| semi layer, risk flag only | 10.0% | 38% | 92% | 23% |

Per semester in the semi layer (risk of at least 2% / fixed 20%): listed 22% / 20%, 11% / 20%,
10% / 20%, 10% / 20%; failing stayers reached 63% / 59%, 46% / 80%, 48% / 78%, 70% / 96%;
listed who were fine 26% / 21%, 22% / 43%, 31% / 53%, 43% / 61%.

**Reading**
- In the real layer nothing changes: the level gives the list the fixed share gave.
- In the simulated semesters the list now shrinks with the risk: from semester 4 on almost
  nobody outside the risk flag has a 2% risk of leaving, so the watch list is nearly empty.
- That is the trade-off, and it is a real one: the list is cleaner (29% fine instead of 43%)
  and reaches fewer failing stayers (56% instead of 75%). The score is a risk of LEAVING; in
  later semesters students who fail but are not at risk of leaving score low, and a level on
  that score lets them go. A list meant to catch every failing student would need a score for
  failing, not for leaving.
- From semester 5 on even the 10% risk flag is larger than the share in need (12% and 8%), which
  is why 31% to 43% of flagged rows there are students who were fine.

**Open issues**
- One level for all semesters and both layers; an institution would set it to its capacity.
- Lower levels buy coverage at a known price (`flags_vs_need_watch_levels.csv`): at 0.5% the
  semi-layer list reaches 73% of failing stayers with 40% of listed rows fine.
- A model for "fails the semester" has not been built.

---

## A second score: probability of failing the semester or leaving (2026-12-09)

Decided by the user. Supersedes the watch-list rule of the previous entry (leaving risk of at
least 2%); the risk flag and the leaving model are unchanged.

**Why.** The leaving risk ranks failing-but-staying students well in semesters 1-2 but not later,
and a watch list built on it either lists many students who are fine (fixed share) or misses
failing stayers (risk level).

**Done**
- `src/stride/models/need_score.py`, `configs/need_score.yaml`, `tests/test_need_score.py`.
  `train.py`: a single-cause label can now be any 0/1 column of the table (`SINGLE_CAUSES`).
- Label `y_need` = leaves at the end of the semester, or passes fewer than half of the enrolled
  units. Same STRIDE (final settings), features, folds and seeds; 3 runs x 25 fits in
  `artifacts/stride_need/`. The label is never an input (tested). Cross-validated only.
- Outputs: `results/need_cv_predictions.csv`, `need_score_accuracy.csv`, `need_score_watch.csv`
  (lists by need-score level against the earlier rules, per semester), `need_score_gaps.csv`.
- App: watch list = no risk flag and need score of at least 0.5 (`watch_level` in
  `configs/app.yaml`, replaces `watch_risk`). Cohort page shows the need score as a column; the
  student page shows it as a number; the fairness page compares the lists per semester.
  The level 0.5 ("more likely than not") was fixed as the natural reading of a calibrated
  probability; the table of levels is in `need_score_watch.csv`.

**Accuracy of the need score (out-of-fold, all checkpoints)**

| | real layer | semi layer (demonstration) |
|---|---|---|
| AUROC for "in need": need score / leaving risk | 0.992 / 0.974 | 0.987 / 0.941 |
| AUPRC for "in need": need score / leaving risk | 0.972 / 0.937 | 0.941 / 0.791 |
| failing against passing among stayers (AUROC) | 0.988 / 0.959 | 0.983 / 0.903 |
| calibration error of the need score | 0.004 | 0.004 |

**Lists (risk flag + watch list)**

| | listed | failing stayers reached (at Seq1) | leavers reached | listed who were fine |
|---|---|---|---|---|
| real, risk flag only | 10.0% | 41% (33%) | 89% | 0.7% |
| real, leaving risk of at least 2% (before) | 19.7% | 86% (81%) | 99% | 14% |
| real, need score of at least 0.5 (adopted) | 19.0% | 91% (81%) | 99% | 8% |
| semi, leaving risk of at least 2% (before) | 13.7% | 56% (47%) | 99% | 29% |
| semi, need score of at least 0.5 (adopted) | 15.7% | 90% (74%) | 98% | 21% |

- Semi layer per semester with the adopted list: failing stayers reached 89%, 89%, 89%, 97% in
  semesters 3-6 (before: 63%, 46%, 48%, 70%); listed 21%, 15%, 14%, 12% of students.
- The 21% of listed students who were fine in the semi layer are mostly the risk flag's own
  (23% of flagged rows there); the watch list adds few.
- Without fee flags (real): 91% reached, 9% fine. AUROC for need 0.992.
- By group, adopted list. Failing stayers reached: gender +2.9 points [-1.1, +7.4] (real),
  +3.1 [-1.0, +6.8] (semi); marital +7.1 [+2.5, +10.7] (real: 96% against 89%), -0.6 (semi).
  Students who pass and are listed at some point: men more often than women, 5.6% against 2.6%
  (+2.9 [+1.6, +4.3]) in the real layer and 8.4% against 5.3% (+3.1 [+1.8, +4.4]) in the semi
  layer. International and special needs: marked as too small.

**Reading**
- A score trained on the outcome an adviser cares about does clearly better at it than the
  leaving risk: the list is about the same length, reaches more failing students who stay and
  lists fewer students who were fine. The gain is largest in later semesters, where failing and
  leaving come apart.
- The two-tier design now reads: risk flag = most likely to leave (top 10%); watch list = more
  likely than not to fail the semester or leave.
- Fairness: failing students are reached about equally. Men who pass are listed about twice as
  often as women who pass. That is the same pattern as the semester-1 ranking gap: more men have
  failing marks during the semester and pass in the end. The cost is an unneeded adviser
  contact, not a withheld one; it should be reported.

**Open issues**
- No explanation breakdown for the need score yet (the student page explains the leaving risk).
  The T18 machinery would work on these models unchanged.
- No holdout test for this score; the holdout was spent before it existed.
- The need label counts a student with no enrolled units as not failing.
- Routing of watch-list students still uses the fee-related share of the LEAVING risk.

---

## Model tables, pipeline update and the end-to-end run (2026-12-15/16)

**Model details and comparison (asked for by the user)**
- `src/stride/eval/model_card.py`, `tests/test_model_card.py`.
- `results/thesis/model_details.csv`: one row per property, one column per model (kind, what
  it predicts, inputs, missing values, settings and how they were chosen, size, training, time
  for one fit, kind of explanation, non-linearity, interactions, causes, headline accuracy and
  calibration). Sizes and times are measured (`results/model_sizes.csv`): STRIDE 6,005
  parameters in the additive head + 21,505 in the event encoder, about 32 s per fit; logistic
  regression 171 coefficients, 1 s; EBM 56 shape functions, 1 to 2 min; CatBoost 500 trees,
  about 50 s.
- `results/thesis/model_differences_{real,semi}.csv`: STRIDE minus each model per metric and
  scope, cross-validation and holdout, with interval and verdict;
  `model_scoreboard.csv`: counts of better / no difference / worse.
- Real layer, 15 comparisons per model (better / no difference / worse):
  cross-validation: logistic regression 4 / 11 / 0, EBM 10 / 5 / 0, CatBoost 5 / 7 / 3;
  holdout: logistic regression 0 / 15 / 0, EBM 6 / 9 / 0, CatBoost 2 / 13 / 0.
  The three cross-validated losses to CatBoost are precision and AUROC on this-semester
  dropout; none is confirmed on the holdout. STRIDE beats CatBoost on the two-semester label.
- The app's Model comparison page shows the details table, the scoreboard and the differences.

**Pipeline**
- `stride.pipeline` now has 26 steps (27 since the `final_outcome` step of 2026-12-16): added `gender_gap`, `need`, `need_score`,
  `design_sensitivity`, `model_card`, `unseen_uploads`; the encoder and progression experiments
  joined the optional group. The one-time holdout test is deliberately not a step.

**End-to-end run**
- `python -m stride.pipeline` in one go (one interruption when the laptop was closed during step
  4; restarted with `--from baselines`). All steps finished without error in about 4 hours.
- It ran on the saved STRIDE models (training steps skip fits already on disk); the comparison
  models, every evaluation, every bootstrap and every table were recomputed.
- Compared with the committed files: of 167 tracked result files, 149 are byte-identical. The 18
  that differ: 13 PDF figures (embedded creation time only), the two files with measured fit
  times, and the three worked-case tables, which had not been re-exported since the need score
  was added and gained its column.
- So the pipeline order is right and the numbers are reproducible from one command, given the
  saved models.

**Decisions**
- TabPFN: not run and judged not necessary (optional in the plan; unsuited to this data size
  without a GPU).
- A test on another institution's data is not possible (no such data); it stays a limitation.
- A full retrain from an empty `artifacts/` folder (about 20 hours with the newer steps) was
  not done; the seeds are fixed, but bit-identical retraining on another machine is not claimed.

## Retraining check (2026-12-16)

**Question.** Do the saved STRIDE models come back when they are trained again from nothing?

**What was done**
- `python -m stride.models.retrain_check all` retrains the six runs of `configs/stride.yaml`
  (5 seeds x 5 folds each, 150 fits, about 1 h 45 min) into `artifacts/retrain_check/`, then
  compares every fit with the saved one in `artifacts/stride/` (read only): largest difference
  in the weights and in the out-of-fold predictions.
- Results: `results/retrain_check_fits.csv` (one row per fit) and
  `results/retrain_check_runs.csv` (one row per run).

**Result**
- Real layer (`real_flags`, `real_noflags`, `real_flags_h`, `real_noflags_h`): all 100 fits have
  bit-identical weights and identical prediction files. The headline results are exactly
  reproducible by retraining on this machine.
- Simulated layer (`semi_flags`, `semi_flags_h`): 16 of 50 fits are bit-identical. The others
  differ by at most 0.005 in a weight and 0.00008 in a single fit's prediction; the predictions
  averaged over seeds differ by at most 0.000002. AUROC is unchanged to 16 digits in both runs;
  AUPRC is unchanged in `semi_flags` and changes in the 8th decimal in `semi_flags_h`.
- Reading: the seeds fix the result. The small differences in the simulated layer are not
  explained by a test; the likely cause is the order of floating-point sums when training runs
  on several CPU threads (the simulated layer has longer sequences and bigger batches), which
  was not checked by a single-thread run.

**Open**
- Only the six main runs were retrained. The other training steps (sensitivity runs, ablations,
  discipline bias, second score; about 13 hours) were not.
- Same machine and same library versions. Bit-identical retraining on another machine is not
  claimed.

## Review: exit rule, final outcome, recourse restated (2026-12-16)

An outside review of `STRIDE_AS_BUILT.md` raised three points. All three were followed up.

**1. Is the semester-1 label built from its own inputs? No.**
- `data/stride_real/simulate_semi.py`, `assign_exits`: for students whose final status is
  dropout, exit after semester 1 = no evaluations and no passes in SEMESTER 2 (220); exit after
  semester 2 = assessed in semester 2 but nothing passed (430); otherwise placed in semesters
  3-6 by the simulator (771). No semester-1 checkpoint sees semester-2 data.
- It remains an inferred timing. The rule is now written out in `STRIDE_AS_BUILT.md` section 2.

**2. A rule-free result: the real final outcome**
- `src/stride/models/final_outcome.py`, `configs/final_outcome.yaml`,
  `tests/test_final_outcome.py`; pipeline step `final_outcome` (27 steps now).
- Label `y_final_dropout`: final status dropout (1) against graduate (0); the 794 students still
  enrolled are left out. Label only (tested: never a feature). Real layer, with and without fee
  flags. Same STRIDE settings, folds and seeds (2 runs x 25 fits in `artifacts/final_outcome/`),
  same three comparison models. Cross-validated only: the holdout was not touched.
- Outputs: `results/final_outcome_cv_predictions.csv`, `_accuracy.csv`, `_differences.csv`,
  `_rankers.csv`, `_gender.csv`.

Semester 1, after the exam: 2,904 development students, 1,137 dropouts.

| model | AUROC, flags | AUROC, no flags | AUPRC, flags | ECE, flags |
|---|---|---|---|---|
| STRIDE | 0.930 [0.919, 0.940] | 0.917 [0.906, 0.927] | 0.927 | 0.013 |
| logistic regression | 0.932 [0.922, 0.942] | 0.915 [0.904, 0.927] | 0.927 | 0.020 |
| EBM | 0.920 [0.909, 0.931] | 0.902 [0.890, 0.914] | 0.915 | 0.053 |
| CatBoost | 0.917 [0.906, 0.928] | 0.894 [0.883, 0.907] | 0.909 | 0.039 |

- STRIDE minus model (AUROC, flags): logreg -0.002 [-0.007, +0.003], EBM +0.010
  [+0.003, +0.016], CatBoost +0.013 [+0.006, +0.019]. The same at Seq1, Seq2 and pooled.
- STRIDE by checkpoint: 0.923 (Seq1), 0.926 (Seq2), 0.930 (exam); all checkpoints 0.933.
- Fee flags are worth +0.013 AUROC on this label (nothing on the this-semester label). They are
  undated, so 0.917 is the conservative figure.
- One visible feature alone (share of units not passing): AUROC 0.942 for the timing label
  (STRIDE 0.963) and 0.899 for the final outcome (STRIDE 0.930).
- The this-semester score ranks the final outcome at only 0.872; the two-semester score at 0.928.
- Gender (STRIDE, flags): AUROC 0.917 women, 0.940 men (+0.023 [+0.003, +0.044]); with women's
  mix of marks 0.000 [-0.019, +0.017]. Dropouts missed at a risk of 0.5: women 25.6%, men 17.8%
  (-7.9 points [-12.4, -3.1]; -11.4 without flags; negative for all four models, interval
  touching zero for EBM only). Graduates flagged: 4.3% against 5.8% (+1.6 [-0.7, +3.9]).

**Reading**
- The rule-free AUROC is lower (0.93 against 0.96), as expected for a longer horizon, and the
  model ranking is the same as on the two-semester label.
- The gender picture depends on the horizon. For leaving this semester men are ranked less well
  and nobody is missed more. For the final outcome women who drop out are missed more often,
  because more of them have passing marks in semester 1 (39% of female dropouts against 29% of
  male dropouts have a mean of 10 or more at the semester-1 exam; checked). The thesis must not say "missed
  dropouts do not differ by gender" without naming the label.

**3. Recourse restated**
- Real-layer Seq1 / Seq2 / Exam marks are generated around the unit's final mark
  (`expand_real.py`: Seq = final + normal noise, sd 1.8). The gains flagged students "actually
  make" within a semester therefore come from the generator. The real-layer `within_observed`
  rates (12.3%, 15.4%) are withdrawn as evidence about students; the files are unchanged.
- What stands: the needed mark (about 10 to 11), that a counterfactual exists (98.4%, 99.7%),
  and the curve of needed gains as a property of the model. Simulated-layer rates stay a method
  demonstration.

**Open**
- No holdout test for the final-outcome models. Leaving out students still enrolled selects on
  the outcome (the usual practice on this dataset).
- Thesis tables added: `results/thesis/final_outcome_real.csv` and `final_outcome_gender_real.csv`
  (`thesis.py`, `final_outcome_tables`).
- The abstract is rewritten in `ABSTRACT.md`, with the source file of every figure.

## Second review: need score by checkpoint, wording, thesis chapters (2026-12-16)

An outside review of the thesis draft. Followed up as below; nothing was retrained and the
holdout was not touched.

**1. Need score and watch list at the exam checkpoint: the reviewer is right**
- At day 120 all marks are visible and the final mark is a fixed combination of them, so
  "stays and fails the semester" is computable. Checked: `cur_not_passing_share` alone ranks
  failing against passing stayers at AUROC 0.995 (real) and 0.9999 (semi) after the exam; the
  need score reaches 0.995 in both. The leakage test cannot see this (the inputs are visible).
- `need_score.py`: `need_score_accuracy.csv` now has the scopes "after Seq1 / Seq2 / the exam" and
  the one-feature ranker; `need_score_watch.csv` has reach and composition for lists raised at
  Seq1 and by Seq2 (`*_at_seq1`, `*_by_seq2`).

| failing against passing stayers (AUROC) | need score | leaving risk | one feature |
|---|---|---|---|
| real: Seq1 / Seq2 / exam | 0.982 / 0.987 / 0.995 | 0.948 / 0.958 / 0.975 | 0.967 / 0.977 / 0.995 |
| semi: Seq1 / Seq2 / exam | 0.973 / 0.980 / 0.995 | 0.879 / 0.901 / 0.930 | 0.959 / 0.972 / 1.000 |

| risk flag + watch list (need score >= 0.5) | listed | failing stayers reached | leavers reached | listed who pass |
|---|---|---|---|---|
| real: at Seq1 / by Seq2 / in the semester | 18.9% / - / 19.0% | 81% / 86% / 91% | 98% / 99% / 99% | 10.7% / 9.7% / 8.2% |
| real, risk flag only: at Seq1 / by Seq2 / in the semester | 10.0% | 33% / 38% / 41% | 79% / 84% / 89% | 1.6% / 1.1% / 0.7% |
| semi: at Seq1 / by Seq2 / in the semester | 15.5% / - / 15.7% | 74% / 82% / 90% | 95% / 96% / 98% | 24% / 24% / 21% |

- Reading: the need score's value is before the exam (ahead of the single feature by 0.015 and of
  the leaving risk by 0.034 at Seq1, real layer). The early-warning figure for the watch list is
  81% at Seq1. Real-layer early checkpoints are themselves helped by the generated Seq marks.

**2-5. Text corrections** (`RESULTS.md`, `METHODOLOGY.md`, `ABSTRACT.md`)
- CatBoost: "slightly behind in cross-validation on leaving this semester, ahead on the longer
  horizons, indistinguishable on held-out students" (was "level with").
- Two-semester label: its simulated timing after semester 2 is now stated where its results are.
- The two intervals of the semester-1 gender AUROC gap ([-0.076, -0.012] with 1,000 resamples in
  T13, [-0.078, -0.015] with 500 in the decomposition) are explained in a note, not rerun.
- Limitation 1 now lists every result it affects; a new limitation states that the exam
  checkpoint is close to "after results". Limitations renumbered (12).
- Abstract cut to 298 words; quotes the Seq1 reach (33% to 81%).

**6. Additions**
- Section 3.2.6 data protection and ethics. Licence checked on the UCI page on 2026-12-16:
  CC BY 4.0, DOI 10.24432/C5MC89. The page does not itself say the data are anonymised; the text
  says only that the records contain no names or identifiers.
- Hardware and compute time in 3.13 (about 18 h for the pipeline, from the step durations in
  `pipeline.py`; an estimate, not a measured single run).

**7. Chapters**
- Drafted: `INTRODUCTION.md` (chapter 1), `DISCUSSION.md` (chapter 5). `build_draft.py` assembles
  `THESIS_DRAFT.md` from the chapter files.
- NOT drafted: chapter 2 (literature review). The earlier review document and the collected
  papers are not in this repository, and citations were not invented. Chapter 1 has one
  placeholder for references on dropout.

**Open**
- The university's abstract word limit is not known.
- `make all` was not rerun in full: only `need_score evaluate` changed results.
- Done later the same day: the app's fairness page shows two tables, "Who the lists reach at the
  first assessment (Seq1)" first and "over the whole semester" second, each with a note
  (`dss.audit`, `AUDIT_NOTES`); screenshot `05_fairness_audit.png` retaken.
