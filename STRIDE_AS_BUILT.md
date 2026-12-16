# STRIDE as built: specifics for the abstract and methodology

State of the project on 2026-12-16 (updated the same day after the review: exit rule, final-outcome
result, recourse restated). Every number here comes from a file in `results/` and an entry
in `NOTES.md`; the source is named at each section. Where this file and an early `NOTES.md` entry
disagree, this file follows the later entry.

Two labels are used throughout:
- **Real layer** = semesters 1-2 of 4,424 real students. All headline results.
- **Simulated layer** = semesters 3-6, simulated to end in each student's real outcome. Method
  demonstration only, never real performance.

---

## 1. What changed from the original plan

| Planned | As built | Why |
|---|---|---|
| A causal transformer over term tokens drives the prediction | The transformer is still in the code but does not affect the prediction | Its only route to the output is the residual, which is penalised to near zero. Tested: even when freed it adds at most +0.0005 AUROC |
| Small neural residual with a light penalty (0.0025, chosen by the search) | Residual penalty 0.25 | With the light penalty 47% of flagged real-layer predictions had an incomplete explanation; now 0% |
| Current-term marks enter only as event tokens | The 11 current-term summary features also sit in the additive head | AUPRC at the headline checkpoint rose from 0.464 to 0.581 |
| One score (risk of leaving) and one flag | Two scores and three signals: risk flag, watch list, anomaly flag | Judged against "leaves or fails", the 10% flag misses 59% of failing students who stay |
| Recourse (DiCE) | DiCE searching STRIDE itself, no stand-in model | A CatBoost stand-in was tried and withdrawn |
| TabPFN optional | Not run | Unsuited to this data size without a GPU |
| Holdout touched once | Done once (2026-12-08); the script refuses to run again | Hard rule 6 |

**One-sentence description to use:** STRIDE is an additive discrete-time competing-risks hazard
model with neural shape functions over hand-built progression features and attention-weighted
current-semester events, whose prediction is exactly the sum of named contributions.

**Do not write** that the transformer or "sequence modelling" produces the accuracy, or that STRIDE
is more accurate than the comparison models. Neither is supported (sections 6 and 8).

---

## 2. Data

Source: `NOTES.md` "T2 and T3 on both layers", "Semi-synthetic layer generator".

- 4,424 students (Realinho dataset). Outcomes: 1,421 dropouts (650 in semesters 1-2, 771 in
  semesters 3-6), 2,209 graduated, 794 censored at semester 6.
- Real layer: semester totals are real; course-level Seq1 / Seq2 / Exam marks are generated to be
  consistent with them, without the outcome.
- Simulated layer: `simulate_semi.py`, seed 7. Adds dated fees, payments, sanctions and admin
  events. Exit reasons there: academic 576, unpaid fees 195.
- Rows: enrolments 156,543; student-terms 22,192; fees 13,344; payments 13,461; sanctions 716;
  admin events 3,374.
- `forced = 1`: 350 students (included by default, excluded in a sensitivity run).
- Semester calendar: fees due day 30, Seq1 day 45, Seq2 day 90, Exam day 120, results day 135.
  Pass mark 10/20.

**Risk sets** (identical at the three checkpoints of a semester)

| layer | semester | at risk | dropouts | rate | dropout within two semesters |
|---|---|---|---|---|---|
| real | 1 | 4,424 | 220 | 5.0% | 1,079 |
| real | 2 | 4,204 | 430 | 10.2% | 1,035 |
| simulated | 3 | 3,774 | 429 | 11.4% | 718 |
| simulated | 4 | 3,345 | 176 | 5.3% | 342 |
| simulated | 5 | 3,169 | 113 | 3.6% | 166 |
| simulated | 6 | 3,056 | 53 (+2,209 graduate) | 1.7% | 53 |

**How exit timing is set in semesters 1-2** (`simulate_semi.py`, `assign_exits`). The source data
give only the final status, not the semester of leaving. For students whose final status is
dropout:
- exit after semester 1 = no evaluations and no passes in semester 2 (220 students);
- exit after semester 2 = assessed in semester 2 but nothing passed (430);
- otherwise the exit is placed in semesters 3-6 by the simulator (771).

The semester-1 label therefore depends on semester-2 data only, which no semester-1 checkpoint
sees: it is not built from its own inputs. It is still an inferred timing, not an observed one. A
result that needs no rule is in section 8.7.

- Checkpoint index: 65,916 rows = one per student, semester and checkpoint while enrolled
  (18 checkpoints: 6 semesters x Seq1, Seq2, Exam).
- **Headline checkpoint:** semester 1, after the exam.

---

## 3. The flow, end to end

```
raw CSVs
  -> loaders with validation (row counts, no rows after exit)
  -> checkpoint index (risk set, labels, split by student)
  -> visibility view: the only way features read data ("as of day d of semester k")
  -> (a) 60 checkpoint features in 10 families     (b) event tokens of each term
  -> STRIDE (additive hazard head; one model per layer)   and   3 comparison models
  -> 5-fold cross-validation grouped by student, 5 seeds averaged -> out-of-fold predictions
  -> accuracy  |  fairness audit  |  explanation breakdown and checks
  -> risk flag + second score -> watch list + anomaly flag -> routing
  -> recourse (DiCE on STRIDE)
  -> prototype (5 pages) and thesis tables / figures
  -> final test on the 20% holdout, once
```

One command regenerates everything except the holdout test: `make all` (27 steps,
`python -m stride.pipeline`).

### Split
- 20% of students held out (885 students, 284 dropouts), stratified on status and exit semester,
  seed 7. The remaining 3,539 development students are in 5 folds grouped by student.
- Layers are trained and reported separately. The real layer is run with and without the two
  undated fee flags.

### Leakage control
- `visible_data(ds, sem, day)` exposes earlier semesters in full, current-semester marks only
  once their day has passed, events dated up to the day, and never the current final mark, pass
  status, term aggregates, outcomes or audit attributes.
- A checker replaces everything invisible with garbage at each of the 18 checkpoints and fails if
  any feature changes. 11 deliberately leaky features are each caught.

---

## 4. Labels

| label | meaning | use |
|---|---|---|
| `y_dropout` (main) | leaves by the end of this semester | risk flag, headline results |
| `y_dropout_h` (secondary) | leaves by the end of semester k + 2 | longer horizon |
| `y_need` (second score) | leaves at the end of the semester, **or** stays and passes fewer than half of the enrolled units | watch list |

- Real layer: one cause (dropout). Simulated layer: three competing causes (academic dropout,
  fee-related dropout, graduation).
- "In need" = leaves or fails the semester. In the real layer this is 19% of students at a
  checkpoint (7.5% leave, 11.8% fail and stay).

---

## 5. Inputs (attributes)

Source: `results/feature_dictionary.csv`, `NOTES.md` T5, T6.

### 5.1 Checkpoint features: 60 in 10 families

| family | n | features | head part |
|---|---|---|---|
| checkpoint | 2 | semester, position (Seq1/Seq2/Exam) | time index of the intercept |
| static (entry profile) | 15 | course, application mode and order, previous qualification, mother's and father's qualification and occupation, displaced, scholarship holder, evening attendance, age at enrolment, unemployment rate, inflation rate, GDP | static |
| cumulative | 6 | CGPA, credits earned, progress ratio, outstanding failed units, resits attempted, units credited | history |
| pass-mark persistence | 4 | consecutive failed terms, failed terms in total, repeated fails of a unit, most fails of one unit | history |
| recovery history | 3 | past setbacks, share of setbacks recovered, share of Seq1 fails recovered | history |
| current term | 11 | units, retake units, Seq1 / Seq2 / Exam mean, average so far, absent at Seq1 / Seq2 / Exam, absent share, share of units not passing | recent |
| momentum | 4 | current minus CGPA, current minus previous term, previous-term change, Seq2 minus Seq1 | momentum |
| own-baseline deviation | 2 | z-score against the student's own past, change in absent share | momentum |
| non-academic | 11 | fee balance ratio, days overdue, semesters paid late, scholarship late (now, past), minor and major sanctions, sanctions this term, late registration (now, total), academic warnings | non-academic |
| real fee flags | 2 | debtor, tuition up to date (undated; switchable) | non-academic |

- Definitions: mark so far = weighted mean of assessments sat (0.15 / 0.15 / 0.70, renormalised);
  failed term = fewer than half of its units passed; setback = term mean 1.5 marks below the
  earlier mean; own standard deviation has a floor of 1.0.
- Available per layer: 46 features in the real layer (44 without the fee flags), 60 in the
  simulated layer. Non-academic features do not exist in semesters 1-2 (no dated events there);
  history features do not exist in semester 1.
- **Never inputs:** gender, nationality / international, special needs, marital status. They are
  joined only in the fairness audit.

### 5.2 Event tokens

- One token per dated event: (time, type, value, unit slot). 15 types: Seq1 / Seq2 / Exam mark,
  Seq1 / Seq2 / Exam absent, final mark, fee due, payment by self, payment by scholarship, minor
  sanction, major sanction, late registration, scholarship late, academic warning.
- Values: mark / 20; payment / fee due; 1 for flags. Time = day / 135.
- Up to 112 tokens per term, 6 terms. A checkpoint sees earlier terms in full and the current
  term up to its day.
- One cumulative-state vector per term (24 values: the cumulative and persistence features at the
  start of the term, units and retake units, each with a missing flag).
- The real layer has only mark, absence and final-mark tokens.

---

## 6. The model

Source: `src/stride/models/head.py`, `encoder.py`, `configs/stride.yaml`,
`results/thesis/model_details.csv`.

### 6.1 Equation as built

For cause *c* at time index *h* (semester x checkpoint position, 18 values):

```latex
\operatorname{logit}\lambda_{c,h}
 = \underbrace{\alpha_{c,h}}_{\text{intercept}}
 + \underbrace{\sum_j f_{c,j}(s_j)}_{\text{static}}
 + \underbrace{\sum_m q_{c,m}(c_m)}_{\text{history}}
 + \underbrace{\sum_{\tau \in \text{current term}} \omega_\tau\, g_c(x_\tau) + \sum_i u_{c,i}(a_i)}_{\text{recent}}
 + \underbrace{\sum_l r_{c,l}(\Delta_l)}_{\text{momentum}}
 + \underbrace{\sum_p n_{c,p}(z_p)}_{\text{non-academic}}
 + \underbrace{\delta_{c}}_{\text{residual}\,\approx\,0}
```

- *f, q, u, r, n*: one small one-input network per numeric feature, a lookup table per
  categorical feature, and a learned contribution for a missing value.
- *u* over the 11 current-term summary features is the addition to the planned head.
- ω: attention weights over the visible events of the current term (sum to 1); *g*: a network on
  the event embedding. An event's contribution is ω·g.
- δ: a network on the transformer's representation, penalised with 0.25 x mean(δ²). Its largest
  share of any prediction is 6%, mean 0.1%.
- Hazards: discrete-time competing risks with "no event" as reference (softmax over causes); with
  one cause it is a logistic model.
- The parts sum to the logit exactly (unit-tested with exact equality).
- No interactions between features (two-feature terms were tested and not adopted).

### 6.2 Encoder (present, not contributing)

Token embedding = type + value x type-specific vector + time + unit slot; attention pooling per
term; causal transformer over (state, events) tokens per term. It supplies the event embeddings
and ω used by the `recent` part. Its history representation reaches the output only through δ.

### 6.3 Settings

| setting | value | chosen by |
|---|---|---|
| width (d_model) | 32 | search |
| encoder layers / heads | 2 / 4 | search / fixed |
| shape-function width | 32 | search |
| learning rate | 0.00116 | search |
| weight decay | 1.4e-5 | search |
| dropout | 0 | search |
| epochs | 10 (real), 12 (simulated) | search |
| residual penalty | **0.25** (search chose 0.0025) | explanation-completeness experiment |
| current-term features in the head | **on** | head-extension experiment |
| batches | whole students, about 256 rows | fixed |
| optimiser, clipping | AdamW, 1.0 | fixed |
| seeds | 0-4, hazards averaged | hard rule 7 |

- Search: Optuna (TPE, seed 7, median pruning), 30 trials in total (20 real, 10 simulated),
  validation likelihood on fold 0.
- Loss: competing-risks negative log-likelihood over the risk set + 0.25 x mean(δ²).
- Size: 6,005 parameters in the additive head + 21,505 in the event encoder. About 32 s per fit
  on a 4-core laptop CPU.

### 6.4 The three settings that tell the story

| | AUPRC, sem. 1 exam | flagged predictions with incomplete explanation |
|---|---|---|
| 1. searched penalty (0.0025), no current-term features | 0.517 | 47% |
| 2. penalty 0.25, no current-term features | 0.464 | 0% |
| 3. **final**: penalty 0.25 + current-term features | 0.581 | 0% |

Freeing the encoder again in the final model (penalty back to 0.0025): +0.0005 AUROC
[-0.0000, +0.0009] and +0.009 AUPRC [+0.003, +0.015] at the headline checkpoint, nothing
elsewhere, no growth with the semester (`results/encoder_value.csv`). Results of setting 1 are
archived in `results/l2_tuned/`.

### 6.5 Comparison models

Logistic regression (171 coefficients), EBM (56 shape functions), CatBoost (500 trees), default
settings, same checkpoint features, same folds, pooled discrete-time hazard with semester and
position as features.

---

## 7. Evaluation protocol

- Out-of-fold predictions of the 3,539 development students; 95% percentile bootstrap over
  students (1,000 resamples for accuracy and group fairness, 500 elsewhere); the same resamples
  for every model, so differences between models have intervals.
- Metrics: AUROC, AUPRC, Brier, ECE (10 bins), recall with the top 10% and 20% of a checkpoint
  flagged, time-dependent C-index, integrated Brier score.
- Sensitivity runs: without fee flags, without `forced = 1`, without students lacking curricular
  data.
- Holdout: every model trained once on all development students, evaluated once on 885 students.
- Retraining check: the six main STRIDE runs retrained from scratch (150 fits). Real layer:
  bit-identical. Simulated layer: averaged predictions agree to 6 decimals.

---

## 8. Accuracy results

Source: `results/thesis/model_comparison_{real,semi}.csv`, `results/accuracy_holdout_*.csv`.

### 8.1 Real layer, this-semester dropout, with fee flags

| scope | model | AUROC | AUPRC | recall, top 10% | ECE |
|---|---|---|---|---|---|
| semester 1 exam (176 events in 3,539) | STRIDE | 0.963 [0.949, 0.974] | 0.581 [0.510, 0.655] | 0.869 | 0.006 |
| | logistic regression | 0.961 | 0.541 | 0.835 | 0.003 |
| | EBM | 0.957 | 0.556 | 0.841 | 0.010 |
| | CatBoost | 0.969 | 0.697 [0.631, 0.763] | 0.875 | 0.010 |
| all checkpoints (1,560 events in 20,706 rows) | STRIDE | 0.980 [0.976, 0.984] | 0.787 [0.751, 0.823] | 0.813 | 0.003 |
| | logistic regression | 0.978 | 0.794 | 0.795 | 0.009 |
| | EBM | 0.971 | 0.736 | 0.768 | 0.022 |
| | CatBoost | 0.982 | 0.837 | 0.824 | 0.004 |

- Without fee flags: STRIDE 0.962 / 0.569 at the headline checkpoint, 0.980 / 0.786 pooled. The
  flags make no difference to the main label.
- Two-semester label, all checkpoints (AUROC): STRIDE 0.907 [0.897, 0.917], logistic regression
  0.906, EBM 0.890, CatBoost 0.882. Without fee flags STRIDE 0.895.
- Sensitivity (pooled AUROC): 0.980 default, 0.978 without forced, 0.979 without
  curricular-missing.

### 8.2 Holdout (tested once; 885 students, 44 dropouts at the headline checkpoint)

| scope | measure | STRIDE holdout | STRIDE cross-validation |
|---|---|---|---|
| semester 1 exam | AUROC | 0.965 [0.950, 0.978] | 0.963 |
| | AUPRC | 0.566 [0.422, 0.721] | 0.581 |
| | recall, top 10% | 82% [69, 94] | 87% |
| all checkpoints | AUROC / AUPRC | 0.982 / 0.818 | 0.980 / 0.787 |
| two-semester label | AUROC | 0.900 [0.877, 0.923] | 0.907 |

- Headline checkpoint, all models on the holdout: AUROC STRIDE 0.965, CatBoost 0.965, logistic
  regression 0.964, EBM 0.961. AUPRC CatBoost 0.587, STRIDE 0.566, logistic regression 0.510, EBM
  0.466.
- CatBoost's cross-validated AUPRC lead (-0.116 [-0.182, -0.058]) is not confirmed on the holdout
  (-0.021 [-0.144, +0.108]); with 44 dropouts it cannot be ruled out either.
- The cross-validated value lies inside the holdout interval in 94% of 200 comparisons.

### 8.3 STRIDE against each model, real layer, 15 comparisons each

| | STRIDE better | no difference | STRIDE worse |
|---|---|---|---|
| cross-validation: logistic regression | 4 | 11 | 0 |
| cross-validation: EBM | 10 | 5 | 0 |
| cross-validation: CatBoost | 5 | 7 | 3 |
| holdout: logistic regression | 0 | 15 | 0 |
| holdout: EBM | 6 | 9 | 0 |
| holdout: CatBoost | 2 | 13 | 0 |

**Supported claim:** STRIDE is as accurate as logistic regression and CatBoost and more accurate
than EBM, and it is the only one of the four that gives an exact, complete breakdown, non-linear
effects and a separate risk per exit cause.

### 8.4 Simulated layer (method demonstration)

All checkpoints: STRIDE AUROC 0.993 [0.991, 0.994], AUPRC 0.907; CatBoost 0.993 / 0.908; logistic
regression 0.989 / 0.878; EBM 0.986 / 0.872. Two-semester label: STRIDE 0.957. Holdout: 0.992 /
0.926. Fee-related dropout is near-perfectly predictable by construction (unpaid balance).

### 8.5 Ablations (change in AUROC when removed)

| removed | real pooled | simulated pooled |
|---|---|---|
| momentum features | -0.0007 [-0.0011, -0.0002] | 0.0000 |
| pass-mark persistence | -0.0001 | +0.0001 |
| non-academic features | n/a | -0.0176 [-0.0235, -0.0124] |
| real fee flags | 0.0000 | -0.0003 |
| residual | 0.0000 | 0.0000 |
| cumulative-state token | 0.0000 | 0.0000 |

### 8.6 Progression: what the earlier semesters add

One model per semester, with and without the earlier semesters' academic record
(`results/progression_value.csv`).

- Real semester 2, after Seq1: without the record AUROC -0.004 [-0.006, -0.003], AUPRC -0.023
  [-0.043, -0.008] (0.861 -> 0.838). After the exam: no difference.
- Two-semester label, real semester 2 after Seq1: AUPRC -0.017 [-0.024, -0.009].
- Simulated: up to -0.052 AUPRC [-0.082, -0.022] in semester 5; clear in semesters 3 and 5, not
  in 4 and 6.

**Supported claim:** the earlier record matters early in a semester and for the longer horizon;
the size is modest; time context is carried by the hand-built progression features, not by a
sequence model.

### 8.7 A result without any timing rule: the real final outcome

Source: `results/final_outcome_*.csv`, `stride.models.final_outcome`. Label: final status dropout
against graduate; the 794 students still enrolled at the end are left out. Same STRIDE settings,
features, folds and seeds; same comparison models. Cross-validated only (the holdout was already
used). 2,904 development students, 1,137 dropouts (39%).

| semester 1, after the exam | AUROC with fee flags | AUROC without fee flags | AUPRC with / without |
|---|---|---|---|
| STRIDE | 0.930 [0.919, 0.940] | 0.917 [0.906, 0.927] | 0.927 / 0.909 |
| logistic regression | 0.932 [0.922, 0.942] | 0.915 [0.904, 0.927] | 0.927 / 0.903 |
| EBM | 0.920 [0.909, 0.931] | 0.902 [0.890, 0.914] | 0.915 / 0.892 |
| CatBoost | 0.917 [0.906, 0.928] | 0.894 [0.883, 0.907] | 0.909 / 0.878 |

- STRIDE against the others (with fee flags, AUROC): logistic regression -0.002 [-0.007, +0.003];
  EBM +0.010 [+0.003, +0.016]; CatBoost +0.013 [+0.006, +0.019]. Same order as on the timing
  label's two-semester results: level with logistic regression, ahead of the two boosted models.
- By checkpoint in semester 1 (STRIDE, with flags): 0.923 after Seq1, 0.926 after Seq2, 0.930
  after the exam. All checkpoints of semesters 1-2: 0.933 [0.924, 0.943].
- Calibration error at the semester-1 exam: 0.013 (STRIDE), 0.020 (logistic regression), 0.053
  (EBM), 0.039 (CatBoost).
- **The undated fee flags matter here** (+0.013 AUROC for STRIDE), unlike on the this-semester
  label. They may have been recorded after the student left, so the figure without them (0.917)
  is the conservative one.

**How much one visible feature explains (semester-1 exam, AUROC)**

| ranked by | leaves after semester 1 (timing label) | final outcome |
|---|---|---|
| share of units not passing, alone | 0.942 [0.928, 0.954] | 0.899 [0.885, 0.910] |
| mean mark so far, alone | 0.943 [0.929, 0.955] | 0.894 [0.880, 0.907] |
| STRIDE trained on that label | 0.963 [0.948, 0.974] | 0.930 [0.919, 0.939] |
| STRIDE trained on leaving this semester | (same) | 0.872 [0.857, 0.888] |
| STRIDE trained on leaving within two semesters | 0.929 | 0.928 [0.917, 0.938] |

One mark-based feature carries most of the ranking on either label; the full model adds about
0.02 to 0.03 AUROC. The score for leaving this semester is a poor ranker of the final outcome
(0.872, below a single feature): it is a short-horizon score, as intended.

**Gender on the final outcome (STRIDE, semester-1 exam, with fee flags; 1,922 women, 982 men)**

| measure | women | men | men minus women |
|---|---|---|---|
| dropout rate | 30.4% | 56.2% | +25.8 points |
| AUROC | 0.917 | 0.940 | +0.023 [+0.003, +0.044] |
| AUROC with women's mix of marks | 0.917 | 0.917 | 0.000 [-0.019, +0.017] |
| dropouts missed at a predicted risk of 0.5 | 25.6% | 17.8% | -7.9 points [-12.4, -3.1] |
| graduates flagged at 0.5 | 4.3% | 5.8% | +1.6 [-0.7, +3.9] |

- On this label the ranking gap points the other way (men slightly better ranked) and again
  disappears once the mix of marks is equalised.
- **Women who drop out are missed more often** (by 8 points; 11 points without fee flags). The
  same direction was already present on the two-semester label (FNR gap -0.111 at top 10%). It
  holds for all four models. More female dropouts have passing marks at the semester-1 exam (39% against
  29% of male dropouts); it is a finding to report, not only the semester-1 ranking gap for men.

---

## 9. Fairness audit

Source: `results/fairness_*.csv`, `detection_delay_*.csv`, `gender_gap_semester1.csv`; `NOTES.md`
T13-T17, "Final STRIDE setting", "why the models rank men less well". Groups: gender; marital
status (single / other). International (94 students) and special needs (42) are too few to audit.
Intersections only where cells have at least 30 events.

| question | result (STRIDE, real layer, with fee flags) |
|---|---|
| Ranking by gender, semester 1 exam | AUROC 0.935 men vs 0.977 women: -0.042 [-0.076, -0.012] |
| Same, semester 2 exam | -0.010 [-0.017, -0.003] |
| Cause of the semester-1 gap | Failing men stay far more often: of students below 8/20, 42.7% of women leave and 23.7% of men. Adjusted for the mix of marks the gap is -0.005 [-0.011, +0.011]; same for all four models. At equal marks both get the same risk (0.33 vs 0.31) |
| Missed dropouts by gender, top 10% | FNR gap +0.015 [-0.041, +0.076]: none on the this-semester label. On the longer horizons women who drop out are missed more often: -0.111 [-0.164, -0.057] on the two-semester label, -0.079 [-0.124, -0.031] on the final outcome (section 8.7) |
| Flag rate by gender, top 10% | men +0.086 [+0.068, +0.105] |
| Detection delay (T14) | 10% of dropouts never flagged at 10% capacity; mean warning 3.59 checkpoints; gender gap standardised by exit semester +0.00 [-0.30, +0.34] |
| Cumulative disadvantage (T15) | risk gap at equal current marks -0.005 (semester 1), +0.008 (semester 2): no widening made by the model |
| Proxy probe (T16) | gender recoverable from the features at AUROC 0.770, marital status at 0.936 (through the entry profile); from the risk score, gender 0.594 |
| Explanation disparity (T20) | on the this-semester label men's higher risk comes from grades (+1.50 logit), not the entry profile (-0.04). On the two-semester label the entry profile raises risk for men (+0.23) and non-single students (+0.56) |
| Discipline bias test (T17, simulated) | with sanctions recorded 1.5 times as often for men at equal conduct, the data audit shows it (ratio 1.55); risk of the 78 affected students rises by +0.0116, flag-rate gap by +0.0018 |

---

## 10. Explanations

Source: `results/explanation_*.csv`; `NOTES.md` T18-T20.

**Share of each part in the prediction (this-semester label, with fee flags)**

| semester | static | history | recent | momentum | non-academic | residual |
|---|---|---|---|---|---|---|
| 1 (real) | 22% | 12% | 59% | 3% | 5% | 0.1% |
| 2 (real) | 15% | 30% | 40% | 12% | 4% | 0.1% |
| 3 (simulated, academic cause) | 12% | 13% | 39% | 18% | 17% | 0.1% |
| 6 (simulated, academic cause) | 11% | 24% | 36% | 16% | 13% | 0.1% |
| 3 (simulated, fee cause) | 16% | 19% | 15% | 10% | 40% | 0.1% |

- **Complete:** no prediction in any of the six runs is marked "explanation incomplete"
  (threshold: residual share 0.25; largest observed 0.06).
- **Progression is visible in the explanation:** from semester 1 to 2 history rises from 12% to
  30% and momentum from 3% to 12%.
- **Faithful:** hiding the event with the largest stated contribution moves the logit 3.6 times
  more than hiding a random event (0.274 vs 0.075; difference +0.198 [+0.195, +0.201]); stated
  and actual change correlate at 0.96; same direction in 99% of cases.
- **Stable within a semester, rebuilt at a new one:** top-5 reasons overlap 0.80 between
  consecutive checkpoints of a semester, 0.40 into the next semester (another student: 0.28).
- **Seeds:** two seeds share 0.55 of the top five reasons (0.75 for flagged students, where the
  first reason agrees 93% of the time). The prototype therefore shows the 5-seed average.
- Students who leave for a fee-related reason: the non-academic part is 68% of the contribution.

---

## 11. Flags, watch list and routing (the decision-support flow)

Source: `configs/app.yaml`, `configs/explain.yaml`, `results/flags_*.csv`,
`results/need_score_*.csv`, `results/thesis/flags_against_need_*.csv`.

```
at each checkpoint, for each enrolled student
  score 1: risk of leaving this semester (STRIDE, main label)
  score 2: probability of failing the semester or leaving (same STRIDE, label y_need)

  risk flag     = top 10% by score 1 at the checkpoint
  watch list    = no risk flag AND score 2 >= 0.5
  anomaly flag  = no risk flag AND (own-baseline z <= -1.5 OR absent share up by >= 0.40);
                  stays on until z >= -0.5 and absent change < 0.20

  routing (flagged and watch-list students), by the fee-related share of the leaving risk:
    >= 0.60 -> financial aid     <= 0.40 -> academic adviser     between -> both
  disciplinary data is never used to deny support
```

### 11.1 Why a second tier (flags judged against need)

Real layer, 6,902 student-semesters: 520 leave, 816 fail and stay, 5,566 pass.

| | top 10% flag |
|---|---|
| flagged students who leave | 61% |
| flagged students who fail and stay | 38% |
| flagged students who were fine | 0.7% |
| leavers flagged in the semester | 89% |
| failing stayers flagged in the semester | 41% |

99% of flags are on students in need, but a tenth of the cohort cannot hold the fifth that is in
need.

### 11.2 The second score

Same model, features, folds, seeds and settings; only the label differs. Cross-validated only (the
holdout was already used).

| | real layer | simulated layer |
|---|---|---|
| AUROC for "in need": second score / leaving risk | 0.992 / 0.974 | 0.987 / 0.941 |
| AUPRC for "in need" | 0.972 / 0.937 | 0.941 / 0.791 |
| failing vs passing among stayers (AUROC) | 0.988 / 0.959 | 0.983 / 0.903 |
| calibration error | 0.004 | 0.004 |

### 11.3 Risk flag + watch list

| | listed | failing stayers reached | leavers reached | listed who were fine |
|---|---|---|---|---|
| real, risk flag only | 10.0% | 41% | 89% | 0.7% |
| real, with watch list | 19.0% | 91% | 99% | 8% |
| simulated, risk flag only | 10.0% | 38% | 92% | 23% |
| simulated, with watch list | 15.7% | 90% | 98% | 21% |

**Read by checkpoint (second review).** At the exam checkpoint the need label is computable from
visible marks: the single feature "share of units not passing" ranks failing against passing
stayers at AUROC 0.995 (real) and 1.000 (simulated), the same as the need score (0.995). The
score's value is before the exam:

| failing against passing stayers (AUROC) | need score | leaving risk | one feature |
|---|---|---|---|
| real, after Seq1 | 0.982 | 0.948 | 0.967 |
| real, after Seq2 | 0.987 | 0.958 | 0.977 |
| real, after the exam | 0.995 | 0.975 | 0.995 |
| simulated, after Seq1 | 0.973 | 0.879 | 0.959 |
| simulated, after the exam | 0.995 | 0.930 | 1.000 |

| risk flag + watch list | listed | failing stayers reached | leavers reached | listed who pass |
|---|---|---|---|---|
| real, at Seq1 | 18.9% | 81% | 98% | 10.7% |
| real, by Seq2 | | 86% | 99% | 9.7% |
| real, in the semester | 19.0% | 91% | 99% | 8.2% |
| real, risk flag only at Seq1 | 10.0% | 33% | 79% | 1.6% |
| simulated, at Seq1 | 15.5% | 74% | 95% | 24% |

**Quote the Seq1 figures (33% -> 81%) as the early-warning result.** The 91% includes the exam
checkpoint, where the result is in effect known.

- Fairness of the list: failing stayers are reached about equally (gender +2.9 points
  [-1.1, +7.4]). Men who pass are listed more often than women who pass: 5.6% vs 2.6% (real),
  8.4% vs 5.3% (simulated).
- Two earlier watch-list rules were tried and replaced: the next 10% by leaving risk, then a
  leaving risk of at least 2%.

### 11.4 Anomaly flag

- Real layer (semester 2 only; needs one completed semester): on 5.9% of rows; dropout rate 4.8%
  against 1.9% without any flag and 82.8% with the risk flag. 88.5% of episodes are still open
  when the data end.
- Simulated layer: 115 episodes; 76.5% recover, 13.0% become a risk flag, 8.7% leave without one.
- Holds across thresholds (-1.0 / -1.5 / -2.0): the anomaly group leaves 2.1 to 2.7 times as
  often as unflagged students in the real layer.
- It finds change against the own record, not failing students: 69% of its flags are on students
  who pass.

### 11.5 Routing

Checked against the simulated exit reason: 98.8% of flagged rows of students who left for unpaid
fees were routed to financial aid, 99.4% of those who left for academic reasons to the adviser.
Not checkable in the real layer (no dated fees, no exit reason).

---

## 12. Recourse

Source: `results/recourse_*.csv`; `NOTES.md` "T22 redone on STRIDE", "recourse over the rest of
the semester".

- Method: the change is written into a copy of the student's records, STRIDE's inputs are rebuilt
  with the project's own builders, and the copy is scored by the five STRIDE models that did not
  train on the student. DiCE (random sampling) searches a grid: mean mark 0-20 in steps of 1,
  attend missed units yes/no, pay outstanding fees yes/no. Past marks, the entry profile and
  sanctions are frozen. DiCE and the full grid agree on every case.
- Two horizons: the next assessment; the rest of the semester.

| of students still flagged | real, next assessment | real, rest of semester | simulated, next | simulated, rest |
|---|---|---|---|---|
| a counterfactual exists | 98.4% | 99.7% | 81.6% | 86.8% |
| needs at most +4 marks | 43.3% | 59.8% | 47.6% | 55.4% |
| mark needed / gain | 11.3 / +4.7 | 10.5 / +4.0 | 12.7 / +3.8 | 12.1 / +3.3 |
| within the gains seen in the data (generator-dependent, see below) | 12.3% | 15.4% | 21.8% [19.6, 24.1] | 25.6% [22.8, 28.2] |

- What is a property of the model: the mark that clears the flag (a mean of about 10 to 11 in the
  real layer), that a counterfactual exists for almost every flagged student, and the curve of
  the needed gain: +2 / +3 / +4 / +5 / +6 marks covers 13% / 26% / 43% / 59% / 71% of flagged
  students in the real layer.
- What is **not** real-data evidence: how often students make such gains. In the real layer the
  Seq1, Seq2 and Exam marks are generated around each unit's final mark (`expand_real.py`:
  Seq = final mark + normal noise with sd 1.8), so the Seq1-to-Seq2 gains of flagged students
  come from that noise, not from students. The 12.3% and 15.4% must not be quoted as an observed
  feasibility rate. The simulated-layer rates (21.8%, 25.6%) are a method demonstration, as
  everything there.
- By gender, rest of semester: no difference in the needed mark or in whether a counterfactual
  exists.

**Supported claim:** according to the model only a pass-level performance (a mean of about 10 to
11 out of 20) clears a flag, which for the average flagged student means a gain of 4 to 5 marks.
How often real students achieve that within a semester cannot be read from this data.

---

## 13. Prototype

Streamlit, five pages: cohort (ranked list, risk flag, watch list, anomaly flag, need score),
student (risk over checkpoints, breakdown, top five reasons, recent events, route), fairness
audit, model comparison, score uploaded students (CSV upload, scored without retraining). The
cohort and student pages show simulated semesters only, under a banner.

Upload test with unseen students (the holdout students, anonymised, cut at a checkpoint, no
outcomes): set A, real semester 2 after Seq1, 802 students scored, AUROC 0.985, AUPRC 0.878,
predicted risk 10.9% against 10.7% observed.

---

## 14. Limitations to state

1. Real-layer Seq1 and Seq2 marks are generated from the semester's final results, so a day-45
   mark already carries the end-of-semester result. Early-checkpoint accuracy in semesters 1-2 is
   overstated.
2. Real-layer exit timing is inferred (left after semester 2 = assessed but passed nothing), so
   the semester-2 label is partly a function of semester-2 marks. This is why the headline is the
   semester-1 exam.
3. Semesters 3-6 are simulated from the real outcome. Everything that needs dated fees, sanctions,
   exit reasons or more than one earlier semester (routing, anomaly life cycle, discipline bias,
   most of progression) is a method demonstration.
4. The two real fee flags are undated; all real results are given with and without them.
5. The two-semester label in semesters 1-2 reaches into simulated semesters.
6. One institution, one cohort, no intake year. The holdout and the upload test are unseen
   students, not a new institution or intake.
7. Small groups: 44 dropouts at the headline checkpoint on the holdout; international and
   special-needs students cannot be audited.
8. The transformer did not earn its place; one architecture and one 30-trial search, so no claim
   about sequence models in general.
9. The second score has no holdout test and no explanation breakdown yet; watch-list routing uses
   the leaving risk's fee share.
10. Within-semester mark trajectories in semesters 1-2 are generated, so recourse feasibility
    there (how often students make the needed gain) is not evidence; only the needed mark is a
    result. Recourse also assumes an even shift across units.
11. Comparison models use default settings (no tuning).
12. Retraining was verified on the same machine for the six main runs only.
13. Exit timing in semesters 1-2 is inferred from semester-2 activity (section 2), not observed.
    The final-outcome result (8.7) needs no such rule but has no holdout test, and it leaves out
    students still enrolled at the end of the data.

---

## 15. What to change in the abstract and the methodology

**Abstract** (rewritten in `ABSTRACT.md`)
- Describe the model as in section 1 (additive hazard model with complete explanations), not as a
  transformer.
- Accuracy: semester-1 exam AUROC 0.963 [0.949, 0.974] cross-validated, 0.965 [0.950, 0.978] on
  held-out students; level with logistic regression and CatBoost, ahead of EBM.
- Add the rule-free figure: predicting the real final outcome (dropout against graduate) after
  the semester-1 exam, AUROC 0.930 cross-validated (0.917 without the undated fee flags), level
  with logistic regression and ahead of EBM and CatBoost.
- Fairness wording: "missed dropouts did not differ by gender" is true for the this-semester
  flag only. On the final outcome, women who drop out are missed more often (26% against 18%).
- Explanations: complete for every prediction; named events move the prediction 3.6 times more
  than random ones.
- Fairness: one ranking gap for men in semester 1 (-0.042), traced to failing men staying on, not
  to the model; no gap in missed dropouts or detection delay.
- Decision support: the 10% risk flag is 99% on students in need but at the first assessment
  reaches 33% of failing students who stay; a second score and watch list raise this to 81% (91%
  over the semester, the last part at the exam checkpoint).
- Recourse: only a pass-level performance clears a flag (a gain of 4 to 5 marks on average). Do
  not give a feasibility rate for real students.
- Say that semesters 3-6 are simulated and serve as a method demonstration.

**Methodology: sections to add or rewrite**
1. Model: equation of 6.1; the three settings of 6.4 and the encoder test as the justification
   for the final form.
2. Head inputs: current-term summary features in the `recent` part.
3. Second label and second score (`y_need`), and the definition of need.
4. The three signals and the routing rule (section 11), with the watch-list level 0.5.
5. Recourse on the model itself with two horizons; the "within observed gains" criterion only
   for the simulated layer.
6. Evaluation: paired cluster bootstrap over students, holdout once, retraining check.
7. Added analyses: flags against need, gender-gap decomposition by mark band, progression value
   with per-semester models, threshold sensitivity.
8. The exit-timing rule of semesters 1-2 (section 2) and the final-outcome label as the
   rule-free check (8.7).

**Tables and figures ready to cite:** `results/thesis/` (model comparison, model details, model
differences, scoreboard, ablation, fairness, flags against need, final outcome, three worked cases),
`results/figures/`, `results/screenshots/`.
