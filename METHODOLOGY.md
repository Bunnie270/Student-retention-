# Chapter 3. Methodology

This chapter describes how the STRIDE decision-support system was built and evaluated. Section 3.1 states the prediction task. Sections 3.2 to 3.4 describe the data, the prediction points and the rules that keep future information out of the inputs. Sections 3.5 to 3.7 describe the inputs, the model and its training. Sections 3.8 to 3.12 describe how accuracy, fairness, explanations, the decision rules and recourse were evaluated. Section 3.13 covers the prototype and reproducibility, and Section 3.14 states the limitations of the method.

## 3.1 Task and design principles

The task is to estimate, after each assessment of each semester, the risk that an enrolled student leaves the programme, and to present that estimate in a form an adviser can act on. Three requirements follow from this.

1. **Timeliness.** A prediction made on a given day may use only what the institution knows on that day.
2. **Explainability.** An adviser must be able to see what a risk estimate is made of. The model is therefore additive: its output is the sum of named contributions, and that sum is exact.
3. **Auditability.** Protected attributes are never model inputs. They are held aside and used only to compare the model's behaviour across groups.

The work follows a fixed set of rules, stated here once and applied throughout.

- No input may use information dated after the prediction day (Section 3.4).
- Gender, nationality, special educational needs and marital status are used only in the fairness audit.
- Results on real and on simulated semesters are trained, evaluated and reported separately. Headline results come from real semesters only.
- Two fee indicators in the real data carry no date. Every real-data result is produced with and without them.
- Students are split at the level of the student. Twenty per cent of students were set aside as a final test set and used once.
- All random seeds are fixed. Neural models are trained with five seeds and their predictions averaged.

## 3.2 Data

### 3.2.1 Source

The data are the public dataset of Realinho et al. (2022), which describes 4,424 undergraduate students of a Portuguese polytechnic. For each student it gives entry attributes, macro-economic indicators at enrolment, aggregate curricular results for the first and second semester, two fee indicators, and a final status: dropout (1,421 students), graduate (2,209) or still enrolled at the normal end of the course (794).

The dataset has two properties that shape the method. It records results per semester only as aggregates (units enrolled, units passed, units without evaluation, number of evaluations, mean grade of passed units). And it records the final status but not the semester in which a student left.

### 3.2.2 Real layer: semesters 1 and 2

To obtain inputs at the level of the course unit and the assessment, the semester aggregates were expanded into one row per unit. The expansion reproduces every real count and average: the number of passed units equals the recorded number, passed units average exactly to the recorded grade, and units without evaluation are marked absent. Each unit's final mark was then split into two continuous assessments (Seq1, Seq2) and an examination, with final mark = 0.15 Seq1 + 0.15 Seq2 + 0.70 Exam. The split draws each continuous assessment as the final mark plus normal noise. The final status is not used at any point of the expansion.

This layer is called the real layer. Its semester totals are real; its within-semester marks are generated. The consequences are stated in Section 3.14.

### 3.2.3 Simulated layer: semesters 3 to 6

The source contains no data beyond the second semester. To demonstrate the method over a full programme, semesters 3 to 6 were simulated for every student still enrolled, such that each trajectory ends in the student's real final status. The simulation adds what the real layer lacks: dated tuition fees and payments, disciplinary sanctions, administrative events (late registration, academic warnings), and a reason for leaving (academic, or unpaid fees). A fixed seed makes the layer reproducible byte for byte.

Because the simulated trajectories are built from the outcome, results on this layer cannot be read as performance. They are reported as a method demonstration and are never pooled with real-layer results.

For 350 students the real final status contradicts the record of the first two semesters (for example, a graduate who passed fewer than half of the units), or no curricular data exist. Their trajectories had to be imposed. They are flagged, included by default and excluded in a sensitivity analysis.

### 3.2.4 Time of leaving

Because the source gives no time of leaving, it was inferred for students whose final status is dropout:

- a student left after semester 1 if semester 2 shows no evaluations and no passed units (220 students);
- a student left after semester 2 if they were assessed in semester 2 but passed nothing (430 students);
- otherwise the student left in semesters 3 to 6, at a semester drawn by the simulator (771 students).

The first rule uses semester-2 data only. A prediction made in semester 1 cannot see those data, so the semester-1 label is not a function of its own inputs. The second rule uses semester-2 results, which are visible after the semester-2 examination. For this reason the main test point is the end of semester 1, and a second analysis uses a label that needs no timing rule at all (Section 3.3.2).

### 3.2.5 Semester calendar

Each semester runs from day 0 to day 135: fees are due on day 30, Seq1 falls on day 45, Seq2 on day 90, the examination on day 120 and results are published on day 135. The pass mark is 10 out of 20.

### 3.2.6 Data protection and ethics

The dataset is public and is distributed by the UCI Machine Learning Repository under a Creative Commons Attribution 4.0 International licence (Realinho et al., 2021; DOI 10.24432/C5MC89). No new data were collected for this thesis. The records contain no names or identifiers, and no attempt was made to link them to other sources. The simulated semesters describe no real events.

Gender is recorded in the source as a binary attribute, so the audit cannot speak to other gender identities. The protected attributes are used for auditing only (Section 3.1). The prototype shows simulated data only, and its routing rule is designed so that disciplinary information can never be a reason to withhold support.

## 3.3 Prediction points and labels

### 3.3.1 Checkpoints and risk sets

A prediction is made at three checkpoints in each semester: after Seq1, after Seq2 and after the examination. With six semesters this gives 18 checkpoints. At each checkpoint the risk set consists of the students still enrolled in that semester. The resulting table has one row per student, semester and checkpoint, 65,916 rows in total. Table 3.1 gives the risk sets.

**Table 3.1. Risk set and dropouts per semester.**

| Layer | Semester | At risk | Dropouts | Rate |
|---|---|---|---|---|
| Real | 1 | 4,424 | 220 | 5.0% |
| Real | 2 | 4,204 | 430 | 10.2% |
| Simulated | 3 | 3,774 | 429 | 11.4% |
| Simulated | 4 | 3,345 | 176 | 5.3% |
| Simulated | 5 | 3,169 | 113 | 3.6% |
| Simulated | 6 | 3,056 | 53 | 1.7% |

The headline checkpoint is semester 1 after the examination.

### 3.3.2 Labels

Four labels are used (Table 3.2). The first is the main label and defines the risk flag.

**Table 3.2. Labels.**

| Label | Definition | Purpose |
|---|---|---|
| Leaves this semester | The student leaves by the end of the current semester | Main label; risk flag; headline results |
| Leaves within two semesters | The student leaves by the end of semester *k* + 2 | Longer horizon |
| In need | The student leaves at the end of the semester, or stays and passes fewer than half of the enrolled units | Second score; watch list (Section 3.11) |
| Final outcome | Final status dropout against graduate; students still enrolled are excluded | Check that needs no timing rule |

In the real layer leaving has a single cause. In the simulated layer three competing events are distinguished: dropout for academic reasons, dropout for unpaid fees, and graduation. Students still enrolled at the end of semester 6 are censored. For the two-semester label, rows whose window extends beyond the data are excluded.

## 3.4 Preventing information leakage

All inputs are computed through a single visibility function. For day *d* of semester *k* it exposes: every earlier semester in full; current-semester assessment marks whose assessment day is at most *d*; payments, sanctions and administrative events dated at most *d*; and the fee schedule up to semester *k*. It never exposes the current semester's final marks, pass results or term aggregates, which become known on day 135, nor any outcome or audit attribute.

Compliance is tested rather than assumed. For each of the 18 checkpoints, a test replaces all information that should be invisible with arbitrary values, recomputes the inputs and fails if any input changes. Eleven deliberately leaking features were written to verify the test, and each is detected. A second test rejects any input whose name matches an audit attribute, outcome or label.

This procedure proves that inputs do not change when hidden data change. It cannot detect information about the outcome that is already present in visible data; those cases are discussed in Section 3.14.

## 3.5 Inputs

### 3.5.1 Checkpoint features

Sixty features are computed per checkpoint row, in ten families (Table 3.3). Forty-six are available in the real layer; the non-academic family requires dated events and exists only in the simulated layer.

**Table 3.3. Feature families.**

| Family | Number | Content | Part of the model |
|---|---|---|---|
| Checkpoint | 2 | Semester and position in the semester | Time index |
| Static | 15 | Programme, application mode and order, previous qualification, parents' qualification and occupation, displaced, scholarship holder, evening attendance, age at enrolment, unemployment rate, inflation rate, GDP | Static |
| Cumulative | 6 | Cumulative average, credits earned, progress ratio, outstanding failed units, resits attempted, units credited | History |
| Pass-mark persistence | 4 | Consecutive failed semesters, failed semesters in total, repeated fails of a unit, most fails of one unit | History |
| Recovery history | 3 | Past setbacks, share of setbacks followed by recovery, share of failed first assessments recovered | History |
| Current term | 11 | Units and retaken units enrolled; mean mark at Seq1, Seq2 and the examination; average so far; absences per assessment; absent share; share of units not passing | Recent |
| Momentum | 4 | Current average minus cumulative average; current minus previous semester; change in the previous semester; Seq2 minus Seq1 | Momentum |
| Own-baseline deviation | 2 | Standardised deviation of the current average from the student's own past; change in absent share | Momentum |
| Non-academic | 11 | Fee balance ratio, days overdue, semesters paid late, late scholarship payment, minor and major sanctions, late registration, academic warnings | Non-academic |
| Undated fee indicators | 2 | Debtor; tuition fees up to date | Non-academic (switchable) |

Definitions are fixed in a configuration file. The average so far is the weighted mean of the assessments already taken, with the weights 0.15, 0.15 and 0.70 renormalised. A semester is failed when fewer than half of its units were passed; this uses the absolute pass mark, not a comparison with other students. A setback is a semester whose mean lies at least 1.5 marks below the student's earlier mean. The own-baseline deviation divides by the student's own standard deviation, with a floor of 1.0.

The persistence, recovery, momentum and deviation families are the hand-built progression features: they describe how a record develops over semesters, not only its current level.

### 3.5.2 Event tokens

In addition to the features, each dated event of a semester is represented as a token (time, type, value, unit). There are fifteen types: a mark or an absence at each of the three assessments, a final mark, a fee falling due, a payment by the student or by a scholarship, a minor or major sanction, a late registration, a late scholarship payment and an academic warning. Marks are scaled by 20, payments by the fee due, and time by the length of the semester. A checkpoint sees the tokens of all earlier semesters and those of the current semester dated up to the checkpoint day. One further token per semester summarises the cumulative record at the start of that semester.

## 3.6 The STRIDE model

### 3.6.1 Hazard formulation

STRIDE is a discrete-time competing-risks hazard model (Singer and Willett, 1993; Tutz and Schmid, 2016). For a checkpoint row ℓ with time index *h* (one of the 18 combinations of semester and position) and exit cause *c*, the model computes a score

```latex
\eta_{c}(\ell) = \alpha_{c,h}
 + \sum_j f_{c,j}(s_j)
 + \sum_m q_{c,m}(c_m)
 + \Big[\sum_{\tau \in \mathrm{term}(\ell)} \omega_\tau\, g_c(x_\tau) + \sum_i u_{c,i}(a_i)\Big]
 + \sum_l r_{c,l}(\Delta_l)
 + \sum_p n_{c,p}(z_p)
 + \delta_c(\ell)
```

and the hazards follow from a softmax over the causes with "no event" as the reference:

```latex
\lambda_{c}(\ell) = \frac{\exp \eta_c(\ell)}{1 + \sum_{c'} \exp \eta_{c'}(\ell)} .
```

With a single cause this reduces to a logistic model. The terms of the score are called the parts of a prediction:

- **Intercept** α: one value per cause and time index.
- **Static** *f*: the entry attributes.
- **History** *q*: the cumulative, persistence and recovery features.
- **Recent**: the events of the current semester, each contributing its attention weight ω times a function *g* of its embedding, and the current-term summary features through *u*.
- **Momentum** *r*: the momentum and own-baseline features.
- **Non-academic** *n*: the fee, sanction and administrative features and the two undated fee indicators.
- **Residual** δ: a small network on a learned representation of the student's sequence of semesters.

Each of *f*, *q*, *u*, *r* and *n* is a shape function of a single input: a small network with one input for a numeric feature, a table of values for a categorical feature, and a separately learned value when the input is missing. The model therefore captures non-linear effects of each input but, by design, no interactions between inputs. The score is defined in the software as the sum of the parts, and a unit test checks this with exact equality.

### 3.6.2 Event encoder

The tokens are embedded as the sum of a type embedding, a type-specific vector scaled by the value, a linear function of time and a unit embedding. The tokens of a semester are pooled with learned attention weights that sum to one; these are the weights ω of the recent part. A transformer with a causal mask (Vaswani et al., 2017) then runs over the sequence of semesters, so that the representation of a semester depends only on that semester and earlier ones. This representation is the input of the residual δ.

### 3.6.3 Residual penalty and the final form of the model

The residual is the only part of the model that is not attributed to a named input. It is penalised in the training loss by a weight times the mean of δ². Three settings of the model were trained and compared before its form was fixed.

1. The setting chosen by the hyperparameter search on likelihood alone, with a weak penalty (0.0025). Here the residual carried a visible share of many predictions: 47% of flagged predictions in the real layer had more than a quarter of their total contribution in the residual.
2. A strong penalty (0.25). The residual became negligible, at a cost in precision.
3. The strong penalty with the current-term summary features added to the recent part. Precision more than recovered.

Setting 3 is the final model and the only one evaluated in Chapter 4; the comparison of the three is reported there. A consequence of the final setting is that the causal transformer no longer influences the prediction: its only path to the output is the residual. A further experiment retrained the final model with the weak penalty to test whether the transformer would contribute if allowed to. STRIDE as evaluated is therefore an additive hazard model over features and attention-weighted events, not a sequence model, and time context enters through the progression features of Section 3.5.1.

A prediction is marked "explanation incomplete" when the absolute residual exceeds 25% of the summed absolute contributions of the non-intercept parts. The threshold was fixed before the distribution of the residual was examined.

### 3.6.4 Comparison models

Three models serve as references: logistic regression, an explainable boosting machine (Nori et al., 2019) and CatBoost (Prokhorenkova et al., 2018). They are trained on the same checkpoint features, the same rows and the same folds, as pooled discrete-time hazard models with semester and position as features. Logistic regression uses median imputation with missing indicators, standardised numeric inputs and one-hot categories; the other two handle missing values and categories natively. All three use default settings and were not tuned.

## 3.7 Training and model selection

### 3.7.1 Splits

Students, not rows, are split. Twenty per cent of students (885) form the final test set, stratified by final status and time of leaving. The remaining 3,539 development students are divided into five folds with the same stratification. All rows of a student fall in the same part.

### 3.7.2 Training

One model is trained per layer and label. The loss is the negative log-likelihood of the competing-risks model over the risk set, plus the residual penalty. Optimisation uses AdamW (Loshchilov and Hutter, 2019) with gradient clipping at 1.0 and batches built from whole students (about 256 rows). Intercepts are initialised at the training base rates. The number of epochs is fixed in advance; no early stopping uses the evaluation fold. Standardisation and category vocabularies are fitted on training rows only.

Each model is trained with five seeds on each of the five folds, and the five predicted hazards are averaged. All reported cross-validated predictions are out-of-fold.

### 3.7.3 Hyperparameters

A light search with Optuna (Akiba et al., 2019) was run on one validation fold: 30 trials in total, using the tree-structured Parzen estimator with median pruning and the validation likelihood as the objective. Table 3.4 gives the resulting settings.

**Table 3.4. Settings of the final model.**

| Setting | Value | Chosen by |
|---|---|---|
| Embedding width | 32 | Search |
| Encoder layers / attention heads | 2 / 4 | Search / fixed |
| Width of the shape functions | 32 | Search |
| Learning rate | 0.00116 | Search |
| Weight decay | 1.4 × 10⁻⁵ | Search |
| Dropout | 0 | Search |
| Epochs | 10 (real layer), 12 (simulated layer) | Search |
| Residual penalty | 0.25 | Section 3.6.3 |
| Current-term features in the recent part | Yes | Section 3.6.3 |

The final model has 6,005 parameters in the additive part and 21,505 in the event encoder. A fit on the real layer takes about half a minute on a four-core laptop processor without a graphics card.

## 3.8 Evaluation of accuracy

### 3.8.1 Metrics

Predictions are evaluated at each checkpoint and pooled over checkpoints, with:

- discrimination: the area under the ROC curve (AUROC) and under the precision-recall curve (AUPRC);
- calibration: the expected calibration error over ten bins of equal size, the Brier score and reliability plots;
- usefulness under limited capacity: recall when the 10% or 20% of students with the highest risk at a checkpoint are flagged;
- survival view: the time-dependent concordance index and the integrated Brier score, with survival computed as the product of one minus the hazard over semesters.

### 3.8.2 Uncertainty

Confidence intervals are 95% percentile intervals from a bootstrap that resamples students, not rows, so that the dependence between a student's checkpoints is respected. Accuracy and group-fairness analyses use 1,000 resamples; the other analyses use 500. The same resamples are applied to all models, so that differences between STRIDE and each comparison model have their own intervals. A difference is called a difference only when its interval excludes zero.

### 3.8.3 Sensitivity analyses

Every model was retrained and re-evaluated without the two undated fee indicators, without the 350 students with imposed trajectories, and without the students who have no curricular data.

### 3.8.4 Final test

After all modelling decisions were fixed, every model was trained once on all development students and evaluated once on the 885 held-out students. The evaluation script was committed before it was run and refuses to run a second time. No model, setting or analysis was changed afterwards on the strength of this result. Analyses added later (the second score of Section 3.11.2 and the final-outcome label) are therefore cross-validated only.

### 3.8.5 Further analyses of accuracy

- **Ablations.** The model was retrained with each of the following removed: momentum features, pass-mark persistence features, non-academic features, the undated fee indicators, the residual, and the cumulative-state token.
- **Value of the encoder.** The final model was retrained with the weak residual penalty and compared with the final model on the same folds and seeds.
- **Value of the earlier record.** For each semester from the second onwards, two models were trained on that semester's rows only: one with all inputs, and one without the features that summarise earlier semesters. Separate models per semester were used because removing features from a single pooled model also changes its flexibility.
- **Rule-free label.** All four models were trained on the final-outcome label of Table 3.2 and evaluated at the semester-1 checkpoints. Single visible features were evaluated as rankers on both this label and the main label, to show how much of the ranking one input carries.

## 3.9 Fairness audit

The audit joins the audit attributes to the out-of-fold predictions. Groups are defined by gender, marital status (single or not), international status and special educational needs; the reference groups are women, single, national and no special needs. A group comparison is reported only if both groups contain at least 30 events, and intersections only where cells meet this size. The international (94 students) and special-needs (42) groups fall below it and are marked as too small throughout.

The audit consists of six analyses.

1. **Group metrics per checkpoint.** For each group: flag rate, recall and false-negative rate with the top 10% and 20% of all students flagged; AUROC; calibration. Gaps are group minus reference, with bootstrap intervals. The area between the groups' ROC curves, ABROCA (Gardner et al., 2019), is reported with a noise floor from 200 permutations of the group labels.
2. **Detection delay.** For each student who eventually leaves: the first checkpoint at which they were flagged, and the number of checkpoints between that flag and leaving. Group gaps are standardised by semester of leaving, because later leavers can be flagged for longer.
3. **Cumulative disadvantage.** At each checkpoint students are stratified by their current-term mean mark, and the group gap in predicted risk is computed within strata. The same is done for the observed dropout rate and for their difference. The question is whether a gap at equal current performance widens over semesters.
4. **Proxy probe.** A logistic regression and a small gradient-boosted model are trained to recover each audit attribute from the feature matrix, from subsets of it, from the model's risk score and from its learned representation. The AUROC of the probe measures how much of the attribute is recoverable, not whether the model uses it.
5. **Explanation disparity.** For each prediction the contribution of the static part is compared with that of the grade-related parts (history, recent, momentum), by group. Contributions are centred on the average development row, so that an offset shared by everyone is not counted. This answers what the probe cannot: whether entry attributes that proxy a group raise that group's risk.
6. **Recording bias in disciplinary data.** The simulated layer was regenerated with sanctions recorded 1.5 times as often for men at equal true conduct, and all models were retrained. The test asks whether the audit detects the bias in the data and how far it moves risk gaps. It is possible only in simulation, where true conduct is known.

Two follow-up analyses were added after the first results. A ranking gap between men and women at the headline checkpoint was decomposed by reweighting men to women's distribution over bands of the current-term mean mark, separately among leavers and stayers. And the gender comparison was repeated on the final-outcome label, with missed dropouts counted at a predicted probability of 0.5.

## 3.10 Evaluation of explanations

Because the model is additive, the explanation of a prediction is the list of its parts and, within each part, the contribution of each feature or event. These values are exact. Four properties were evaluated.

- **Completeness.** The share of the residual in each prediction, and the proportion of predictions marked incomplete (Section 3.6.3).
- **Faithfulness.** For each prediction, the one, two or three current-semester events with the largest stated contribution are hidden from the model and the score is recomputed. The change is compared with the change from hiding the same number of random events of the same semester, and with the stated contribution.
- **Stability.** The five reasons with the largest absolute centred contribution are compared between two training seeds, and between consecutive checkpoints of the same student. The overlap between two different students at the same checkpoint serves as the reference.
- **Composition over time.** The share of each part in the total absolute contribution is tracked by semester, to show how the explanation shifts from entry attributes and current marks towards history and momentum.

## 3.11 Decision rules of the support system

### 3.11.1 Risk flag

At each checkpoint the 10% of enrolled students with the highest predicted risk of leaving this semester receive the risk flag. Ten per cent represents a fixed intervention capacity.

### 3.11.2 Second score and watch list

The risk flag was first judged against a broader standard than leaving. A student-semester was classified as "leaves", "stays and fails the semester" or "stays and passes", and a student in either of the first two classes was counted as in need of support. This showed how many flagged students are in need and how many students in need are flagged.

To reach failing students who stay, a second model was trained on the "in need" label of Table 3.2. It is the same model with the same inputs, folds, seeds and settings; only the label differs. Its output is the need score. The watch list consists of the students without a risk flag whose need score is at least 0.5, that is, students more likely than not to leave or fail the semester. The level was set as the natural reading of a calibrated probability, and alternatives from 0.2 to 0.7 are reported. Two earlier definitions of the watch list (the next 10% by leaving risk, and a leaving risk of at least 2%) were evaluated and replaced; they are reported for comparison.

### 3.11.3 Anomaly flag

The anomaly flag marks a sharp fall against the student's own record while the risk flag is off. It is raised when the current average lies at least 1.5 own standard deviations below the student's own past mean, or the share of absent assessments rises by at least 0.40 against the student's own past. It remains until a checkpoint shows recovery (deviation within 0.5 standard deviations and absent change below 0.20). The thresholds were set from the distributions of the features before any outcome was examined. The flag requires one completed semester and so cannot occur in semester 1. Each episode is followed to one of four ends: it becomes a risk flag, the student recovers, the student leaves without a risk flag, or the data end.

### 3.11.4 Routing

A listed student is routed by the share of the predicted leaving risk that is fee-related: at 0.60 or above to financial aid, at 0.40 or below to the academic adviser, and in between to both. Disciplinary data never enter the routing rule and are never used to withhold support.

### 3.11.5 Sensitivity of the chosen thresholds

The anomaly thresholds, the routing cut-offs and the recourse criteria were each varied over a range, and the conclusions drawn from them were checked at every setting.

## 3.12 Recourse

Recourse asks what a flagged student would have to achieve for the flag to clear. Counterfactuals are generated with DiCE (Mothilal et al., 2020) on STRIDE itself, with no surrogate model.

- **Actionable changes.** The mean mark at the remaining assessments (every unit shifted by the same amount), attendance at assessments the student missed, and, in the simulated layer, payment of outstanding fees. Everything dated earlier is frozen.
- **Procedure.** Each candidate change is written into a copy of the student's records, and the model's inputs are rebuilt from that copy with the same code as for real predictions. The copy is scored by the five models that were not trained on that student and compared with the flag threshold. The model is evaluated on a grid (mean mark from 0 to 20 in steps of one; attendance; payment), DiCE searches the grid by random sampling, and the counterfactual with the lowest required mark is kept. An exhaustive scan of the grid confirms the result.
- **Horizons.** One assessment ahead, and the rest of the semester.
- **Reported quantities.** Whether a counterfactual exists, the mark required, and the gain it represents over the student's previous assessment, as a curve over the gain one is prepared to call achievable.

How often students actually achieve a given gain within a semester is not reported for the real layer, for the reason given in Section 3.14.

## 3.13 Prototype and reproducibility

The decision-support prototype is a web application with five pages: a cohort view ranked by risk with the three signals and the route; a student view with the risk over time, the breakdown of the prediction, its five main reasons and the events of the current semester; the fairness audit; the comparison of models; and a page that scores uploaded student files with the trained models. The cohort and student views show simulated semesters only and say so on every page. The upload path was tested with files built from held-out students, anonymised, cut off at a checkpoint and stripped of outcomes and audit attributes.

Every number in the thesis is written to a file by a script that reads its settings from a configuration file. A single command runs the 27 steps that regenerate all results except the final test. Retraining the six main models from scratch reproduced the real-layer models bit for bit and the simulated-layer predictions to six decimal places. The software is written in Python 3.11 with PyTorch, scikit-learn, InterpretML, CatBoost, scikit-survival, DiCE and Streamlit, and is covered by 333 automated tests. All computation was done on a laptop with a four-core processor and no graphics card. A full run of the pipeline takes about 18 hours on that machine, most of it for the ablation and sensitivity retraining, and the four side experiments about six hours more.

## 3.14 Limitations of the method

1. **Generated within-semester marks.** In the real layer the continuous assessments are derived from each unit's final mark. A mark dated day 45 therefore already reflects the end-of-semester result, and changes in marks within a real semester come from the generator. This affects every real-layer result that depends on what is known before the examination or on movement within a semester:
   - accuracy at the Seq1 and Seq2 checkpoints, which is overstated, so that the three checkpoints of a semester appear almost equally informative;
   - detection delay, since early flags are easier than they would be with real assessments;
   - the reach of the need score and watch list before the examination;
   - the anomaly flag, which compares generated assessments with the student's earlier record;
   - recourse, for which no claim is made about how often real students achieve the required gains.
2. **Inferred time of leaving.** The semester of leaving is inferred (Section 3.2.4). The semester-2 label is partly a function of semester-2 results. The final-outcome label avoids the rule but excludes students still enrolled and has no held-out test.
3. **The examination checkpoint is close to "after results".** At day 120 all marks of the semester are visible, and the final mark of each unit is a fixed combination of them. Whether a student who stays has failed the semester can then be computed from visible inputs. Results at the examination checkpoint for the need label, and for the leaving label in semester 2, describe the situation once results are in effect known, not an early warning. The leakage test cannot detect this, because each input is legitimately visible. Results for the need score are therefore also reported by checkpoint.
4. **Simulated semesters.** Everything that depends on dated fees, sanctions, reasons for leaving or more than one earlier semester rests on simulation: routing, the life cycle of the anomaly flag, the recording-bias test and most of the progression analysis. Leaving for unpaid fees is nearly determined by the simulated balance.
5. **Undated fee indicators.** The two real fee indicators may have been recorded after a student left. Results are given with and without them, and the result without them is the conservative one.
6. **Mixed horizon.** In semesters 1 and 2 the two-semester label includes exits in semesters 3 and 4. Those dropouts are real, but their semester is simulated. This affects the real-layer accuracy, fairness, detection-delay and explanation results on that label.
7. **One institution and one cohort.** The data carry no intake year, so no test across intakes is possible. The held-out students are unseen students of the same cohort, not a new intake or institution.
8. **Small groups.** International and special-needs students are too few to audit, and the held-out set contains 44 dropouts at the headline checkpoint.
9. **Untuned comparison models.** The three reference models use default settings.
10. **One sequence architecture.** The conclusion about the transformer holds for one architecture, one search budget and at most two real semesters of history; it is not a claim about sequence models in general.
11. **Second score.** The need score has no held-out test and no explanation breakdown, and watch-list students are routed by the fee share of the leaving risk.
12. **Recourse assumptions.** A change in marks is spread evenly over units, and a missed unit is assumed to receive the target mark.

---

## References cited in this chapter

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
- Gardner, J., Brooks, C., & Baker, R. (2019). Evaluating the fairness of predictive student models through slicing analysis. *LAK*.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Mothilal, R. K., Sharma, A., & Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations. *FAT\**.
- Nori, H., Jenkins, S., Koch, P., & Caruana, R. (2019). InterpretML: A unified framework for machine learning interpretability. *arXiv:1909.09223*.
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *NeurIPS*.
- Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). Predict Students' Dropout and Academic Success [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
- Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). Predicting student dropout and academic success. *Data*, 7(11), 146.
- Singer, J. D., & Willett, J. B. (1993). It's about time: Using discrete-time survival analysis to study duration and the timing of events. *Journal of Educational Statistics*, 18(2), 155-195.
- Tutz, G., & Schmid, M. (2016). *Modeling Discrete Time-to-Event Data*. Springer.
- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*.
