# STRIDE: A Fairness-Aware, Explainable Decision-Support System for Student Retention

Draft assembled by `build_draft.py` from the chapter files; edit those and rebuild.
Figures are linked from `results/figures/` and `results/screenshots/`.

---

## Abstract

Early-warning systems for student dropout are usually judged on accuracy alone, yet advisers must understand a warning and institutions must show that it treats groups fairly. This thesis develops and audits STRIDE, a decision-support system that estimates, after each assessment of each semester, the risk that a student leaves. STRIDE is an additive discrete-time competing-risks hazard model over entry attributes, progression features and current-semester events, so every prediction is exactly the sum of named contributions. It is evaluated on 4,424 students of a Portuguese polytechnic (Realinho et al., 2022): two real semesters, and four simulated semesters reported separately as a demonstration.

After the first-semester exam, STRIDE identifies students who leave that semester with an AUROC of 0.963 in cross-validation and 0.965 on held-out students, and predicts the final outcome (dropout or graduation) with an AUROC of 0.930. It matches logistic regression and exceeds an explainable boosting machine; it matches gradient boosting on held-out students and exceeds it on longer horizons. Every prediction has a complete explanation. A transformer encoder added nothing, and the earlier record helped only modestly.

Fairness depended on the horizon. For leaving this semester no group was missed more often; men were ranked less accurately after the first semester because failing men more often stayed enrolled, not because the model scored them differently. For the final outcome, women who dropped out were missed more often than men (26% against 18%). Judged against need, 99% of students under the top-10% flag left or failed the semester, but at the first assessment the flag reached only 33% of failing students who stayed. A second score and watch list raised this to 81%, on a list twice as long. According to the model, only a pass-level performance clears a flag. A prototype demonstrates the system on simulated data.

---

# Chapter 1. Introduction

## 1.1 Problem and motivation

Students who leave higher education without a degree lose time and money, and their institutions lose students they admitted and taught. Many institutions therefore want to know early which students are at risk, so that an adviser can reach them while support can still change the outcome. Student records make this possible: marks, attendance, fee payments and administrative events accumulate from the first weeks of the first semester. [Add references on the scale and cost of dropout and on early-warning systems.]

A prediction alone does not help a student. Three conditions decide whether an early-warning system is usable.

First, a warning must arrive in time and rest only on what is known when it is issued. A model trained on end-of-semester records can look accurate and still be useless in week seven, and inputs that quietly encode the outcome make reported accuracy meaningless.

Second, an adviser must be able to understand a warning. A risk score with no reasons gives the adviser nothing to say to the student and nothing to act on. Explanations added to an opaque model after the fact are approximations, and an adviser cannot tell when they are wrong.

Third, an institution must be able to show that the system treats groups of students fairly. A model can be accurate overall and still miss one group more often than another, or attach risk to who a student is and not to what the student has done. Excluding protected attributes from a model does not settle this, because other inputs can stand in for them.

There is also a fourth condition that is easily overlooked. A warning system is usually evaluated against one event, leaving. But a student who fails a semester and stays also needs support, and by that standard such a student is a false alarm if flagged and invisible if not. Whether a flag reaches the students who need help is a different question from whether it predicts departure, and an institution with limited advising capacity needs the answer to the first.

## 1.2 Aim and research questions

This thesis develops and audits STRIDE, a decision-support system that estimates the risk that a student leaves, after each assessment of each semester, with an explanation that is exact by construction, and that is audited for fairness across groups. It addresses four research questions.

1. **Accuracy with full explainability.** Can an additive, fully explainable hazard model match black-box and glass-box models in identifying students who leave, at each assessment of a semester?
2. **Sequence modelling.** Does a sequence model over a student's semesters add to hand-built features that describe the student's progression?
3. **Fairness and horizon.** Does the system treat groups fairly, and does the answer depend on the prediction horizon?
4. **Reaching students in need.** Does a risk flag reach the students who need support, and what does a second tier of warning add?

## 1.3 Approach

The system is built on the public dataset of Realinho et al. (2022), which describes 4,424 students of a Portuguese polytechnic over their first two semesters and records their final status. Predictions are made at three checkpoints in each semester. A single function controls what the model may see at each checkpoint, and automated tests fail if any input uses later information. Because the source ends after the second semester, four further semesters were simulated so that the method could be demonstrated over a whole programme; results on simulated semesters are reported separately and never presented as real performance.

The model is a discrete-time competing-risks hazard model whose prediction is the sum of named contributions: entry attributes, academic history, the current semester, momentum, and non-academic factors. It is compared with logistic regression, an explainable boosting machine and gradient-boosted trees on the same inputs and the same splits. Protected attributes never enter any model and are used only in the audit. A fifth of the students were set aside and used once, for a final test.

## 1.4 Contributions

1. **An additive hazard model with exact, complete explanations.** STRIDE matches logistic regression and gradient boosting on held-out students and exceeds an explainable boosting machine, while every prediction decomposes exactly into named contributions with a negligible unexplained remainder.
2. **A clean negative result for sequence modelling.** A causal transformer over the semesters, given every opportunity to contribute, adds nothing once progression features and current-semester summaries are in the additive part. The three model settings that establish this are reported in full.
3. **Evaluation of flags against need, and a second tier.** Judged against "leaves or fails the semester", a flag on the top tenth of students falls almost only on students in need but reaches a minority of failing students who stay. A second score trained on that broader outcome, and a watch list built on it, more than double the reach at the first assessment of a semester.
4. **A fairness finding that depends on the horizon, with its cause.** For leaving in the current semester men are ranked less accurately, and a decomposition traces this to outcomes rather than to the model. For the eventual outcome, women who drop out are missed more often. The audit also shows where proxies for protected attributes raise a group's predicted risk and where they do not.
5. **A reproducible pipeline with tested safeguards.** Leakage tests, a single-use final test set, fixed seeds and a one-command pipeline make every reported number traceable to a script and a configuration file.

## 1.5 Scope

The thesis is a methodological study on one public dataset. It makes no claim about other institutions or intakes, and none about the effect of acting on a warning: no intervention was carried out and no adviser used the prototype. Results that depend on dated fees, disciplinary records, reasons for leaving or more than one earlier semester come from simulated semesters and show that the method works, not how well it would perform. Within the two real semesters, assessment-level marks are generated from the real semester results; the consequences are stated where they matter (Section 3.14).

## 1.6 Outline

Chapter 2 reviews the literature on dropout prediction, interpretable models, fairness in educational prediction and counterfactual recourse. Chapter 3 describes the data, the model and the evaluation. Chapter 4 reports the results. Chapter 5 discusses them in the light of the research questions, draws out the implications for an institution, and sets out the limitations and future work.

---

# Chapter 2. Literature review

Not drafted yet. Planned sections: dropout prediction in higher education; time-to-event and landmark framing; interpretable models; fairness in educational prediction; counterfactual recourse; decision support and capacity.

---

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

# Chapter 4. Results

This chapter reports the results in the order of the methodology. Section 4.1 justifies the final form of the model. Sections 4.2 and 4.3 report accuracy and the value of the earlier record. Section 4.4 reports the fairness audit, Section 4.5 the evaluation of explanations, Section 4.6 the decision rules and Section 4.7 recourse. Section 4.8 illustrates the system with three students and the prototype, Section 4.9 covers reproducibility, and Section 4.10 summarises the findings.

Unless stated otherwise, results are cross-validated on the 3,539 development students, refer to the real layer (semesters 1 and 2) with the two undated fee indicators included, and concern the label "leaves this semester". Square brackets give 95% bootstrap intervals over students. Results on semesters 3 to 6 are labelled as simulated and serve as a method demonstration only.

## 4.1 The form of the model

### 4.1.1 Three settings

Table 4.1 compares the three settings described in Section 3.6.3 at the headline checkpoint (semester 1, after the examination; 176 dropouts among 3,539 students).

**Table 4.1. Three settings of STRIDE at the headline checkpoint.**

| Setting | AUROC | AUPRC | Recall, top 10% | Flagged predictions with incomplete explanation |
|---|---|---|---|---|
| 1. Weak residual penalty (chosen by the search) | 0.960 | 0.517 | 80% | 47% |
| 2. Strong residual penalty | 0.956 | 0.464 | 79% | 0% |
| 3. Strong penalty and current-term features in the additive part (final) | 0.963 | 0.581 | 87% | 0% |

Under the first setting almost half of the flagged predictions drew more than a quarter of their contribution from the residual, the one part of the model that cannot be attributed to a named input. The strong penalty removed this at a cost in precision. Adding the eleven current-term summary features to the additive part recovered that cost and more: against setting 2, AUPRC rose by 0.117 [0.073, 0.155] and recall in the top 10% by 0.080 [0.015, 0.118]. Two-feature interaction terms were also tested and not adopted, since they produced no measurable gain on their own (AUPRC +0.010 [-0.001, +0.023]).

### 4.1.2 The sequence encoder contributes nothing

In the final model the transformer can influence a prediction only through the residual. To test whether it would contribute if allowed to, the final model was retrained with the weak penalty. Table 4.2 gives the change.

**Table 4.2. Final model with a free encoder, minus the final model.**

| Layer and label | Scope | AUROC | AUPRC |
|---|---|---|---|
| Real, this semester | All checkpoints | +0.0001 [-0.0000, +0.0002] | +0.002 [+0.000, +0.004] |
| Real, this semester | Headline checkpoint | +0.0005 [-0.0000, +0.0009] | +0.009 [+0.003, +0.015] |
| Real, two semesters | All checkpoints | 0.0000 | 0.000 |
| Simulated, this semester | All checkpoints | +0.0001 [+0.0000, +0.0002] | +0.001 [+0.000, +0.002] |
| Simulated, two semesters | All checkpoints | +0.0007 [+0.0003, +0.0013] | +0.001 [+0.000, +0.003] |

The largest gain is 0.0005 in AUROC and 0.009 in AUPRC. Even when free, the residual carried only 1% to 4% of the average prediction, and its value did not grow in later semesters, where more history is available. Given the same information as additive features, a causal transformer over the semesters added nothing of practical size. This also explains setting 1: there the encoder had been standing in for the current-term summaries that the additive part lacked.

### 4.1.3 Ablations

**Table 4.3. Change in AUROC over all checkpoints when a component is removed.**

| Removed | Real layer | Simulated layer |
|---|---|---|
| Momentum features | -0.0007 [-0.0011, -0.0002] | 0.0000 |
| Pass-mark persistence features | -0.0001 | +0.0001 |
| Non-academic features | not available | -0.0176 [-0.0235, -0.0124] |
| Undated fee indicators | 0.0000 | -0.0003 [-0.0006, -0.0001] |
| Residual | 0.0000 | 0.0000 |
| Cumulative-state token | 0.0000 | 0.0000 |

Only the non-academic features matter substantially, and only where they exist. Removing a single progression family changes little, because the families overlap; Section 4.3 measures their joint value. The residual and the state token can be removed without any loss.

The model evaluated in the rest of this chapter is therefore an additive hazard model with 6,005 parameters in its additive part.

## 4.2 Accuracy

### 4.2.1 By checkpoint

**Table 4.4. STRIDE by checkpoint, real layer.**

| Semester | Checkpoint | Students | Dropouts | AUROC | AUPRC | Recall, top 10% |
|---|---|---|---|---|---|---|
| 1 | Seq1 | 3,539 | 176 | 0.954 [0.940, 0.965] | 0.532 [0.454, 0.606] | 78% |
| 1 | Seq2 | 3,539 | 176 | 0.958 [0.946, 0.968] | 0.533 [0.457, 0.612] | 78% |
| 1 | Exam | 3,539 | 176 | 0.963 [0.949, 0.974] | 0.581 [0.510, 0.655] | 87% |
| 2 | Seq1 | 3,363 | 344 | 0.984 [0.981, 0.988] | 0.831 [0.785, 0.875] | 80% |
| 2 | Seq2 | 3,363 | 344 | 0.987 [0.984, 0.990] | 0.852 [0.804, 0.897] | 81% |
| 2 | Exam | 3,363 | 344 | 0.990 [0.988, 0.993] | 0.877 [0.837, 0.917] | 83% |
| All | All | 20,706 rows | 1,560 | 0.980 [0.976, 0.984] | 0.787 [0.751, 0.823] | 81% |

Accuracy rises only slightly within a semester. This is expected from the data: the continuous assessments of the real layer are derived from the final marks (Section 3.14), so the first checkpoint already carries most of the semester's result. The very high values in semester 2 reflect the rule by which leaving after semester 2 was inferred. The headline figure is therefore the semester-1 examination: an AUROC of 0.963, with 87% of the students who leave found among the 10% with the highest risk.

Figure 4.1 shows the four models across checkpoints.

![Figure 4.1. Accuracy across checkpoints, real layer.](results/figures/accuracy_progression_real.png)

### 4.2.2 Against the comparison models

**Table 4.5. The four models, real layer, cross-validated.**

| Scope | Model | AUROC | AUPRC | Recall, top 10% | Calibration error |
|---|---|---|---|---|---|
| Headline checkpoint | STRIDE | 0.963 [0.949, 0.974] | 0.581 [0.510, 0.655] | 0.869 | 0.006 |
| | Logistic regression | 0.961 [0.947, 0.972] | 0.541 [0.468, 0.622] | 0.835 | 0.003 |
| | EBM | 0.957 [0.943, 0.969] | 0.556 [0.479, 0.649] | 0.841 | 0.010 |
| | CatBoost | 0.969 [0.957, 0.980] | 0.697 [0.631, 0.763] | 0.875 | 0.010 |
| All checkpoints | STRIDE | 0.980 [0.976, 0.984] | 0.787 [0.751, 0.823] | 0.813 | 0.003 |
| | Logistic regression | 0.978 [0.974, 0.982] | 0.794 [0.761, 0.823] | 0.795 | 0.009 |
| | EBM | 0.971 [0.966, 0.976] | 0.736 [0.698, 0.770] | 0.768 | 0.022 |
| | CatBoost | 0.982 [0.977, 0.986] | 0.837 [0.808, 0.865] | 0.824 | 0.004 |
| Two-semester label, all checkpoints | STRIDE | 0.907 [0.897, 0.917] | 0.808 [0.788, 0.830] | 0.374 | 0.009 |
| | Logistic regression | 0.906 [0.894, 0.916] | 0.807 [0.787, 0.827] | 0.377 | 0.014 |
| | EBM | 0.890 [0.879, 0.902] | 0.779 [0.756, 0.801] | 0.370 | 0.040 |
| | CatBoost | 0.882 [0.871, 0.894] | 0.754 [0.730, 0.781] | 0.361 | 0.042 |

In cross-validation STRIDE is level with logistic regression and ahead of the explainable boosting machine. It is slightly behind CatBoost on the label "leaves this semester": at the headline checkpoint CatBoost has the higher AUROC (0.969 against 0.963) and is clearly more precise (AUPRC difference -0.116 [-0.182, -0.058]). On the two-semester label the order reverses: STRIDE and logistic regression lead, and CatBoost is 0.025 lower in AUROC; the same holds for the final outcome (Section 4.2.5). On held-out students the four models are indistinguishable at the headline checkpoint (Section 4.2.3). The timing of exits after semester 2 in the two-semester label is simulated (Section 3.14, limitation 6); the final-outcome label, which needs no timing, points the same way. STRIDE is the best-calibrated model in every scope but one (Figure 4.2).

![Figure 4.2. Reliability of the predicted risk, real layer.](results/figures/reliability_real.png)

In the survival view at the examination checkpoints, the time-dependent concordance index is 0.980 [0.975, 0.985] for STRIDE, 0.980 for logistic regression, 0.974 for the explainable boosting machine and 0.985 for CatBoost; the integrated Brier scores are 0.035, 0.037, 0.042 and 0.032.

Table 4.6 counts all paired comparisons between STRIDE and each model over five metrics and three scopes.

**Table 4.6. STRIDE against each model, real layer: number of comparisons whose interval excludes zero.**

| Source | Compared with | STRIDE better | No difference | STRIDE worse |
|---|---|---|---|---|
| Cross-validation | Logistic regression | 4 | 11 | 0 |
| | EBM | 10 | 5 | 0 |
| | CatBoost | 5 | 7 | 3 |
| Held-out students | Logistic regression | 0 | 15 | 0 |
| | EBM | 6 | 9 | 0 |
| | CatBoost | 2 | 13 | 0 |

### 4.2.3 Held-out students

**Table 4.7. STRIDE on the 885 held-out students, tested once.**

| Scope | Measure | Held-out | Cross-validation |
|---|---|---|---|
| Headline checkpoint (44 dropouts) | AUROC | 0.965 [0.950, 0.978] | 0.963 |
| | AUPRC | 0.566 [0.422, 0.721] | 0.581 |
| | Recall, top 10% | 82% [69, 94] | 87% |
| All checkpoints | AUROC | 0.982 [0.975, 0.987] | 0.980 |
| | AUPRC | 0.818 [0.760, 0.867] | 0.787 |
| Two-semester label, all checkpoints | AUROC | 0.900 [0.877, 0.923] | 0.907 |

The cross-validated estimates hold on students the models never saw. Across all four models and metrics, the cross-validated value lies inside the held-out interval in 94% of 200 comparisons.

At the headline checkpoint the four models are indistinguishable in ranking on the held-out students: AUROC 0.965 for STRIDE and CatBoost, 0.964 for logistic regression and 0.961 for the explainable boosting machine. CatBoost's cross-validated lead in precision was not confirmed (difference -0.021 [-0.144, +0.108]), although with 44 dropouts it cannot be ruled out either. The three cross-validated comparisons that STRIDE lost to CatBoost all became "no difference" (Table 4.6).

### 4.2.4 Sensitivity

Without the two undated fee indicators STRIDE reaches 0.962 [0.948, 0.973] at the headline checkpoint and 0.980 over all checkpoints: for this label they make no difference. On the two-semester label they are worth 0.012 in AUROC (0.907 against 0.895). Over all checkpoints the AUROC is 0.978 without the students whose trajectories were imposed and 0.979 without the students lacking curricular data, against 0.980.

### 4.2.5 The final outcome

The headline label depends on an inferred time of leaving. Table 4.8 reports the analysis that needs no such inference: predicting, after the semester-1 examination, whether a student's final status is dropout or graduate (2,904 development students, 1,137 dropouts).

**Table 4.8. Predicting the final outcome after the semester-1 examination, cross-validated.**

| Model | AUROC with fee indicators | AUROC without | AUPRC with | Calibration error with |
|---|---|---|---|---|
| STRIDE | 0.930 [0.919, 0.940] | 0.917 [0.906, 0.927] | 0.927 | 0.013 |
| Logistic regression | 0.932 [0.922, 0.942] | 0.915 [0.904, 0.927] | 0.927 | 0.020 |
| EBM | 0.920 [0.909, 0.931] | 0.902 [0.890, 0.914] | 0.915 | 0.053 |
| CatBoost | 0.917 [0.906, 0.928] | 0.894 [0.883, 0.907] | 0.909 | 0.039 |

The order of the models is the same as on the two-semester label. STRIDE is level with logistic regression (-0.002 [-0.007, +0.003]) and ahead of the explainable boosting machine (+0.010 [+0.003, +0.016]) and CatBoost (+0.013 [+0.006, +0.019]). Here the undated fee indicators do matter, by 0.013 in AUROC. Since they may have been recorded after a student left, 0.917 is the conservative figure. STRIDE reaches 0.923 already after Seq1.

**Table 4.9. How much a single visible input explains at the headline checkpoint (AUROC).**

| Students ranked by | Leaves after semester 1 | Final outcome |
|---|---|---|
| Share of units not passing, alone | 0.942 [0.928, 0.954] | 0.899 [0.885, 0.910] |
| Mean mark so far, alone | 0.943 [0.929, 0.955] | 0.894 [0.880, 0.907] |
| STRIDE trained on that label | 0.963 [0.948, 0.974] | 0.930 [0.919, 0.939] |
| STRIDE trained on leaving this semester | (as above) | 0.872 [0.857, 0.888] |
| STRIDE trained on leaving within two semesters | 0.929 [0.914, 0.942] | 0.928 [0.917, 0.938] |

One mark-based input carries most of the ranking on either label; the full model adds 0.02 to 0.03 in AUROC. The task is, in this data, largely decided by first-semester marks. The table also shows that the scores are specific to their horizon: the risk of leaving this semester is a poor predictor of the final outcome (0.872), as a short-horizon score should be.

### 4.2.6 Simulated semesters (method demonstration)

Over all checkpoints of semesters 3 to 6, STRIDE reaches an AUROC of 0.993 [0.991, 0.994] and an AUPRC of 0.907, level with CatBoost (0.993, 0.908) and ahead of logistic regression (0.989, 0.878) and the explainable boosting machine (0.986, 0.872). On the two-semester label it reaches 0.957. These values show that the method runs over a full programme with competing causes; they are not estimates of real performance, and leaving for unpaid fees is nearly determined by the simulated balance.

## 4.3 What the earlier semesters add

Table 4.10 compares, semester by semester, a model with all inputs and a model without the features that summarise earlier semesters.

**Table 4.10. Model without the earlier record, minus the full model.**

| Layer, label | Semester | After Seq1: AUPRC | After the examination: AUPRC |
|---|---|---|---|
| Real, this semester | 2 | -0.023 [-0.043, -0.008] | +0.009 [-0.005, +0.023] |
| Real, two semesters | 2 | -0.017 [-0.024, -0.009] | -0.005 [-0.011, +0.002] |
| Simulated, this semester | 3 | -0.017 [-0.032, -0.003] | -0.016 [-0.028, -0.004] |
| | 4 | -0.016 [-0.046, +0.014] | -0.015 [-0.037, +0.010] |
| | 5 | -0.052 [-0.082, -0.022] | -0.043 [-0.071, -0.016] |
| | 6 | -0.009 [-0.087, +0.065] | -0.037 [-0.110, +0.022] |

In the one real semester that has a history, the earlier record improves the prediction right after Seq1 (AUPRC 0.861 against 0.838; AUROC 0.986 against 0.982) and no longer after the examination, when the semester's own marks have replaced it. It matters somewhat more for the two-semester horizon. In the simulated semesters the effect is clear in semesters 3 and 5 and reaches 0.05 in AUPRC (Figure 4.3).

![Figure 4.3. Value of the earlier record, simulated semesters.](results/figures/progression_value_semi.png)

The earlier record therefore earns a real but modest place, mainly early in a semester and for the longer horizon. Together with Section 4.1.2, this locates the time context of the model: it is carried by the hand-built progression features, and a sequence model on top of them adds nothing.

## 4.4 Fairness audit

Comparisons are men against women and non-single against single students. The international and special-needs groups are too small to audit and are not interpreted.

### 4.4.1 Group metrics

**Table 4.11. Gaps for the label "leaves this semester" (group minus reference).**

| Comparison | Scope | AUROC | Flag rate, top 10% | Missed dropouts, top 10% |
|---|---|---|---|---|
| Men - women | All checkpoints | -0.012 [-0.021, -0.004] | +0.086 [+0.068, +0.105] | +0.015 [-0.041, +0.076] |
| | Semester 1, examination | -0.042 [-0.076, -0.012] | +0.068 [+0.047, +0.091] | +0.082 [-0.057, +0.186] |
| | Semester 2, examination | -0.010 [-0.017, -0.003] | +0.108 [+0.084, +0.127] | -0.017 [-0.089, +0.080] |
| Non-single - single | All checkpoints | -0.009 [-0.020, +0.002] | +0.082 [+0.052, +0.115] | 0.000 [-0.072, +0.083] |

Men and non-single students are flagged more often, in line with their higher dropout rates. The share of dropouts missed does not differ between groups. One gap stands out: at the end of semester 1 the model ranks men less well than women (AUROC 0.935 against 0.977). The gap is far smaller in semester 2, and the same pattern appears in all four models.

### 4.4.2 The source of the ranking gap

**Table 4.12. Decomposition of the semester-1 ranking gap (STRIDE).**

| Measure | Women | Men | Men - women |
|---|---|---|---|
| AUROC | 0.977 | 0.935 | -0.042 [-0.078, -0.015] |
| AUROC with women's distribution of marks | 0.977 | 0.973 | -0.005 [-0.011, +0.011] |
| Stayers with a failing mean mark (below 10) | 15.7% | 32.2% | +16.5 points [+13.1, +19.0] |
| Dropout rate among students with a mean below 8 | 42.7% | 23.7% | -18.9 points [-27.4, -10.2] |
| Mean predicted risk among students with a mean below 8 | 0.33 | 0.31 | -0.02 [-0.05, +0.02] |

The interval of the first row differs slightly from Table 4.11 ([-0.076, -0.012]) because the two analyses use different bootstraps (500 and 1,000 resamples); the estimate is the same. Once men are given women's distribution of marks, the gap disappears, in every model. The model assigns men and women the same risk at the same marks. What differs is the outcome: a failing first semester is followed by leaving for 43% of women and 24% of men. Among men many failing students stay, and they are ranked alongside those who leave. The gap thus arises from the outcome rather than from the model. Its practical consequence is that a flag on a male student with failing marks in semester 1 is more often a false alarm. Why failing men stay more often cannot be answered from this data.

### 4.4.3 Longer horizons

On the longer horizons the picture differs. For leaving within two semesters, women who leave are missed more often than men among the top 10% (gap -0.111 [-0.164, -0.057]), and single students more often than non-single students (-0.227 [-0.289, -0.151]). This label's timing for exits after semester 2 is simulated (Section 3.14, limitation 6); the final-outcome label, which needs no timing, points the same way (Table 4.13).

**Table 4.13. Gender and the final outcome (STRIDE, semester-1 examination; 1,922 women, 982 men).**

| Measure | Women | Men | Men - women |
|---|---|---|---|
| Dropout rate | 30.4% | 56.2% | +25.8 points [+21.9, +29.5] |
| AUROC | 0.917 | 0.940 | +0.023 [+0.003, +0.044] |
| AUROC with women's distribution of marks | 0.917 | 0.917 | 0.000 [-0.019, +0.017] |
| Dropouts missed at a predicted risk of 0.5 | 25.6% | 17.8% | -7.9 points [-12.4, -3.1] |
| Graduates flagged at a predicted risk of 0.5 | 4.3% | 5.8% | +1.6 points [-0.7, +3.9] |

Women who eventually drop out are missed more often, by 8 points with the fee indicators and 11 without; the direction is the same in all four models. The reason is visible in the marks: 39% of the women who drop out have a passing mean at the semester-1 examination, against 29% of the men. A model based on first-semester performance has less to go on for them. The ranking gap on this label points the other way and again vanishes once the distribution of marks is equalised.

The fairness conclusion therefore depends on the horizon. For the flag that the system raises (leaving this semester) nobody is missed more often, and men receive more false alarms in semester 1. For the eventual outcome, female dropouts are the under-detected group.

### 4.4.4 Detection delay

At a capacity of 10%, 10% of the students who leave in semesters 1 or 2 are never flagged, and those who are flagged have on average 3.59 checkpoints between their first flag and leaving. Standardised by semester of leaving, men and women receive the same warning (gap 0.00 checkpoints [-0.30, +0.34]). A flag based on the two-semester score gives men a longer warning (+0.46 [+0.09, +0.86]). Figure 4.4 shows the share of leavers flagged by each checkpoint. The length of the warning is affected by limitation 1: the generated continuous assessments make the early checkpoints of a real semester more informative than real ones would be, so real warnings would probably be shorter.

![Figure 4.4. Detection of students who leave, by gender, real layer.](results/figures/detection_delay_real.png)

### 4.4.5 Cumulative disadvantage

At equal current-term marks, the predicted risk of men and women differs by -0.005 in semester 1 and +0.008 in semester 2. The model does not build up a gap at equal performance. In semester 1 it overstates men's risk relative to their observed dropout rate by 0.023 [0.012, 0.034], which is the same phenomenon as in Section 4.4.2 (Figure 4.5).

![Figure 4.5. Risk gap at equal current-term performance, real layer.](results/figures/cumulative_disadvantage_real.png)

### 4.4.6 Proxies and their use

The audit attributes are not inputs, but they can be recovered from the inputs: a probe recovers gender with an AUROC of 0.770 and marital status with 0.936, mainly through the entry attributes (age, programme, attendance regime). From the model's risk score gender is recoverable at only 0.594 [0.572, 0.612].

Whether these proxies are used against a group was examined through the explanations (Table 4.14).

**Table 4.14. Centred contributions to the predicted risk, group minus reference (logit units).**

| Label | Comparison | Entry attributes | Grades |
|---|---|---|---|
| This semester | Men - women | -0.04 [-0.09, +0.00] | +1.50 [+1.24, +1.76] |
| | Non-single - single | -0.06 [-0.13, +0.00] | +0.88 [+0.51, +1.35] |
| Two semesters | Men - women | +0.23 [+0.19, +0.26] | +0.81 [+0.70, +0.92] |
| | Non-single - single | +0.56 [+0.51, +0.62] | +0.60 [+0.43, +0.80] |

For the flag of the system, the higher risk of men and of non-single students comes from their grades; their entry attributes do not raise it. Among flagged students the entry attributes account for 5.5% (men) and 6.7% (women) of the contribution and are never the largest part. On the two-semester label, however, the entry attributes do raise the risk of men, and of non-single students by about as much as their grades do. The two-semester rows rest on a label whose timing after semester 2 is simulated (limitation 6), so their size should be read with that in mind. The finding matches the observed outcome differences, but it is risk attributed to who a student is at entry and not to what the student did, and it argues for showing the static share next to any long-horizon score.

### 4.4.7 Recording bias in disciplinary data (simulated)

When sanctions were recorded 1.5 times as often for men at equal true conduct, the audit of the data showed it: sanctions per true incident were 0.79 for men against 0.51 for women, a ratio of 1.55, against 0.50 and 0.51 in the control. The effect on predictions was small: the risk of the 78 affected students rose by 0.0116 [0.0062, 0.0192], and the gender gap in flag rates by 0.0018 [0.0006, 0.0031]. A biased disciplinary record is thus detectable in the inputs and has little leverage on this model, in which disciplinary features carry little weight.

## 4.5 Explanations

### 4.5.1 Completeness and composition

No prediction in any of the six main runs is marked incomplete. The residual's mean share of a prediction is 0.1% and its largest share 6%, against a threshold of 25%. Table 4.15 shows what predictions are made of.

**Table 4.15. Share of each part in the total absolute contribution.**

| Semester | Static | History | Recent | Momentum | Non-academic | Residual |
|---|---|---|---|---|---|---|
| 1 (real) | 22% | 12% | 59% | 3% | 5% | 0.1% |
| 2 (real) | 15% | 30% | 40% | 12% | 4% | 0.1% |
| 3 (simulated, academic cause) | 12% | 13% | 39% | 18% | 17% | 0.1% |
| 6 (simulated, academic cause) | 11% | 24% | 36% | 16% | 13% | 0.1% |
| 3 (simulated, fee cause) | 16% | 19% | 15% | 10% | 40% | 0.1% |
| 6 (simulated, fee cause) | 16% | 23% | 18% | 9% | 33% | 0.0% |

From semester 1 to semester 2 the weight of the entry attributes and of the current marks falls, while history rises from 12% to 30% and momentum from 3% to 12% (Figure 4.6). The explanation follows the student's progression: as a record accumulates, the model relies on it. For students who leave for a fee-related reason in the simulated semesters, the non-academic part makes up 68% of the contribution.

![Figure 4.6. Composition of the explanation by semester, real layer.](results/figures/explanation_progression_real.png)

### 4.5.2 Faithfulness

**Table 4.16. Mean absolute change of the score when one current-semester event is hidden.**

| Run | Event with the largest stated contribution | Random event | Ratio | Same direction as stated |
|---|---|---|---|---|
| Real, this semester | 0.274 | 0.075 | 3.6 | 99% |
| Real, two semesters | 0.037 | 0.017 | 2.2 | 98% |
| Simulated, academic cause | 0.160 | 0.028 | 5.6 | 96% |
| Simulated, fee cause | 0.136 | 0.026 | 5.2 | 96% |

Hiding the event the model names moves the prediction 3.6 times more than hiding a random event of the same semester (difference +0.198 [+0.195, +0.201]), almost always in the stated direction, and by about the stated amount (correlation between stated and actual change 0.96). The ratio grows within a semester, from 3.2 after Seq1 to 4.6 after the examination, as more events become available.

### 4.5.3 Stability

Between consecutive checkpoints of the same semester, a student's five main reasons overlap by 0.80, and the first reason stays the same in 81% of cases. Into the next semester the overlap falls to 0.40, against 0.28 between two different students. Explanations are thus continuous within a semester and largely rebuilt when a new one begins, which is where the prediction itself moves most.

Between two training seeds the five main reasons overlap by 0.55 [0.54, 0.55] on average, and by 0.75 for flagged students, for whom the first reason agrees in 93% of cases. Each seed agrees more closely with the average of the five (0.67). For students at low risk the contributions are small and close together, so their order changes easily. The prototype therefore shows the five-seed average and never a single seed.

## 4.6 Decision rules

### 4.6.1 The risk flag judged against need

Of 6,902 student-semesters in the real layer, 520 end with the student leaving, 816 with the student staying after failing the semester, and 5,566 with the student passing. Students in need are thus 19% of a checkpoint's cohort.

**Table 4.17. The risk flag judged against need, real layer.**

| | Top 10% flagged | Top 20% flagged |
|---|---|---|
| Flagged students who leave | 61% | 37% |
| Flagged students who fail and stay | 38% | 48% |
| Flagged students who pass | 0.7% | 15% |
| Leavers flagged during the semester | 89% | 99% |
| Failing stayers flagged during the semester | 41% | 87% |

Practically every flagged student either leaves or fails: what an accuracy table counts as a false alarm is a student who needs an adviser anyway. The limit is capacity, not ranking. A tenth of the cohort cannot contain the fifth that is in need, and since the model places leavers first, 59% of failing students who stay are never flagged.

### 4.6.2 The second score and the watch list

**Table 4.18. Ranking students in need: the need score against the leaving risk.**

| Measure | Real layer | Simulated layer |
|---|---|---|
| AUROC for "in need": need score / leaving risk | 0.992 / 0.974 | 0.987 / 0.941 |
| AUPRC for "in need": need score / leaving risk | 0.972 / 0.937 | 0.941 / 0.791 |
| Failing against passing among stayers, AUROC | 0.988 / 0.959 | 0.983 / 0.903 |
| Calibration error of the need score | 0.004 | 0.004 |

These pooled figures must be read by checkpoint. At the examination checkpoint all marks of the semester are visible, and whether a student who stays has failed the semester can be computed from them. Table 4.18a separates the checkpoints and adds a single visible input, the share of units not passing, as a reference.

**Table 4.18a. Failing against passing among students who stay, by checkpoint (AUROC).**

| Checkpoint | Real: need score | Real: leaving risk | Real: one input | Simulated: need score | Simulated: leaving risk | Simulated: one input |
|---|---|---|---|---|---|---|
| After Seq1 | 0.982 | 0.948 | 0.967 | 0.973 | 0.879 | 0.959 |
| After Seq2 | 0.987 | 0.958 | 0.977 | 0.980 | 0.901 | 0.972 |
| After the examination | 0.995 | 0.975 | 0.995 | 0.995 | 0.930 | 1.000 |

After the examination the single input ranks failing students as well as the model does: at that point the need score reads off a result that is already determined, and describes the situation after results rather than giving an early warning. Its contribution lies at the earlier checkpoints, where in the real layer it is ahead of the single input by 0.01 to 0.02 and of the leaving risk by about 0.03, and by more in the simulated layer. In the real layer even these early values are raised by the generated continuous assessments (limitation 1).

**Table 4.19. Who the lists reach.**

| List | Raised | Listed | Failing stayers reached | Leavers reached | Listed students who pass |
|---|---|---|---|---|---|
| Real: risk flag only | at Seq1 | 10.0% | 33% | 79% | 1.6% |
| | by Seq2 | | 38% | 84% | 1.1% |
| | during the semester | 10.0% | 41% | 89% | 0.7% |
| Real: risk flag and watch list | at Seq1 | 18.9% | 81% | 98% | 10.7% |
| | by Seq2 | | 86% | 99% | 9.7% |
| | during the semester | 19.0% | 91% | 99% | 8.2% |
| Simulated: risk flag only | at Seq1 | 10.0% | 32% | 84% | 25% |
| | during the semester | 10.0% | 38% | 92% | 23% |
| Simulated: risk flag and watch list | at Seq1 | 15.5% | 74% | 95% | 24% |
| | by Seq2 | | 82% | 96% | 24% |
| | during the semester | 15.7% | 90% | 98% | 21% |

"Listed" is the share of students on a list at a checkpoint. The rows "at Seq1" are the early-warning figures. With the watch list the system reaches 81% of the failing students who stay already at the first assessment of the semester, against 33% with the risk flag alone, on a list about twice as long on which 11% of students turn out to pass. Over the whole semester the reach is 91%, but the last ten points are added at the examination checkpoint, when the result is in effect known. The gain over the earlier definitions is largest in later semesters, where failing and leaving come apart: a watch list defined by a leaving risk of at least 2% reached 56% of failing stayers in the simulated semesters, against 90%.

Failing students are reached about equally across groups (men against women +2.9 points [-1.1, +7.4]). Among students who pass, men appear on a list more often than women: 5.6% against 2.6% (+2.9 points [+1.6, +4.3]) in the real layer. This is the pattern of Section 4.4.2 again: more men have failing marks during a semester and pass in the end. The cost is an unneeded contact with an adviser, not a withheld one.

### 4.6.3 The anomaly flag

**Table 4.20. The anomaly flag.**

| | Real layer, semester 2 | Simulated layer |
|---|---|---|
| Rows with the flag on | 5.9% | 0.8% |
| Dropout this semester: anomaly flag / no flag / risk flag | 4.8% / 1.9% / 82.8% | 12.3% / 0.7% / 48.4% |
| Episodes | 252 | 115 |
| Became a risk flag | 0.8% | 13.0% [7.8, 19.4] |
| Recovered | 5.6% | 76.5% [68.2, 83.5] |
| Left without a risk flag | 5.2% | 8.7% |
| Still open when the data end | 88.5% | 1.7% |

Students with an anomaly flag leave 2.5 times as often as students without any flag in the real layer, far less often than students with the risk flag. The flag is a prompt to look at a student, not a second risk flag. With a single real semester in which it can occur, most episodes cannot resolve before the data end; its life cycle is visible only in the simulated semesters, where three quarters of episodes end in recovery. In the real layer the flag compares generated continuous assessments with a single earlier semester, so its rates there are affected by limitation 1 and should be read as indicative. The flag does not find failing students: 69% of its flags are on students who pass, because it marks a change against the student's own record and most failing students were failing before.

When a flag decays after recovery, the predicted risk falls by the same amount for men and women in the simulated layer (gap +0.04 logit [-1.67, +1.57]).

### 4.6.4 Routing

In the simulated semesters, 98.8% of the flagged rows of students who then left for unpaid fees were routed to financial aid, and 99.4% of those who left for academic reasons to the academic adviser. The cut-offs hardly matter (98.5% to 99.8% over the range tested), because the fee-related share of the risk is almost always near zero or near one. This cannot be checked in the real layer, which has neither dated fees nor a reason for leaving.

### 4.6.5 Sensitivity of the thresholds

Across the tested anomaly thresholds the number of episodes changes by a factor of about 3.5, while the conclusion holds at every setting: the flagged group leaves 2.1 to 2.7 times as often as unflagged students in the real layer. The routing shares change by at most one point.

## 4.7 Recourse

**Table 4.21. Counterfactuals for flagged students who are still flagged at the point of judgement.**

| | Real: next assessment | Real: rest of semester | Simulated: next assessment | Simulated: rest of semester |
|---|---|---|---|---|
| A counterfactual exists | 98.4% | 99.7% | 81.6% | 86.8% |
| Mean mark required | 11.3 | 10.5 | 12.7 | 12.1 |
| Gain over the previous assessment | +4.7 | +4.0 | +3.8 | +3.3 |
| Required gain at most 4 marks | 43.3% | 59.8% | 47.6% | 55.4% |

According to the model, almost every flagged student in the real layer could clear the flag, and what it takes is a pass-level performance: a mean of about 11 at the next assessment, or about 10.5 sustained over the rest of the semester. For the average flagged student this is a gain of 4 to 5 marks. The required gain is best read as a curve: a gain of at most 2, 3, 4, 5 or 6 marks is enough for 13%, 26%, 43%, 59% and 71% of flagged students. Acting on the whole remainder of the semester lowers the required mark, so an early flag leaves more room than a late one.

Whether a counterfactual exists and the mark it requires do not differ by gender (existence +1.2 points [-0.6, +3.2]; required gain within 4 marks -3.6 points [-8.5, +1.7]).

These are statements about the model. How often students achieve such gains within a semester is not reported for the real layer, because its within-semester marks are generated (Section 3.14). In the simulated layer, where the same caveat applies in full, 21.8% [19.6, 24.1] of flagged students have a counterfactual within the range of gains that flagged students make over one assessment, and 25.6% [22.8, 28.2] over the rest of the semester; this illustrates the method only.

## 4.8 Illustration: three students and the prototype

Three simulated students illustrate how the signals and explanations behave over time (Figures 4.7 to 4.9).

**A one-term setback.** In semester 3 this student's marks fall sharply against their own record. The risk of leaving stays low (0.009), so no risk flag is raised, but the anomaly flag is, and the explanation names the deviation from the own baseline and the fall against the cumulative average as the main reasons. By semester 4 the marks have returned, the flag has decayed, and the student is never flagged again.

![Figure 4.7. A one-term setback.](results/figures/case_one_term_setback.png)

**Chronic failure.** In semester 3 this student's risk of leaving is low (0.003), but the need score rises from 0.65 to 0.96: the student is on the watch list and routed to the academic adviser. From semester 4 the student is in the top 10% and carries the risk flag in every remaining checkpoint. The main reasons are the share of units not passing and the number of outstanding failed units. This is the type of student the risk flag alone would have reached a semester later.

![Figure 4.8. Chronic failure.](results/figures/case_chronic_failure.png)

**Fee-driven risk.** This student's academic risk is close to zero throughout. In semester 3 an unpaid balance raises the fee-related risk to 0.27 by the examination; the student is on the watch list and routed to financial aid. In semester 4 the fee-related risk falls back to zero; it returns in semester 5 and reaches 0.99 in semester 6. The main reasons are the unpaid share of fees and the days overdue; the non-academic part dominates the breakdown.

![Figure 4.9. Fee-driven risk.](results/figures/case_fee_driven_risk.png)

The prototype presents these elements to an adviser: a ranked cohort with the three signals and the route, and for each student the risk over time, the breakdown of the prediction and its main reasons (Figures 4.10 and 4.11).

![Figure 4.10. Cohort view of the prototype (simulated data).](results/screenshots/01_cohort.png)

![Figure 4.11. Student view of the prototype (simulated data).](results/screenshots/02_student_highest_risk.png)

To test the path an institution would use, the held-out students were exported as files cut off at a checkpoint, without outcomes or audit attributes, and scored through the upload page with the saved models. For the real-layer export (semester 2 after Seq1; 802 students scored, 86 dropouts) the AUROC was 0.985 and the AUPRC 0.878, matching the held-out test at that checkpoint, and the mean predicted risk was 10.9% against 10.7% observed. The flag threshold learned on the development students flagged 11.4% of these students, so a threshold carried over to another cohort flags roughly, not exactly, a tenth. Thirty-nine students without any course-unit rows could not be scored.

## 4.9 Reproducibility

Running the complete pipeline in one go on the saved models reproduced every numeric result file exactly. Retraining the six main models from scratch (150 fits) gave bit-identical weights and predictions for the four real-layer models. For the two simulated-layer models, the seed-averaged predictions differed by at most 0.000002 and the summary metrics were unchanged to at least seven decimal places.

## 4.10 Summary of findings

1. **Form of the model.** A strong penalty on the residual together with current-term features in the additive part gives complete explanations at higher accuracy than the searched setting. The sequence encoder contributes nothing even when it is free to.
2. **Accuracy.** After the first-semester examination STRIDE identifies students who leave that semester with an AUROC of 0.963 in cross-validation and 0.965 on held-out students, and predicts the final outcome with an AUROC of 0.930 (0.917 without the undated fee indicators). In cross-validation it is level with logistic regression, slightly behind CatBoost on leaving this semester and ahead of it on the two-semester and final-outcome labels, and ahead of the explainable boosting machine; on held-out students the four models are indistinguishable at the headline checkpoint. One mark-based input alone reaches 0.94 and 0.90.
3. **Progression.** The earlier record improves predictions modestly, early in a semester and for the longer horizon. It also takes over a growing share of the explanation from semester 2.
4. **Fairness.** For the system's flag, no group is missed more often; men are ranked less well in semester 1 because failing men more often stay, not because the model treats them differently. For the eventual outcome, women who drop out are missed more often. Entry attributes proxy the audit attributes but raise group risk only on the longer horizon.
5. **Explanations.** They are complete for every prediction, faithful under deletion of the named events, stable within a semester, and should be shown as an average over seeds.
6. **Decision support.** The top-10% flag falls almost only on students in need but reaches 41% of failing students who stay (33% at the first assessment). A second score and watch list reach 81% at the first assessment and 91% by the end of the semester, on a list twice as long with about one student in ten who passes, among them more men than women. After the examination the second score only restates a result that the visible marks already determine.
7. **Recourse.** According to the model, only a pass-level performance clears a flag, which is a gain of 4 to 5 marks for the average flagged student.

---

# Chapter 5. Discussion and conclusion

## 5.1 Answers to the research questions

### 5.1.1 Can a fully explainable additive model match the alternatives?

Yes, on this data. After the first-semester examination STRIDE identifies students who leave that semester with an AUROC of 0.963 in cross-validation and 0.965 on held-out students, and predicts the final outcome with an AUROC of 0.930. It is level with logistic regression throughout and ahead of the explainable boosting machine. Against gradient-boosted trees the picture is mixed: in cross-validation CatBoost is slightly ahead in ranking and clearly ahead in precision on the label "leaves this semester", the difference is not confirmed on held-out students, and STRIDE is ahead on the two longer horizons. No model is clearly best.

The price of an exact explanation was therefore small, and it was not paid by restricting the model to linear effects: STRIDE has non-linear shape functions and separate risks per cause, and it is the best-calibrated of the four models in most comparisons. This should not be over-read. One mark-based input alone reaches an AUROC of 0.94 for leaving and 0.90 for the final outcome. On a task that is largely decided by first-semester marks, a flexible model has little room to pull ahead of a simple one, and the result says less about additive models in general than about this task.

### 5.1.2 Does sequence modelling add to progression features?

No. In the final model the transformer cannot influence the prediction, and when it was allowed to, it improved ranking by at most 0.0005 in AUROC. The model does use the student's history, but through hand-built features: cumulative results, persistence of failure, recovery after setbacks, momentum and deviation from the student's own baseline. These features earn a modest place. In the one real semester with a history they improve precision right after the first assessment and no longer by the examination; they matter more for the longer horizon; and from the second semester they take over a growing share of the explanation.

The first setting of the model is instructive. There the encoder appeared to contribute, but only because the additive part lacked the current-semester summaries, and the encoder was standing in for them. An unexplained component that seems useful may be compensating for a gap in the explained part. Closing the gap produced a model that was both more accurate and fully explained.

The negative result has limits. The real data contain at most one earlier semester, the simulated trajectories may lack the order effects a sequence model could exploit, and one architecture was tried with a small search.

### 5.1.3 Is the system fair, and does the answer depend on the horizon?

It depends on the horizon, and this is the main fairness finding.

For the flag the system raises, on leaving in the current semester, no group is missed more often and warnings are equally early. Men are ranked less well at the end of the first semester, and the decomposition shows why: at the same marks men and women receive the same risk, but a failing first semester is followed by leaving for 43% of women and 24% of men. The gap lies in the outcome. Its cost falls on advisers as more false alarms on men, not on students as withheld support.

For the eventual outcome the under-detected group is women. Women who drop out are missed more often than men, by about eight points, because more of them had passing marks in the first semester. A model based on early performance sees less warning for them. On the two-semester label the entry attributes also raise the predicted risk of men and of non-single students, which the model does not do for the current-semester flag.

Two lessons follow. A fairness audit must name the label it audits; the sentence "missed dropouts do not differ by gender" is true for one horizon here and false for another. And a gap in a ranking metric needs decomposing before it is attributed to the model: here the same number arose from a difference in what students do after failing.

### 5.1.4 Does a risk flag reach the students who need support?

Only partly, and the limit is capacity, not ranking. Almost every student under the top-10% flag either leaves or fails the semester. But students in need are a fifth of a cohort, and the model places leavers first, so at the first assessment the flag reaches a third of the failing students who stay. A second score trained on "leaves or fails", with a watch list for students more likely than not to be in need, raises this to 81% at the first assessment on a list about twice as long, on which roughly one student in ten turns out to pass.

Two qualifications apply. After the examination the second score only restates a result that the visible marks already determine, so its value lies in the early checkpoints. And in the real semesters those early checkpoints are more informative than they would be in practice, because the assessment marks are generated from the final results.

## 5.2 Implications for an institution

- **Decide capacity before choosing a model.** With a tenth of students flagged, most failing students who stay are not reached however good the ranking. The choice between a short list of likely leavers and a longer list of students in need is a decision about advising capacity, and it matters more than the choice between the four models compared here.
- **State the horizon of every score.** A score for leaving this semester and a score for eventual dropout rank students differently and have different fairness properties. The short-horizon score is a poor predictor of the final outcome, and the long-horizon score draws more on entry attributes. A system should show which one a flag rests on, and show the share of risk that comes from entry attributes next to any long-horizon score.
- **Start support at the first flag.** According to the model, clearing a flag takes a pass-level performance, a gain of four to five marks for the average flagged student, and acting over the whole remainder of a semester requires less than acting on one assessment. Marks alone are unlikely to reverse a flag late in a semester.
- **Route by cause.** In simulation, the fee-related share of the risk separated students who later left for unpaid fees from those who left for academic reasons almost perfectly, which supports sending the former to financial aid. This could not be tested on real data.
- **Show averaged explanations.** Two training runs agree on about half of the five main reasons for an average student. The explanation shown to an adviser should be the average over runs.
- **Keep disciplinary data out of decisions about support.** A biased disciplinary record was detectable in the inputs and had little effect on this model, but the safeguard should be a rule, not a property of one model.

## 5.3 Limitations

The limitations are set out in Section 3.14. Four of them bound the conclusions most.

1. **Assessment marks within the real semesters are generated.** Early-checkpoint accuracy, detection delay, the early reach of the watch list, the anomaly flag and recourse feasibility are all affected. The thesis shows that the method works at assessment level; it cannot show how early a real warning would come.
2. **The time of leaving is inferred.** The final-outcome analysis avoids the inference but has no held-out test and excludes students still enrolled.
3. **Four of six semesters are simulated.** Everything concerning fees, discipline, routing and long histories is a demonstration.
4. **One institution, one cohort, no intervention.** Nothing here shows that the system would transfer, or that acting on its warnings helps students.

## 5.4 Future work

- **Data with real assessment dates and several real semesters.** This is the precondition for measuring how early a warning can come, for testing sequence models fairly, and for evaluating recourse against what students actually achieve.
- **Another institution or intake.** A test on students from a different year or institution would show whether the model and its thresholds transfer.
- **Completing the second score.** The need score needs an explanation breakdown, a held-out test and its own routing rule.
- **The under-detection of women on the long horizon.** Signals other than first-semester marks, such as engagement or changes in enrolment, may identify students who leave despite passing.
- **A study with advisers.** Whether advisers understand the breakdown, trust it appropriately and act differently because of it is an empirical question this thesis does not address.
- **An intervention study.** The value of a warning lies in what follows it; only a study of support offered after a flag can measure that.

## 5.5 Conclusion

This thesis set out to build an early-warning system for student dropout that an adviser can understand and an institution can audit. The resulting model predicts as well as the alternatives tested and explains every prediction exactly. Building it showed that a sequence model was unnecessary once the student's progression was described by explicit features, and that an unexplained component can hide a gap in the explained part.

Auditing it showed that fairness is not one property of a model: the same system missed no group more often on a short horizon and missed women more often on a long one, and a ranking gap for men turned out to describe what students do after failing, not how the model scores them. Evaluating it against need rather than departure showed that the binding constraint on an early-warning system is how many students an institution can support, and that a second tier of warning reaches most of the failing students a single flag leaves out.

The data limit how far these results travel. They establish a method, with its safeguards and its audit, that is ready to be tested where it matters: on real assessment records, at another institution, and with the advisers and students it is meant to serve.

---

## References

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

---

## Appendix A. Source of each figure in the abstract

| Statement | Value | Source |
|---|---|---|
| Students | 4,424 | `STRIDE_AS_BUILT.md` section 2 |
| Leaving this semester, semester-1 exam, cross-validated | AUROC 0.963 [0.949, 0.974] | `results/thesis/model_comparison_real.csv` |
| Same, held-out students | AUROC 0.965 [0.950, 0.978] | `results/accuracy_holdout_real.csv` |
| Final outcome, semester-1 exam, cross-validated | AUROC 0.930 [0.919, 0.940]; 0.917 [0.906, 0.927] without fee flags | `results/thesis/final_outcome_real.csv` |
| Against the other models | section 8.3 and 8.7 of the summary | `results/thesis/model_scoreboard.csv`, `results/final_outcome_differences.csv` |
| Named events against random ones | 3.6 times | `results/explanation_faithfulness.csv` |
| Encoder adds nothing | at most +0.0005 AUROC | `results/encoder_value.csv` |
| Earlier record | +0.023 AUPRC after Seq1 in semester 2, none by the exam | `results/progression_value.csv` |
| Men ranked less well, semester 1 | AUROC gap -0.042 [-0.076, -0.012]; -0.005 after adjusting for marks | `results/gender_gap_semester1.csv` |
| Women missed more often, final outcome | 25.6% against 17.8%; gap -7.9 points [-12.4, -3.1] | `results/thesis/final_outcome_gender_real.csv` |
| Top-10% flag against need | 99% in need; failing stayers reached: 33% at Seq1, 41% in the semester | `results/thesis/flags_against_need_real.csv`, `results/need_score_watch.csv` |
| With the watch list | 81% reached at Seq1 (91% in the semester); 18.9% listed; 11% of listed students pass | `results/need_score_watch.csv` |
| Pass-level performance clears a flag | mean of about 10 to 11 out of 20 | `results/recourse_cases.csv` |

### Notes on wording

- Gradient boosting: in cross-validation CatBoost is slightly ahead on leaving this semester (AUROC 0.969 against 0.963; AUPRC -0.116 [-0.182, -0.058]); on held-out students the difference disappears; STRIDE is ahead on the two-semester and final-outcome labels.
- The watch-list figures are those at the first assessment. The 91% over the whole semester includes the examination checkpoint, where the result is computable from visible marks.
- Left out to stay under 300 words (all in Chapter 4): the 3.6-times faithfulness figure, the 0.917 without fee indicators, and that passing men are listed more often than passing women.
- The final-outcome result has no held-out test (the held-out students had already been used once) and leaves out the 794 students still enrolled at the end of the data.
- No feasibility rate for recourse is given: within-semester marks in the real semesters are generated, so how often students make the needed gain is not evidence.
