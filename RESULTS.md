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
