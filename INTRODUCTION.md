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
