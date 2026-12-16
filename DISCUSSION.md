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
