# Abstract

Early-warning systems for student dropout are usually judged on accuracy alone, yet advisers must understand a warning and institutions must show that it treats groups fairly. This thesis develops and audits STRIDE, a decision-support system that estimates, after each assessment in each semester, the risk that a student leaves. STRIDE is an additive discrete-time competing-risks hazard model over entry attributes, progression features built from the cumulative record, and attention-weighted events of the current semester, so that every prediction is exactly the sum of named contributions. It is evaluated on 4,424 students of a Portuguese polytechnic (Realinho et al., 2022): two real semesters, and four further semesters simulated to end in each student's real outcome and reported separately as a method demonstration.

After the first-semester exam, STRIDE identifies students who leave at the end of that semester with an AUROC of 0.963 in cross-validation and 0.965 on held-out students tested once. Because the semester of leaving is inferred in this dataset, the real final outcome (dropout against graduation) was also predicted from the same checkpoint: AUROC 0.930 in cross-validation, and 0.917 without two fee indicators of unknown date. In both tasks STRIDE matches logistic regression, matches or exceeds gradient boosting, and exceeds an explainable boosting machine, while giving a complete explanation for every prediction; the events it names move a prediction 3.6 times more than random ones. A transformer encoder over the semester sequence added nothing, and the earlier record improved predictions only modestly, mainly early in a semester.

The fairness audit showed that its conclusions depend on the horizon. For leaving in the current semester, men were ranked less accurately after the first semester; the gap arose from the outcome rather than the model, since at equal marks both genders received the same risk but failing men stayed enrolled far more often than failing women, and missed dropouts and detection delay did not differ by gender. For the final outcome, women who dropped out were missed more often than men (26% against 18%), because more of them had passing marks in the first semester. Judged against need, 99% of students under the top-10% flag either left or failed the semester, but the flag reached only 41% of failing students who stayed. A second score and watch list raised this to 91%, with 8% of listed students needing no support and passing men listed about twice as often as passing women. Counterfactual analysis showed that only a pass-level performance clears a flag. A prototype demonstrates the system on simulated data.

---

## Where each figure comes from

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
| Top-10% flag against need | 99% in need; 41% of failing stayers reached | `results/thesis/flags_against_need_real.csv` |
| With the watch list | 91% reached; 8% of listed students fine | `results/need_score_watch.csv` |
| Passing men listed more often | 5.6% against 2.6% | `results/need_score_gaps.csv` |
| Pass-level performance clears a flag | mean of about 10 to 11 out of 20 | `results/recourse_cases.csv` |

## Wording notes

- "Matches or exceeds gradient boosting": level with CatBoost on leaving this semester (its cross-validated lead in AUPRC was not confirmed on held-out students), ahead of it on the final outcome and on the two-semester horizon.
- The final-outcome result has no held-out test (the held-out students had already been used once) and leaves out the 794 students still enrolled at the end of the data.
- No feasibility rate for recourse is given: within-semester marks in the real semesters are generated, so how often students make the needed gain is not evidence.
