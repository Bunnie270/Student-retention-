# Abstract

Early-warning systems for student dropout are usually judged on accuracy alone, yet advisers must understand a warning and institutions must show that it treats groups fairly. This thesis develops and audits STRIDE, a decision-support system that estimates, after each assessment of each semester, the risk that a student leaves. STRIDE is an additive discrete-time competing-risks hazard model over entry attributes, progression features and current-semester events, so every prediction is exactly the sum of named contributions. It is evaluated on 4,424 students of a Portuguese polytechnic (Realinho et al., 2022): two real semesters, and four simulated semesters reported separately as a demonstration.

After the first-semester exam, STRIDE identifies students who leave that semester with an AUROC of 0.963 in cross-validation and 0.965 on held-out students, and predicts the final outcome (dropout or graduation) with an AUROC of 0.930. It matches logistic regression and exceeds an explainable boosting machine; it matches gradient boosting on held-out students and exceeds it on longer horizons. Every prediction has a complete explanation. A transformer encoder added nothing, and the earlier record helped only modestly.

Fairness depended on the horizon. For leaving this semester no group was missed more often; men were ranked less accurately after the first semester because failing men more often stayed enrolled, not because the model scored them differently. For the final outcome, women who dropped out were missed more often than men (26% against 18%). Judged against need, 99% of students under the top-10% flag left or failed the semester, but at the first assessment the flag reached only 33% of failing students who stayed. A second score and watch list raised this to 81%, on a list twice as long. According to the model, only a pass-level performance clears a flag. A prototype demonstrates the system on simulated data.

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
| Top-10% flag against need | 99% in need; failing stayers reached: 33% at Seq1, 41% in the semester | `results/thesis/flags_against_need_real.csv`, `results/need_score_watch.csv` |
| With the watch list | 81% reached at Seq1 (91% in the semester); 18.9% listed; 11% of listed students pass | `results/need_score_watch.csv` |
| Pass-level performance clears a flag | mean of about 10 to 11 out of 20 | `results/recourse_cases.csv` |

## Wording notes

- Gradient boosting: in cross-validation CatBoost is slightly ahead on leaving this semester (AUROC 0.969 against 0.963; AUPRC -0.116 [-0.182, -0.058]); on held-out students the difference disappears; STRIDE is ahead on the two-semester and final-outcome labels.
- The watch-list figures are those at the first assessment. The 91% over the whole semester includes the examination checkpoint, where the result is computable from visible marks.
- Left out to stay under 300 words (all in Chapter 4): the 3.6-times faithfulness figure, the 0.917 without fee indicators, and that passing men are listed more often than passing women.
- The final-outcome result has no held-out test (the held-out students had already been used once) and leaves out the 794 students still enrolled at the end of the data.
- No feasibility rate for recourse is given: within-semester marks in the real semesters are generated, so how often students make the needed gain is not evidence.
