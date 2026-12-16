"""T25 one command that regenerates every result:  make all  (Windows: .\\make.ps1 all).

    python -m stride.pipeline                    run every step in order
    python -m stride.pipeline --list             show the steps without running them
    python -m stride.pipeline --from accuracy    start at a step (earlier outputs must exist)
    python -m stride.pipeline --only thesis      run one step
    python -m stride.pipeline --experiments      also run the two side experiments (see below)

Each step is `python -m <module> <args>` and writes to results/ (models and other large files
to artifacts/). Training steps skip fits that are already on disk, so an interrupted run can be
started again with the same command. Delete artifacts/ to retrain from scratch.

Not part of the pipeline
  - the semi-synthetic data itself (data/stride_real/, made by simulate_semi.py with seed 7);
  - the hyperparameter search: its outcome is kept in configs/stride_best_{real,semi}.yaml
    (`python -m stride.models.train search` repeats it);
  - results/l2_tuned/: the archived results of the first STRIDE setting, kept for comparison;
  - the final test on the 20% holdout students (stride.eval.holdout): done once, it refuses to run again.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

# (name, task, module, arguments, rough duration on a 4-core laptop without a GPU)
STEPS = [
    ("checkpoints", "T3", "stride.data.checkpoints", [], "1 min"),
    ("features", "T5", "stride.features.build", [], "2 min"),
    ("tokens", "T6", "stride.features.tokens", [], "2 min"),
    ("baselines", "T7", "stride.models.baselines", [], "40 min"),
    ("encoder", "T8", "stride.models.encoder", [], "5 min"),
    ("stride", "T10", "stride.models.train", ["cv"], "1 h 45 min"),
    ("sensitivity", "T12", "stride.eval.accuracy", ["sensitivity"], "3 h"),
    ("accuracy", "T12", "stride.eval.accuracy", ["evaluate"], "15 min"),
    ("ablations", "T11", "stride.models.ablations", ["run"], "7 h 40 min"),
    ("fairness_groups", "T13", "stride.fairness.groups", [], "55 min"),
    ("detection_delay", "T14", "stride.fairness.delay", [], "3 min"),
    ("disadvantage", "T15", "stride.fairness.disadvantage", [], "2 min"),
    ("proxy", "T16", "stride.fairness.proxy", [], "15 min"),
    ("discipline_bias", "T17", "stride.fairness.discipline_bias", ["all"], "45 min"),
    ("breakdown", "T18", "stride.explain.breakdown", ["all"], "2 min"),
    ("checks", "T19", "stride.explain.checks", ["all"], "10 min"),
    ("disparity", "T20", "stride.explain.disparity", [], "1 min"),
    ("flags", "T21", "stride.explain.flags", [], "1 min"),
    ("recourse", "T22", "stride.explain.recourse", [], "12 min"),
    ("gender_gap", "T13 follow-up", "stride.fairness.gender_gap", [], "1 min"),
    ("need", "T14 revisited", "stride.fairness.need", [], "1 min"),
    ("need_score", "second score", "stride.models.need_score", ["all"], "1 h 15 min"),
    ("final_outcome", "rule-free label", "stride.models.final_outcome", ["all"], "45 min"),
    ("design_sensitivity", "T21-T23", "stride.explain.sensitivity", [], "1 min"),
    ("thesis", "T24", "stride.eval.thesis", [], "1 min"),
    ("model_card", "T24", "stride.eval.model_card", ["all"], "2 min"),
    ("unseen_uploads", "T23", "stride.app.unseen", ["all"], "1 min"),
]
# The experiments behind the two adopted settings; they train with the EARLIER settings on purpose.
EXPERIMENTS = [
    ("residual_penalty", "T18 follow-up", "stride.explain.residual_penalty", ["all"], "1 h 30 min"),
    ("head_extensions", "head extensions", "stride.models.extensions", ["all"], "1 h"),
    ("encoder_value", "refinement", "stride.models.encoder_value", ["all"], "2 h"),
    ("progression", "refinement", "stride.models.progression", ["all"], "1 h 40 min"),
]


def selected(steps: list, start: str | None, only: str | None) -> list:
    names = [s[0] for s in steps]
    for name in (start, only):
        if name is not None and name not in names:
            raise SystemExit(f"unknown step '{name}'; steps: {', '.join(names)}")
    if only:
        return [s for s in steps if s[0] == only]
    return steps[names.index(start):] if start else steps


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate every result of the project.")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--from", dest="start")
    parser.add_argument("--only")
    parser.add_argument("--experiments", action="store_true")
    args = parser.parse_args()
    steps = selected(STEPS + (EXPERIMENTS if args.experiments else []), args.start, args.only)
    if args.list:
        for name, task, module, extra, duration in steps:
            print(f"{name:17s} {task:16s} python -m {module} {' '.join(extra):12s} about {duration}")
        return
    for name, task, module, extra, _ in steps:
        print(time.strftime("%m-%d %H:%M:%S"), "START", name, f"({task})", flush=True)
        code = subprocess.call([sys.executable, "-m", module, *extra])
        if code:
            print(time.strftime("%m-%d %H:%M:%S"), "FAILED", name, code, flush=True)
            raise SystemExit(code)
        print(time.strftime("%m-%d %H:%M:%S"), "DONE", name, flush=True)


if __name__ == "__main__":
    main()
