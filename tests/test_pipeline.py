"""T25: the one-command pipeline lists runnable steps in a workable order."""
import importlib
import subprocess
import sys

import pytest

from stride import pipeline as P

ALL = P.STEPS + P.EXPERIMENTS


def test_every_step_is_a_runnable_module():
    names = [s[0] for s in ALL]
    assert len(names) == len(set(names))
    for name, _, module, extra, _ in ALL:
        assert callable(getattr(importlib.import_module(module), "main")), name
        assert all(isinstance(a, str) for a in extra)


def test_order_respects_what_each_step_reads():
    at = {s[0]: i for i, s in enumerate(P.STEPS)}
    needs = {"stride": ["tokens", "features"], "sensitivity": ["stride", "baselines"], "accuracy": ["sensitivity"],
             "ablations": ["stride"], "fairness_groups": ["accuracy"], "detection_delay": ["accuracy"], "disadvantage": ["accuracy"],
             "proxy": ["ablations"], "discipline_bias": ["stride", "baselines"], "breakdown": ["stride"], "checks": ["breakdown"],
             "disparity": ["breakdown"], "flags": ["stride"], "recourse": ["flags"], "thesis": ["recourse", "ablations", "fairness_groups",
                                                                                               "detection_delay", "disadvantage"]}
    for step, before in needs.items():
        assert all(at[b] < at[step] for b in before), step
    assert P.STEPS[-1][0] == "thesis"


def test_selection_and_listing():
    assert [s[0] for s in P.selected(P.STEPS, "recourse", None)] == ["recourse", "thesis"]
    assert [s[0] for s in P.selected(P.STEPS, None, "flags")] == ["flags"]
    with pytest.raises(SystemExit):
        P.selected(P.STEPS, "nothing", None)
    out = subprocess.run([sys.executable, "-m", "stride.pipeline", "--list"], capture_output=True, text=True, check=True).stdout
    assert out.count("python -m stride.") == len(P.STEPS) and "search" not in out      # the search is not rerun
