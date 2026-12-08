"""Upload sets that mimic an institution's export, for testing the trained models without retraining.

    python -m stride.app.unseen make     write the upload sets and their answer keys
    python -m stride.app.unseen check    score them as the upload page does and compare with the key
    python -m stride.app.unseen all

Students. The 885 holdout students: real students that no saved model was trained on (the app
scores with the cross-validation models, which saw development students only). The holdout was
used once for the final test (stride.eval.holdout); here it only supplies unseen inputs. Nothing
is trained or tuned.

What an upload set contains (configs/app.yaml: unseen.sets), as of one checkpoint:
  - new anonymous student ids (U0001, ...), in shuffled order;
  - every earlier semester in full; the current semester only up to the checkpoint: later
    assessment marks, the final mark and later events are left out; no later semester;
  - no outcomes and no audit attributes (hard rule 2).
The answer key (old id, what happened) is written OUTSIDE the upload folder, to
artifacts/unseen_key/, and is not something an institution would upload.

Outputs
  demo_uploads/<set>/*.csv              the files to drop into "Score uploaded students"
  artifacts/unseen_key/<set>.csv        the answer key
  results/unseen_upload_check.csv       accuracy of the scores against the key
  results/unseen_upload_scores.csv      the scores themselves (anonymous ids)
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from stride import ROOT, RESULTS_DIR
from stride.app import dss as D
from stride.app import scoring as S
from stride.data import loaders as L
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.eval import metrics as M
from stride.features.visibility import ASSESSMENT_DAYS
from stride.models.baselines import modelling_table

log = logging.getLogger(__name__)
UPLOADS, KEYS = ROOT / "demo_uploads", ROOT / "artifacts" / "unseen_key"
LATER = {"seq1": ["seq2", "exam"], "seq2": ["exam"], "exam": []}      # assessments not yet held at a checkpoint
END_OF_TERM = ["final_mark", "passed", "exam_sittings"]


def build_set(ds, table: pd.DataFrame, sem: int, checkpoint: str, seed: int) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """(upload tables, answer key) for the holdout students enrolled in `sem`, as of `checkpoint`."""
    day = ASSESSMENT_DAYS[checkpoint]
    rows = table[(table["fold"] == HOLDOUT_FOLD) & (table["sem_in_programme"] == sem) & (table["checkpoint"] == checkpoint)]
    old = np.random.default_rng(seed).permutation(np.sort(rows["student_id"].astype(str).unique()))
    new_id = {s: f"U{i + 1:04d}" for i, s in enumerate(old)}

    def take(t: pd.DataFrame) -> pd.DataFrame:
        t = t[t["student_id"].astype(str).isin(new_id)].copy()
        t["student_id"] = t["student_id"].astype(str).map(new_id)
        return t.sort_values("student_id", kind="stable").reset_index(drop=True)

    en = take(ds.enrolments[ds.enrolments["sem_in_programme"] <= sem]).drop(columns=["layer", "absent_all"])
    current = en["sem_in_programme"] == sem
    en["final_mark"], en["passed"], en["exam_sittings"] = (en[c].astype("float64") for c in END_OF_TERM)
    en.loc[current, LATER[checkpoint] + END_OF_TERM] = np.nan        # not known yet on the checkpoint day
    tables = {"students": take(ds.students).drop(columns="curricular_missing"), "enrolments": en,
              "terms": take(ds.terms[ds.terms["sem_in_programme"] < sem])[S.REQUIRED["terms"]]}
    for name in L.EVENT_TABLES:
        t = getattr(ds, name)
        date = "due_day" if name == "fees" else "day"
        tables[name] = take(t[(t["sem_in_programme"] < sem) | ((t["sem_in_programme"] == sem) & (t[date] <= day))])
    key = rows[["student_id", "y_dropout", "y_dropout_h"]].copy()
    key.insert(0, "upload_id", key["student_id"].astype(str).map(new_id))
    return tables, key.rename(columns={"student_id": "project_id"}).sort_values("upload_id").reset_index(drop=True)


def make(cfg: dict) -> None:
    ds = L.load_dataset()
    table = modelling_table(ds)
    KEYS.mkdir(parents=True, exist_ok=True)
    for s in cfg["sets"]:
        tables, key = build_set(ds, table, s["sem"], s["checkpoint"], cfg["seed"])
        folder = UPLOADS / s["name"]
        folder.mkdir(parents=True, exist_ok=True)
        for name, t in tables.items():
            if len(t):
                t.to_csv(folder / f"{name}.csv", index=False)
        key.to_csv(KEYS / f"{s['name']}.csv", index=False)
        log.info("%s: %d students, files %s", s["name"], len(key), [n for n, t in tables.items() if len(t)])


def score_folder(folder, sem: int, checkpoint: str) -> pd.DataFrame:
    """Score the CSV files of a folder exactly as the upload page does (read, validate, convert, score)."""
    files = {p.name: p.read_bytes() for p in sorted(folder.glob("*.csv"))}
    tables, messages = S.read_upload(files)
    problems = [m for m in messages if m.level == "error"] + [m for m in S.validate(tables) if m.level == "error"]
    if problems:
        raise ValueError("; ".join(f"{m.table}: {m.text}" for m in problems))
    return S.score(S.to_dataset(tables), sem, checkpoint)


def check(cfg: dict) -> pd.DataFrame:
    rows, scores = [], []
    for s in cfg["sets"]:
        scored = score_folder(UPLOADS / s["name"], s["sem"], s["checkpoint"])
        both = scored.merge(pd.read_csv(KEYS / f"{s['name']}.csv"), left_on="student_id", right_on="upload_id", validate="one_to_one")
        assert len(both) == len(scored)
        layer = "real" if s["sem"] in L.REAL_SEMESTERS else "semi"
        for label, risk in (("y_dropout", "risk_this_semester"), ("y_dropout_h", "risk_two_semesters")):
            known = both[both[label].notna() & both[risk].notna()]
            if known.empty or known[label].nunique() < 2:
                continue
            y, p = known[label].to_numpy(dtype=int), known[risk].to_numpy()
            group = np.zeros(len(y), dtype=int)
            rows.append(dict(set=s["name"], layer=layer, sem_in_programme=s["sem"], checkpoint=s["checkpoint"], label=label,
                             model=scored["model"].iloc[0], students=len(y), events=int(y.sum()), auroc=M.auroc(y, p), auprc=M.auprc(y, p),
                             recall_top10=M.recall_at_capacity(y, p, group, 0.10), recall_top20=M.recall_at_capacity(y, p, group, 0.20),
                             not_scored=scored.attrs["not_scored"], mean_risk=p.mean(), observed_rate=y.mean(),
                             flagged_by_project_threshold=(known["flag"] == "top 10%").mean() if label == "y_dropout" else np.nan))
        scores.append(scored.drop(columns="trained_on").assign(set=s["name"]))
        log.info("%s scored: %d students; %d without course-unit rows this semester were not scored", s["name"], len(scored),
                 scored.attrs["not_scored"])
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS_DIR / "unseen_upload_check.csv", index=False)
    pd.concat(scores, ignore_index=True).round(5).to_csv(RESULTS_DIR / "unseen_upload_scores.csv", index=False)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["make", "check", "all"])
    step = parser.parse_args().step
    cfg = D.load_config()["unseen"]
    if step in ("make", "all"):
        make(cfg)
    if step in ("check", "all"):
        pd.set_option("display.width", 220)
        log.info("\n%s", check(cfg).to_string(index=False))


if __name__ == "__main__":
    main()
