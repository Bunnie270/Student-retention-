"""T6 per-term event tokens for STRIDE.

A token is a triplet (time, type, value), plus the unit slot it belongs to:
  time   day within the semester on which the event becomes visible (1-135)
  type   one of TOKEN_TYPES (0 = padding)
  value  mark / 20; payment / fee due that semester; 1 for flags
  unit   1-based slot of the course unit within its term (0 for non-unit events), so that
         a unit's Seq1, Seq2, Exam and final-mark tokens can be linked

Tokens per student-term
  assessment marks   seq1 (day 45), seq2 (day 90), exam (day 120); "expected but absent" has its own type
  final mark         day 135 (results day)
  fees               fee due (day 30), payments by source (dated)
  sanctions          minor / major (dated)
  admin events       late registration, late scholarship, academic warning (day 135)
Plus one cumulative-state vector per term: the student's record at the START of that term
(T5 cumulative and pass-mark-persistence features, and the units enrolled that term), with a
missing-value flag for each entry.

No leakage (hard rule 1): the store holds each term in full; `TokenDataset` exposes, for a
checkpoint on day d of semester k, every token of terms < k and only the tokens of term k with
time <= d. Terms > k are never indexed. Masked positions are zeroed.

Run as a script to write results/token_store.npz and results/token_summary.csv:
    python -m stride.features.tokens
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import yaml

from stride import CONFIGS_DIR, RESULTS_DIR
from stride.data.checkpoints import build_checkpoint_index
from stride.data.loaders import FEES_DUE_DAY, RESULTS_DAY, Dataset, load_dataset
from stride.features.build import build_features
from stride.features.visibility import ASSESSMENT_DAYS, KEY_COLUMNS

log = logging.getLogger(__name__)
TERM = ["student_id", "sem_in_programme"]
TOKEN_TYPES = ["pad", "seq1_mark", "seq2_mark", "exam_mark", "seq1_absent", "seq2_absent",
               "exam_absent", "final_mark", "fee_due", "payment_self", "payment_scholarship",
               "sanction_minor", "sanction_major", "late_registration", "scholarship_late",
               "academic_warning"]
TYPE_ID = {name: i for i, name in enumerate(TOKEN_TYPES)}
# cumulative-state entries and the divisor that brings each to roughly unit scale
STATE_SCALE = {"cum_cgpa": 20.0, "cum_credits_earned": 10.0, "cum_progress_ratio": 1.0,
               "cum_outstanding_failed_units": 10.0, "cum_resits_attempted": 10.0,
               "cum_units_credited": 10.0, "pm_consecutive_failed_terms": 1.0,
               "pm_failed_terms_total": 1.0, "pm_repeated_unit_fails": 1.0,
               "pm_max_fails_same_unit": 1.0, "cur_units": 10.0, "cur_retake_units": 10.0}
STATE_NAMES = list(STATE_SCALE) + [f"{n}_missing" for n in STATE_SCALE]


def load_config(path=CONFIGS_DIR / "tokens.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class TokenStore:
    """Every needed student-term in full: row r of each array is one (student, semester)."""
    terms: pd.DataFrame      # student_id, sem_in_programme, n_tokens; row order = array order
    type: np.ndarray         # [R, L] int16
    time: np.ndarray         # [R, L] int16, day within the semester
    value: np.ndarray        # [R, L] float32
    unit: np.ndarray         # [R, L] int16
    state: np.ndarray        # [R, C] float32, see STATE_NAMES


def _tokens_long(ds: Dataset, needed: pd.DataFrame) -> pd.DataFrame:
    """All tokens of the needed student-terms: student_id, sem_in_programme, time, type, value, unit."""
    en = ds.enrolments.merge(needed, on=TERM)
    en = en.assign(unit_slot=en.groupby(TERM)["unit"].rank(method="first").astype(int))
    parts = []

    def add(rows, name, time, value=1.0, unit=0):
        parts.append(pd.DataFrame({
            "student_id": rows["student_id"].to_numpy(), "sem_in_programme": rows["sem_in_programme"].to_numpy(),
            "time": time, "type": TYPE_ID[name], "value": value, "unit": unit}))

    for column, day in ASSESSMENT_DAYS.items():
        sat = en[en[column].notna()]
        add(sat, f"{column}_mark", day, sat[column].to_numpy() / 20.0, sat["unit_slot"].to_numpy())
        missed = en[en[column].isna()]
        add(missed, f"{column}_absent", day, 1.0, missed["unit_slot"].to_numpy())
    graded = en[en["final_mark"].notna()]
    add(graded, "final_mark", RESULTS_DAY, graded["final_mark"].to_numpy() / 20.0, graded["unit_slot"].to_numpy())

    fees = ds.fees.merge(needed, on=TERM)
    add(fees, "fee_due", fees["due_day"].to_numpy())
    pay = ds.payments.merge(needed, on=TERM).merge(
        ds.fees.groupby(TERM, as_index=False)["amount_due"].sum(), on=TERM, how="left")
    for source in ["self", "scholarship"]:
        p = pay[pay["source"] == source]
        add(p, f"payment_{source}", p["day"].to_numpy(), (p["amount"] / p["amount_due"]).to_numpy())
    disc = ds.discipline.merge(needed, on=TERM)
    for severity in ["minor", "major"]:
        d = disc[disc["severity"] == severity]
        add(d, f"sanction_{severity}", d["day"].to_numpy())
    admin = ds.admin.merge(needed, on=TERM)
    for kind in ["late_registration", "scholarship_late", "academic_warning"]:
        a = admin[admin["event_type"] == kind]
        add(a, kind, a["day"].to_numpy())

    tok = pd.concat(parts, ignore_index=True)
    return tok.sort_values(TERM + ["time", "type", "unit", "value"], kind="stable").reset_index(drop=True)


def _state(ds: Dataset, needed: pd.DataFrame) -> np.ndarray:
    """Record at the start of each needed term: depends only on earlier semesters and the unit list."""
    keys = needed.assign(checkpoint="seq1", day=ASSESSMENT_DAYS["seq1"])[KEY_COLUMNS]
    f = needed.merge(build_features(ds, keys), on=TERM, how="left", validate="one_to_one")
    raw = f[list(STATE_SCALE)].to_numpy(dtype="float64") / np.array(list(STATE_SCALE.values()))
    return np.concatenate([np.nan_to_num(raw), np.isnan(raw)], axis=1).astype("float32")


def build_token_store(ds: Dataset, keys: pd.DataFrame, cfg: dict | None = None) -> TokenStore:
    """Store for every term a checkpoint in `keys` may look at: semesters 1..k of its student."""
    cfg = cfg or load_config()
    length = cfg["max_tokens_per_term"]
    last = keys.groupby("student_id")["sem_in_programme"].max()
    needed = pd.DataFrame([(s, j) for s, k in last.items() for j in range(1, k + 1)], columns=TERM)
    needed = needed.astype({"student_id": "string", "sem_in_programme": "int8"})

    tok = _tokens_long(ds, needed)
    row = needed.assign(row=np.arange(len(needed)))
    tok = tok.merge(row, on=TERM)
    pos = tok.groupby("row").cumcount().to_numpy()
    if len(pos) and pos.max() >= length:
        raise ValueError(f"a term has {pos.max() + 1} tokens; raise max_tokens_per_term ({length})")
    arrays = {}
    for name, dtype in [("type", "int16"), ("time", "int16"), ("value", "float32"), ("unit", "int16")]:
        a = np.zeros((len(needed), length), dtype=dtype)
        a[tok["row"].to_numpy(), pos] = tok[name].to_numpy()
        arrays[name] = a
    n_tokens = np.bincount(tok["row"].to_numpy(), minlength=len(needed))
    return TokenStore(terms=needed.assign(n_tokens=n_tokens), state=_state(ds, needed), **arrays)


class TokenDataset(torch.utils.data.Dataset):
    """Padded tensors per checkpoint row. Shapes for a batch of B rows, S terms, L tokens:

    type, unit [B, S, L] long; value, time [B, S, L] float (time = day / 135);
    token_mask [B, S, L] bool (True = real token the checkpoint may see);
    term_mask [B, S] bool (True = semester <= k); state [B, S, C] float;
    term_key [B, S] long (equal keys = same student-term at the same visibility; -1 = padding);
    sem [B] long; day [B] long.  Term position s holds semester s + 1.
    """

    def __init__(self, store: TokenStore, keys: pd.DataFrame, cfg: dict | None = None):
        cfg = cfg or load_config()
        self.keys = keys[KEY_COLUMNS].reset_index(drop=True)
        n_terms = cfg["max_terms"]
        lookup = pd.Series(np.arange(len(store.terms)), index=pd.MultiIndex.from_frame(store.terms[TERM]))
        rows = np.full((len(self.keys), n_terms), -1, dtype="int64")
        sem = self.keys["sem_in_programme"].to_numpy()
        for j in range(1, n_terms + 1):
            here = sem >= j                                      # only semesters up to the checkpoint's
            wanted = pd.MultiIndex.from_arrays([self.keys.loc[here, "student_id"], np.full(here.sum(), j)])
            rows[here, j - 1] = lookup.reindex(wanted).to_numpy()
        if (rows[sem[:, None] >= np.arange(1, n_terms + 1)] < 0).any():
            raise ValueError("token store does not cover every term of every key")
        self.rows = torch.from_numpy(rows)
        self.sem = torch.from_numpy(sem.astype("int64"))
        self.day = torch.from_numpy(self.keys["day"].to_numpy().astype("int64"))
        self.store = {n: torch.from_numpy(getattr(store, n)) for n in ["type", "time", "value", "unit", "state"]}
        self.cutoffs = torch.tensor(sorted(ASSESSMENT_DAYS.values()))            # checkpoint days

    def student_batches(self, students_per_batch: int, generator: torch.Generator | None = None,
                        shuffle: bool = True) -> list[torch.Tensor]:
        """Row indices grouped so that a batch holds every checkpoint row of its students.

        Rows of one student share their completed terms, which the encoder then embeds once.
        """
        codes, _ = pd.factorize(self.keys["student_id"])
        order = torch.randperm(codes.max() + 1, generator=generator) if shuffle else torch.arange(codes.max() + 1)
        by_student = pd.Series(np.arange(len(codes))).groupby(codes).apply(lambda s: s.to_numpy())
        return [torch.from_numpy(np.concatenate([by_student[int(c)] for c in chunk]))
                for chunk in order.split(students_per_batch)]

    def __len__(self) -> int:
        return len(self.keys)

    def batch(self, indices) -> dict[str, torch.Tensor]:
        i = torch.as_tensor(indices, dtype=torch.long)
        rows, sem, day = self.rows[i], self.sem[i], self.day[i]
        term_mask = rows >= 0
        r = rows.clamp(min=0)
        type_, time = self.store["type"][r].long(), self.store["time"][r].long()
        current = torch.arange(1, rows.shape[1] + 1)[None, :] == sem[:, None]            # [B, S]
        visible = ~current[:, :, None] | (time <= day[:, None, None])
        mask = (type_ != 0) & term_mask[:, :, None] & visible
        zero = lambda t: t * mask
        # identifies what a term slot shows: the student-term and how much of it is visible
        level = (torch.bucketize(day, self.cutoffs) + 1)[:, None] * current      # 0 = whole term, 1-3 = up to seq1 / seq2 / exam
        term_key = (rows * (len(self.cutoffs) + 1) + level).masked_fill(~term_mask, -1)
        return {"type": zero(type_), "unit": zero(self.store["unit"][r].long()),
                "value": zero(self.store["value"][r]), "time": zero(time).float() / RESULTS_DAY,
                "token_mask": mask, "term_mask": term_mask, "term_key": term_key,
                "state": self.store["state"][r] * term_mask[:, :, None], "sem": sem, "day": day}

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {name: t[0] for name, t in self.batch([i]).items()}


def token_summary(dataset: TokenDataset, batch_size: int = 4096) -> pd.DataFrame:
    """Visible tokens per checkpoint row, by layer of the checkpoint and token type."""
    counts = np.zeros((2, len(TOKEN_TYPES)), dtype="int64")
    rows = np.zeros(2, dtype="int64")
    for start in range(0, len(dataset), batch_size):
        b = dataset.batch(range(start, min(start + batch_size, len(dataset))))
        semi = (b["sem"] > 2).long()
        for layer in (0, 1):
            t = b["type"][semi == layer]
            counts[layer] += np.bincount(t[t > 0].numpy(), minlength=len(TOKEN_TYPES))
            rows[layer] += int((semi == layer).sum())
    out = pd.DataFrame({"token_type": TOKEN_TYPES[1:]})
    for layer, name in enumerate(["real", "semi"]):
        out[f"tokens_{name}"] = counts[layer][1:]
        out[f"per_row_{name}"] = (counts[layer][1:] / max(rows[layer], 1)).round(3)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ds = load_dataset()
    keys = build_checkpoint_index(ds)[KEY_COLUMNS]
    store = build_token_store(ds, keys)
    dataset = TokenDataset(store, keys)
    summary = token_summary(dataset)
    RESULTS_DIR.mkdir(exist_ok=True)
    np.savez_compressed(RESULTS_DIR / "token_store.npz", type=store.type, time=store.time, value=store.value,
                        unit=store.unit, state=store.state,
                        student_id=store.terms["student_id"].to_numpy(dtype=str),
                        sem_in_programme=store.terms["sem_in_programme"].to_numpy(),
                        token_types=np.array(TOKEN_TYPES), state_names=np.array(STATE_NAMES))
    summary.to_csv(RESULTS_DIR / "token_summary.csv", index=False)
    b = dataset.batch(range(4))
    log.info("store: %d student-terms x %d tokens, state dim %d; longest term %d tokens",
             *store.type.shape, store.state.shape[1], store.terms["n_tokens"].max())
    log.info("dataset: %d checkpoint rows; batch shapes %s", len(dataset),
             {k: tuple(v.shape) for k, v in b.items()})
    log.info("%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
