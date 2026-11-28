"""T6: padded token tensors with masks; no token after the checkpoint day."""
import numpy as np
import pytest
import torch

from stride.data import checkpoints as C
from stride.features import leakage as K
from stride.features import tokens as T
from stride.features.visibility import KEY_COLUMNS

TYPE = T.TYPE_ID
RESULT_TYPES = [TYPE["final_mark"], TYPE["academic_warning"]]      # only visible on day 135


@pytest.fixture(scope="module")
def keys(ds):
    return C.build_checkpoint_index(ds)[KEY_COLUMNS]


@pytest.fixture(scope="module")
def store(ds, keys):
    return T.build_token_store(ds, keys)


@pytest.fixture(scope="module")
def dataset(store, keys):
    return T.TokenDataset(store, keys)


@pytest.fixture(scope="module")
def everything(dataset):
    return dataset.batch(range(len(dataset)))


def test_shapes_and_dtypes(dataset, everything, keys):
    b, n = everything, len(keys)
    cfg = T.load_config()
    S, L = cfg["max_terms"], cfg["max_tokens_per_term"]
    assert len(dataset) == n == 65916
    for name in ["type", "unit", "value", "time", "token_mask"]:
        assert b[name].shape == (n, S, L)
    assert b["term_mask"].shape == (n, S) and b["state"].shape == (n, S, len(T.STATE_NAMES))
    assert b["type"].dtype == torch.long and b["token_mask"].dtype == torch.bool
    assert b["value"].dtype == torch.float32 and b["time"].dtype == torch.float32
    one = dataset[5]
    assert one["type"].shape == (S, L) and torch.equal(one["type"], b["type"][5])


def test_no_token_after_checkpoint_day(everything):
    """The T6 'done when': in the current semester nothing is dated after the checkpoint."""
    b = everything
    S = b["type"].shape[1]
    current = torch.arange(1, S + 1)[None, :] == b["sem"][:, None]
    day_of = (b["time"] * 135).round().long()
    seen_now = b["token_mask"] & current[:, :, None]
    assert seen_now.any()
    assert (day_of[seen_now] <= b["day"][:, None, None].expand_as(day_of)[seen_now]).all()
    # nothing published on results day (final mark, warning) in the current semester
    assert not torch.isin(b["type"][seen_now], torch.tensor(RESULT_TYPES)).any()


def test_assessment_tokens_follow_the_calendar(everything):
    b = everything
    S = b["type"].shape[1]
    current = (torch.arange(1, S + 1)[None, :] == b["sem"][:, None])[:, :, None] & b["token_mask"]
    for day, hidden in [(45, ["seq2_mark", "seq2_absent", "exam_mark", "exam_absent"]),
                        (90, ["exam_mark", "exam_absent"])]:
        rows = b["day"] == day
        assert not torch.isin(b["type"][rows][current[rows]], torch.tensor([TYPE[h] for h in hidden])).any()
    exam_rows = b["day"] == 120
    assert (b["type"][exam_rows][current[exam_rows]] == TYPE["exam_mark"]).any()


def test_later_terms_are_never_exposed(everything):
    b = everything
    S = b["type"].shape[1]
    later = torch.arange(1, S + 1)[None, :] > b["sem"][:, None]
    assert torch.equal(b["term_mask"], ~later)
    assert not b["token_mask"][later].any() and (b["state"][later] == 0).all()


def test_masked_positions_are_zero(everything):
    b = everything
    hidden = ~b["token_mask"]
    for name in ["type", "unit", "value", "time"]:
        assert (b[name][hidden] == 0).all()
    assert (b["type"][b["token_mask"]] > 0).all()


def test_past_terms_are_complete(ds, everything, keys):
    """A completed term shows all of its tokens, including final marks."""
    b = everything
    i = int(np.flatnonzero((keys["sem_in_programme"] == 4).to_numpy() & (keys["checkpoint"] == "seq1").to_numpy())[0])
    sid = keys.loc[i, "student_id"]
    en = ds.enrolments[(ds.enrolments["student_id"] == sid) & (ds.enrolments["sem_in_programme"] == 3)]
    term3 = b["type"][i, 2][b["token_mask"][i, 2]]
    assert (term3 == TYPE["final_mark"]).sum() == en["final_mark"].notna().sum()
    assert (term3 == TYPE["seq1_mark"]).sum() == en["seq1"].notna().sum()
    assert (term3 == TYPE["exam_absent"]).sum() == en["exam"].isna().sum()
    marks = b["value"][i, 2][b["type"][i, 2] == TYPE["final_mark"]] * 20
    assert sorted(marks.tolist()) == pytest.approx(sorted(en["final_mark"].dropna().tolist()), abs=1e-4)


def test_token_counts_match_tables(ds, store):
    counts = np.bincount(store.type[store.type > 0], minlength=len(T.TOKEN_TYPES))
    terms = store.terms[T.TERM]
    inside = lambda t: t.merge(terms, on=T.TERM)
    en = inside(ds.enrolments)
    assert counts[TYPE["seq1_mark"]] == en["seq1"].notna().sum()
    assert counts[TYPE["seq1_absent"]] == en["seq1"].isna().sum()
    assert counts[TYPE["final_mark"]] == en["final_mark"].notna().sum()
    assert counts[TYPE["fee_due"]] == len(inside(ds.fees))
    assert counts[TYPE["payment_self"]] + counts[TYPE["payment_scholarship"]] == len(inside(ds.payments))
    assert counts[TYPE["sanction_minor"]] + counts[TYPE["sanction_major"]] == len(inside(ds.discipline))
    assert counts[[TYPE[k] for k in ["late_registration", "scholarship_late", "academic_warning"]]].sum() \
        == len(inside(ds.admin))
    assert store.terms["n_tokens"].max() <= T.load_config()["max_tokens_per_term"]


def test_tokens_sorted_by_time_and_values_in_range(store):
    filled = store.type > 0
    later = store.time[:, 1:] >= store.time[:, :-1]
    assert later[filled[:, 1:]].all()
    assert store.time[filled].min() >= 1 and store.time[filled].max() <= 135
    marks = np.isin(store.type, [TYPE[k] for k in ["seq1_mark", "seq2_mark", "exam_mark", "final_mark"]])
    assert store.value[marks].min() >= 0 and store.value[marks].max() <= 1
    assert (store.unit[marks] >= 1).all() and (store.unit[store.type == TYPE["fee_due"]] == 0).all()


def test_state_token_is_start_of_term_record(ds, store):
    names = T.STATE_NAMES
    cgpa, missing = store.state[:, names.index("cum_cgpa")], store.state[:, names.index("cum_cgpa_missing")]
    first = (store.terms["sem_in_programme"] == 1).to_numpy()
    assert (missing[first] == 1).all() and (cgpa[first] == 0).all()        # no history in semester 1
    r = int(np.flatnonzero((store.terms["sem_in_programme"] == 3).to_numpy() & (missing == 0))[0])
    sid = store.terms.loc[r, "student_id"]
    past = ds.enrolments[(ds.enrolments["student_id"] == sid) & (ds.enrolments["sem_in_programme"] < 3)]
    assert cgpa[r] * 20 == pytest.approx(past["final_mark"].mean(), abs=1e-4)
    assert not np.isnan(store.state).any()


@pytest.mark.parametrize("sem,name,day", [(1, "seq1", 45), (2, "exam", 120), (3, "seq2", 90), (5, "seq1", 45)])
def test_tensors_ignore_corrupted_future(ds, keys, sem, name, day):
    """Same check as T4: garbage in everything the checkpoint cannot see leaves the tensors unchanged."""
    k = keys[(keys["sem_in_programme"] == sem) & (keys["checkpoint"] == name)].iloc[::8].reset_index(drop=True)
    sub = K.subset_students(ds, k["student_id"])
    clean = T.TokenDataset(T.build_token_store(sub, k), k).batch(range(len(k)))
    bad = K.corrupt_future(sub, sem, day)
    dirty = T.TokenDataset(T.build_token_store(bad, k), k).batch(range(len(k)))
    for field in clean:
        assert torch.equal(clean[field], dirty[field]), field


def test_default_collate_works(dataset):
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False)
    b = next(iter(loader))
    assert b["type"].shape[0] == 8 and torch.equal(b["type"], dataset.batch(range(8))["type"])


def test_equal_term_keys_mean_identical_content(dataset, keys):
    """term_key lets the encoder embed a shared term once, so equal keys must show the same tokens."""
    students = keys["student_id"].unique()[:40]
    b = dataset.batch(np.flatnonzero(keys["student_id"].isin(students).to_numpy()))
    key = b["term_key"]
    assert torch.equal(key >= 0, b["term_mask"])
    flat = lambda t: t.reshape(-1, t.shape[-1])
    valid = (key.reshape(-1) >= 0).nonzero().squeeze(-1)
    unique, inverse = torch.unique(key.reshape(-1)[valid], return_inverse=True)
    assert len(unique) < len(valid)                                  # completed terms are shared
    first = torch.full((len(unique),), len(key.reshape(-1))).scatter_reduce(0, inverse, valid, reduce="amin")
    for name in ["type", "value", "time", "unit", "token_mask", "state"]:
        t = flat(b[name])
        assert torch.equal(t[valid], t[first[inverse]]), name
    # a partly visible current term never shares a key with the complete term
    S = key.shape[1]
    current = torch.arange(1, S + 1)[None, :] == b["sem"][:, None]
    assert not set(key[current].tolist()) & set(key[~current & (key >= 0)].tolist())


def test_student_batches_cover_every_row_once(dataset, keys):
    batches = dataset.student_batches(16, generator=torch.Generator().manual_seed(0))
    rows = torch.cat(batches)
    assert sorted(rows.tolist()) == list(range(len(dataset)))
    students = [set(keys["student_id"].to_numpy()[b.numpy()]) for b in batches]
    assert all(len(s) <= 16 for s in students)
    assert sum(len(s) for s in students) == keys["student_id"].nunique()      # no student is split
