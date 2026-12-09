"""T10 training of STRIDE.

One model per layer, like the comparison models (hard rule 3):
  real layer (semesters 1-2)  1 cause  : dropout
  semi layer (semesters 3-6)  3 causes : dropout_academic, dropout_admin, graduation
The real layer is run with and without the undated fee flags (hard rule 4).

Labels (a run's `label` in configs/stride.yaml)
  event        the main label: what happens at the end of this semester (competing causes above).
  y_dropout_h  the secondary label: dropout by the end of semester k + 2, as a single cause.
               Rows whose window is not observed are left out, as for the comparison models.
               This is a separate training run: it cannot be derived from the main-label model.

Steps
  search  light Optuna search on ONE validation fold (configs/stride.yaml: search.tune_fold),
          minimising validation negative log-likelihood, with median pruning. The best settings
          and the best number of epochs are written to configs/stride_best_<layer>.yaml.
  cv      5-fold cross-validation grouped by student, 5 seeds, with those settings and a fixed
          number of epochs (no early stopping on the evaluation fold). Holdout students
          (fold -1) are never used. Each (run, seed, fold) writes its predictions and model
          under artifacts/stride/ as soon as it finishes, so the job can be resumed.
  collect assembles results/stride_cv_predictions.csv and results/stride_cv_summary.csv.

    python -m stride.models.train search --layer real
    python -m stride.models.train cv --run real_flags
    python -m stride.models.train collect
    python -m stride.models.train all
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from stride import CONFIGS_DIR, RESULTS_DIR, ROOT
from stride.data.checkpoints import HOLDOUT_FOLD
from stride.data.loaders import load_dataset
from stride.features.tokens import STATE_NAMES, TYPE_ID, TokenDataset, build_token_store
from stride.features.visibility import KEY_COLUMNS
from stride.models.baselines import modelling_table
from stride.models.encoder import load_config
from stride.models.head import Stride, TabularPrep, competing_risks_nll, hazards, head_feature_columns, select_pairs

log = logging.getLogger(__name__)
ARTIFACTS = ROOT / "artifacts" / "stride"
ID_COLUMNS = KEY_COLUMNS[:3]
# causes per layer: names, and the event_code (T3) of each
CAUSES = {"real": {"dropout": 1}, "semi": {"dropout_academic": 2, "dropout_admin": 3, "graduation": 4}}
MAIN_LABEL, HORIZON_LABEL = "event", "y_dropout_h"
# cause name of each single-cause label; names start with "dropout" so that the label's probability is the reported risk
SINGLE_CAUSES = {HORIZON_LABEL: "dropout_h", "y_need": "dropout_or_fail"}


@dataclass
class RunData:
    name: str
    layer: str
    rows: pd.DataFrame            # risk-set rows of the layer, index 0..n-1
    position: np.ndarray          # row -> position in `dataset`
    dataset: TokenDataset
    event: torch.Tensor           # 0 = no event, k = k-th cause of the layer
    columns: list[str]
    students: dict                # student_id -> row numbers
    causes: list[str]             # cause names, in the order of the event numbers 1..K
    label: str = MAIN_LABEL
    drop_token_types: tuple = ()  # T11 ablations: token types hidden from the encoder
    drop_state: tuple = ()        # T11 ablations: cumulative-state entries set to zero

    @property
    def n_causes(self) -> int:
        return len(self.causes)

    @property
    def dropout_positions(self) -> list[int]:
        return [i for i, c in enumerate(self.causes) if c.startswith("dropout")]

    @property
    def fold(self) -> np.ndarray:
        return self.rows["fold"].to_numpy()


class Workspace:
    """The modelling table and one token dataset over all of its rows, built once."""

    def __init__(self, ds=None):
        ds = ds or load_dataset()                 # another dataset: e.g. the T17 biased semi layer
        self.table = modelling_table(ds)
        keys = self.table[KEY_COLUMNS]
        self.dataset = TokenDataset(build_token_store(ds, keys), keys)

    def run(self, name: str, layer: str, fee_flags: bool = True, exclude_families=(),
            label: str = MAIN_LABEL, drop_token_types=(), drop_state=(), exclude_students=None,
            current_features: bool | None = None) -> RunData:
        if current_features is None:                                  # default: configs/stride.yaml head.current_features
            current_features = bool(load_config()["head"].get("current_features", False))
        keep = self.table["layer"] == layer
        if exclude_students:                                          # T12 sensitivity: e.g. "forced"
            keep &= self.table[exclude_students] == 0
        if label != MAIN_LABEL:                                       # a single-cause label: a 0/1 column of the table
            keep &= self.table[label].notna()                         # e.g. the two-semester window is observed
        position = np.flatnonzero(keep.to_numpy())
        rows = self.table.iloc[position].reset_index(drop=True)
        if label != MAIN_LABEL:
            causes, event = [SINGLE_CAUSES.get(label, label)], torch.as_tensor(rows[label].to_numpy(dtype="int64"))
        else:
            causes = list(CAUSES[layer])
            code_to_event = {code: i + 1 for i, code in enumerate(CAUSES[layer].values())}
            event = torch.as_tensor(rows["event_code"].map(code_to_event).fillna(0).to_numpy(dtype="int64"))
        students = {s: g.to_numpy() for s, g in pd.Series(np.arange(len(rows))).groupby(rows["student_id"].to_numpy())}
        return RunData(name, layer, rows, position, self.dataset, event,
                       head_feature_columns(exclude_families, fee_flags, current_features), students, causes, label,
                       tuple(drop_token_types), tuple(drop_state))


def student_batches(data: RunData, idx: np.ndarray, rows_per_batch: int, rng=None) -> list[np.ndarray]:
    """Batches of whole students (their completed terms are then embedded once per batch)."""
    students = pd.unique(data.rows["student_id"].to_numpy()[idx])
    if rng is not None:
        students = rng.permutation(students)
    wanted = set(idx.tolist())
    per_batch = max(1, round(rows_per_batch * len(students) / len(idx)))
    batches = []
    for start in range(0, len(students), per_batch):
        rows = np.concatenate([data.students[s] for s in students[start:start + per_batch]])
        batches.append(np.array([r for r in rows if r in wanted]))
    return batches


def model_configs(cfg: dict, hp: dict, overrides: dict | None = None) -> tuple[dict, dict]:
    """Encoder and head settings: config defaults, then tuned values, then ablation overrides."""
    encoder = {**cfg["encoder"], "dropout": hp["dropout"], "d_model": hp["d_model"],
               "n_layers": hp["n_layers"], "d_feedforward": 2 * hp["d_model"]}
    head = {k: v for k, v in cfg["head"].items() if k != "residual_l2"} | {"hidden": hp["hidden"]}
    for key, value in (overrides or {}).items():
        (encoder if key in encoder else head)[key] = value
    return encoder, head


def ablate_batch(batch: dict, drop_token_types=(), drop_state=()) -> dict:
    """Hide token types and zero cumulative-state entries (T11). Returns a new batch."""
    batch = dict(batch)
    if drop_token_types:
        gone = torch.isin(batch["type"], torch.tensor([TYPE_ID[t] for t in drop_token_types]))
        batch["token_mask"] = batch["token_mask"] & ~gone
        for name in ["type", "unit", "value", "time"]:
            batch[name] = batch[name] * ~gone
    if drop_state:
        batch["state"] = batch["state"].clone()
        batch["state"][..., [STATE_NAMES.index(n) for n in drop_state]] = 0.0
    return batch


def run_model(model, data: RunData, tab: dict, rows: np.ndarray) -> dict:
    batch = data.dataset.batch(data.position[rows])
    if data.drop_token_types or data.drop_state:
        batch = ablate_batch(batch, data.drop_token_types, data.drop_state)
    return model(batch, {k: v[rows] for k, v in tab.items()})


def predict(model, data: RunData, tab: dict, idx: np.ndarray, rows_per_batch: int = 512):
    """Hazards [len(idx), K] and logits, in the order of idx."""
    model.eval()
    out_h = np.zeros((len(data.rows), data.n_causes), dtype="float32")
    out_l = np.zeros_like(out_h)
    with torch.no_grad():
        for rows in student_batches(data, idx, rows_per_batch):
            logit = run_model(model, data, tab, rows)["logit"]
            out_h[rows], out_l[rows] = hazards(logit).numpy(), logit.numpy()
    return out_h[idx], out_l[idx]


_PAIRS: dict = {}                                                   # the same training rows are reused across seeds


def training_pairs(data: RunData, train: np.ndarray, prep: TabularPrep, tab: dict, n_pairs: int) -> list[tuple[int, int]]:
    key = (data.name, data.label, tuple(prep.numeric), n_pairs, len(train), int(train.sum()))
    if key not in _PAIRS:
        x = tab["x_num"][train].numpy().astype("float64")
        x[tab["x_missing"][train].numpy()] = np.nan
        y = np.isin(data.event[train].numpy(), [i + 1 for i in data.dropout_positions]).astype(int)
        _PAIRS[key] = select_pairs(x, y, n_pairs)
    return _PAIRS[key]


def fit(data: RunData, train: np.ndarray, hp: dict, cfg: dict, seed: int, valid: np.ndarray | None = None,
        overrides: dict | None = None, on_epoch=None):
    """Train one model. Returns (model, prep, tab, history); history has one row per epoch."""
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["train"]["threads"])
    rng = np.random.default_rng(seed)
    prep = TabularPrep().fit(data.rows.iloc[train], data.columns)
    tab = prep.transform(data.rows)
    encoder_cfg, head_cfg = model_configs(cfg, hp, overrides)
    if head_cfg.get("n_interactions"):                               # pairs from the training rows only
        prep.pairs = training_pairs(data, train, prep, tab, head_cfg["n_interactions"])
    model = Stride(prep, data.n_causes, encoder_cfg, head_cfg)
    # start the intercepts at the training base rates
    counts = torch.bincount(data.event[train], minlength=data.n_causes + 1).float().clamp(min=0.5)
    with torch.no_grad():
        model.head.intercept.weight.copy_((counts[1:] / counts[0]).log().expand_as(model.head.intercept.weight))
    optimiser = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    history = []
    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        start, total, n = time.time(), 0.0, 0
        for rows in student_batches(data, train, cfg["train"]["rows_per_batch"], rng):
            optimiser.zero_grad()
            out = run_model(model, data, tab, rows)
            nll = competing_risks_nll(out["logit"], data.event[rows])
            (nll + hp["residual_l2"] * out["residual_penalty"]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            optimiser.step()
            total, n = total + nll.item() * len(rows), n + len(rows)
        record = dict(epoch=epoch, train_nll=total / n, seconds=time.time() - start)
        if valid is not None:
            _, logit = predict(model, data, tab, valid)
            record["valid_nll"] = competing_risks_nll(torch.from_numpy(logit), data.event[valid]).item()
            if on_epoch:
                on_epoch(epoch, record["valid_nll"])
        history.append(record)
    return model, prep, tab, pd.DataFrame(history)


def searched(layer: str, cfg: dict) -> dict:
    """Settings found by the search for a layer if it has been run, else the config defaults."""
    path = CONFIGS_DIR / f"stride_best_{layer}.yaml"
    if path.exists():
        with open(path) as f:
            return yaml.safe_load(f)["hyperparameters"]
    return dict(cfg["train"]["defaults"])


def tuned(layer: str, cfg: dict) -> dict:
    """The settings STRIDE is trained with: the searched ones, then `train.overrides` of the config."""
    return {**searched(layer, cfg), **(cfg["train"].get("overrides") or {})}


# ------------------------------------------------------------------------------- search
def search(ws: Workspace, layer: str, cfg: dict) -> None:
    import optuna
    data = ws.run(f"search_{layer}", layer, fee_flags=True)
    f = cfg["search"]["tune_fold"]
    train = np.flatnonzero((data.fold != f) & (data.fold != HOLDOUT_FOLD))
    valid = np.flatnonzero(data.fold == f)
    max_epochs = cfg["train"]["max_epochs"]

    def objective(trial):
        hp = dict(lr=trial.suggest_float("lr", 1e-3, 1e-2, log=True),
                  weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                  dropout=trial.suggest_categorical("dropout", [0.0, 0.1, 0.2]),
                  d_model=trial.suggest_categorical("d_model", [32, 64]),
                  n_layers=trial.suggest_categorical("n_layers", [1, 2]),
                  hidden=trial.suggest_categorical("hidden", [8, 16, 32]),
                  residual_l2=trial.suggest_float("residual_l2", 1e-3, 1.0, log=True), epochs=max_epochs)
        curve = []

        def on_epoch(epoch, value):
            curve.append(value)
            trial.set_user_attr("best_epoch", int(np.argmin(curve)) + 1)
            trial.set_user_attr("best_valid_nll", float(min(curve)))
            trial.report(value, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        fit(data, train, hp, cfg, cfg["search"]["seed"], valid, on_epoch=on_epoch)
        return min(curve)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg["search"]["seed"]),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=3))
    study.enqueue_trial({k: v for k, v in cfg["train"]["defaults"].items() if k != "epochs"})

    def report(study, trial):
        log.info("%s trial %2d %-8s valid_nll %s best_epoch %s  %s", layer, trial.number, trial.state.name,
                 f"{trial.user_attrs.get('best_valid_nll', float('nan')):.4f}", trial.user_attrs.get("best_epoch"),
                 {k: (round(v, 5) if isinstance(v, float) else v) for k, v in trial.params.items()})

    study.optimize(objective, n_trials=cfg["search"]["n_trials"][layer], callbacks=[report])
    trials = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "duration"))
    RESULTS_DIR.mkdir(exist_ok=True)
    trials.to_csv(RESULTS_DIR / f"stride_optuna_trials_{layer}.csv", index=False)
    # the best trial by its best epoch, pruned trials included (their best epoch is a valid result)
    best = min((t for t in study.trials if "best_valid_nll" in t.user_attrs),
               key=lambda t: t.user_attrs["best_valid_nll"])
    chosen = {**best.params, "epochs": best.user_attrs["best_epoch"]}
    with open(CONFIGS_DIR / f"stride_best_{layer}.yaml", "w") as f:
        yaml.safe_dump({"layer": layer, "tune_fold": cfg["search"]["tune_fold"], "trial": best.number,
                        "n_trials": len(study.trials), "valid_nll": best.user_attrs["best_valid_nll"],
                        "hyperparameters": chosen}, f, sort_keys=False)
    log.info("%s: best trial %d, valid_nll %.4f, settings %s", layer, best.number,
             best.user_attrs["best_valid_nll"], chosen)


# ------------------------------------------------------------------------------- cross-validation
def cross_validate(ws: Workspace, run: dict, cfg: dict, hp: dict | None = None, overrides: dict | None = None,
                   exclude_families=(), seeds=None, out_dir=None) -> None:
    """Fit and predict every (seed, fold) of a run that is not on disk yet.

    A run may carry its own ablation settings (T11): exclude_families, drop_token_types,
    drop_state and overrides.
    """
    overrides = overrides or run.get("overrides")
    data = ws.run(run["name"], run["layer"], run["fee_flags"], exclude_families or run.get("exclude_families", ()),
                  run.get("label", MAIN_LABEL), run.get("drop_token_types", ()), run.get("drop_state", ()),
                  run.get("exclude_students"), run.get("current_features"))
    # single features kept although their family is excluded (progression experiment)
    data.columns = data.columns + [c for c in run.get("keep_features", []) if c not in data.columns]
    hp = hp or tuned(run["layer"], cfg)
    out_dir = out_dir or ARTIFACTS / run["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    causes = data.causes
    for seed in (seeds if seeds is not None else cfg["train"]["seeds"]):
        for f in sorted(set(data.fold) - {HOLDOUT_FOLD}):
            path = out_dir / f"seed{seed}_fold{f}.csv"
            if path.exists():
                continue
            start = time.time()
            train = np.flatnonzero((data.fold != f) & (data.fold != HOLDOUT_FOLD))
            valid = np.flatnonzero(data.fold == f)
            assert not set(data.rows["student_id"].iloc[train]) & set(data.rows["student_id"].iloc[valid])
            model, prep, tab, history = fit(data, train, hp, cfg, seed=1000 * seed + int(f), overrides=overrides)
            h, _ = predict(model, data, tab, valid)
            out = data.rows.iloc[valid][ID_COLUMNS + ["fold"]].copy()
            out["seed"], out["event"] = seed, data.event[valid].numpy()
            for k, cause in enumerate(causes):
                out[f"p_{cause}"] = h[:, k]
            torch.save({"state_dict": model.state_dict(), "prep": prep, "hp": hp, "overrides": overrides,
                        "run": run, "history": history}, out_dir / f"seed{seed}_fold{f}.pt")
            out.to_csv(path, index=False, float_format="%.6f")
            log.info("%-14s seed %d fold %d  %d epochs  train_nll %.4f  %4.0fs", run["name"], seed, f,
                     hp["epochs"], history["train_nll"].iloc[-1], time.time() - start)


def collect_run(name: str, layer: str, out_dir=None, label: str = MAIN_LABEL) -> pd.DataFrame:
    """One row per development risk-set row: per-seed and seed-averaged dropout probability."""
    files = sorted((out_dir or ARTIFACTS / name).glob("seed*_fold*.csv"))
    parts = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    causes = [c[2:] for c in parts.columns if c.startswith("p_")]      # in event order 1..K
    dropout = [i for i, c in enumerate(causes) if c.startswith("dropout")]
    cause_columns = [f"p_{c}" for c in causes] if len(causes) > 1 else []
    parts["p"] = parts[[f"p_{causes[i]}" for i in dropout]].sum(axis=1)
    wide = parts.pivot(index=ID_COLUMNS, columns="seed", values="p")
    wide.columns = [f"p_seed{s}" for s in wide.columns]
    mean = parts.groupby(ID_COLUMNS)[["p"] + cause_columns].mean()
    first = parts.drop_duplicates(ID_COLUMNS).set_index(ID_COLUMNS)[["fold", "event"]]
    out = first.join(mean).join(wide).reset_index()
    out.insert(0, "run", name)
    out.insert(1, "layer", layer)
    out.insert(2, "label", "y_dropout" if label == MAIN_LABEL else label)
    out["y"] = out["event"].isin([i + 1 for i in dropout]).astype(int)
    return out


def metrics(y, p) -> dict:
    both = len(set(y)) == 2
    return dict(n=len(y), events=int(np.sum(y)), auroc=roc_auc_score(y, p) if both else np.nan,
                auprc=average_precision_score(y, p) if both else np.nan, brier=brier_score_loss(y, p))


def summarise(pred: pd.DataFrame) -> pd.DataFrame:
    """Per run and checkpoint: seed-averaged prediction, and mean / sd of single seeds (sanity; CIs in T12)."""
    out = []
    frames = [pred.assign(sem_in_programme=0, checkpoint="all"), pred]
    for frame in frames:
        for (run, sem, ck), g in frame.groupby(["run", "sem_in_programme", "checkpoint"], sort=False):
            seeds = [c for c in g.columns if c.startswith("p_seed") and g[c].notna().all()]
            single = pd.DataFrame([metrics(g["y"], g[c]) for c in seeds])
            row = dict(run=run, layer=g["layer"].iloc[0], label=g["label"].iloc[0], sem_in_programme=sem,
                       checkpoint=ck, model="stride", n_seeds=len(seeds), **metrics(g["y"], g["p"]))
            for m in ["auroc", "auprc", "brier"]:
                row[f"{m}_seed_mean"], row[f"{m}_seed_sd"] = single[m].mean(), single[m].std(ddof=1)
            out.append(row)
    return pd.DataFrame(out).round(4)


def collect(cfg: dict) -> None:
    runs = [r for r in cfg["runs"] if any((ARTIFACTS / r["name"]).glob("seed*_fold*.csv"))]
    pred = pd.concat([collect_run(r["name"], r["layer"], label=r.get("label", MAIN_LABEL)) for r in runs],
                     ignore_index=True)
    summary = summarise(pred)
    pred.to_csv(RESULTS_DIR / "stride_cv_predictions.csv", index=False, float_format="%.6f")
    summary.to_csv(RESULTS_DIR / "stride_cv_summary.csv", index=False)
    pd.set_option("display.width", 220)
    log.info("%s", summary[summary["checkpoint"] == "all"].drop(columns=["sem_in_programme", "checkpoint", "layer", "label"])
             .to_string(index=False))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["search", "cv", "collect", "all"])
    parser.add_argument("--layer", choices=["real", "semi"])
    parser.add_argument("--run")
    args = parser.parse_args()
    cfg = load_config()
    if args.step == "collect":
        return collect(cfg)
    ws = Workspace()
    if args.step in ("search", "all"):
        for layer in ([args.layer] if args.layer else ["real", "semi"]):
            if args.step == "search" or not (CONFIGS_DIR / f"stride_best_{layer}.yaml").exists():
                search(ws, layer, cfg)
    if args.step in ("cv", "all"):
        for run in cfg["runs"]:
            if args.run in (None, run["name"]):
                cross_validate(ws, run, cfg)
        collect(cfg)


if __name__ == "__main__":
    main()
