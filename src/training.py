"""Resumable training runs, per-epoch monitoring, pilot budget, and tuning.

Design (pre-registered):
* fixed epoch budget E_MAX, 1-epoch linear warm-up then cosine decay;
* every epoch: validation and *clean-train* metrics (fixed 3,000-image train
  subset, inference mode -- no dropout, no augmentation);
* checkpoints: ``best`` = minimum validation BCE (data term only, without the
  L2 penalty, see CHANGELOG F12) and ``last``;
* resumable: the full model (weights + optimizer state + schedule step) is
  saved to Drive after every epoch; a finished run writes one JSON file and
  is skipped afterwards; ``results/runs.csv`` is rebuilt from those JSONs.
"""
from __future__ import annotations

import itertools
import json
import math
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import keras
import numpy as np
import pandas as pd

from src import config as C
from src import data_preprocessing as D
from src import metrics as M
from src import model_architecture as A


# ===========================================================================
# Run specifications
# ===========================================================================
@dataclass
class RunSpec:
    """Everything needed to (re)start one training run."""
    run_id: str
    exp_id: str
    stage: str          # P0 | T | E | D
    seed: int
    cfg: dict
    epochs: int
    extra: dict = field(default_factory=dict)


def _b_cfg(lr: float, dropout: float) -> dict:
    return dict(kind="custom", n_blocks=4, use_bn=True, dropout=dropout,
                l2=C.L2_LAMBDA, augment=True, lr=lr, label="B-full")


def pilot_spec() -> RunSpec:
    """P0: B-full, tuning seed, mid-grid LR/dropout, PILOT_EPOCHS epochs (timing)."""
    return RunSpec("P0_s7", "P0", "P0", C.TUNING_SEED, _b_cfg(1e-3, 0.5), C.PILOT_EPOCHS)


def tuning_specs() -> list[RunSpec]:
    """T1-T6: LR x Dropout grid on B-full, lambda fixed, validation only."""
    specs = []
    for k, (lr, do) in enumerate(itertools.product(C.TUNING_LRS, C.TUNING_DROPOUTS), start=1):
        specs.append(RunSpec(f"T{k}_s{C.TUNING_SEED}", f"T{k}", "T", C.TUNING_SEED,
                             _b_cfg(lr, do), C.E_MAX))
    return specs


def experiment_specs(exp_ids: list[str] | None = None, member: int | None = None) -> list[RunSpec]:
    """E/D runs in the pre-registered order; optionally one member's share."""
    wanted = list(C.RUN_ORDER)
    if member is not None:
        wanted = [e for e in wanted if e in C.MEMBER_RUNS[member]]
    if exp_ids is not None:
        wanted = [e for e in wanted if e in exp_ids]
    specs = []
    for exp in wanted:
        cfg = A.resolve_config(C.EXPERIMENTS[exp])
        seeds = C.TRAIN_SEEDS if exp in C.MAIN_EXPERIMENTS else (C.DIAGNOSTIC_SEED,)
        epochs = (C.MNV2_PHASE1_EPOCHS + C.MNV2_PHASE2_EPOCHS if cfg["kind"] == "mnv2"
                  else C.E_MAX)
        stage = "E" if exp in C.MAIN_EXPERIMENTS else "D"
        specs += [RunSpec(f"{exp}_s{s}", exp, stage, s, cfg, epochs) for s in seeds]
    return specs


# ===========================================================================
# Data
# ===========================================================================
class ArraySequence(keras.utils.PyDataset):
    """Batches from a (possibly memory-mapped) uint8 array, cast to float32.

    Shuffling uses a NumPy generator seeded with the run seed, so the batch
    order is reproducible (until a run is resumed mid-way).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray | None, batch_size: int,
                 shuffle: bool = False, seed: int = 0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.X, self.y = X, None if y is None else np.asarray(y, np.float32).reshape(-1, 1)
        self.batch_size, self.shuffle = batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(X)) if shuffle else np.arange(len(X))

    def __len__(self) -> int:
        return math.ceil(len(self.X) / self.batch_size)

    def __getitem__(self, i: int):
        idx = np.sort(self.order[i * self.batch_size:(i + 1) * self.batch_size])
        xb = np.asarray(self.X[idx], dtype=np.float32)
        return xb if self.y is None else (xb, self.y[idx])

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.order = self.rng.permutation(len(self.X))


@dataclass
class TrainData:
    """Arrays used during training (test/Oxford are NOT loaded here)."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_ctrain: np.ndarray
    y_ctrain: np.ndarray


def load_train_data(mmap: bool = False) -> TrainData:
    """Load train/val caches and the fixed clean-train subset."""
    Xtr, ytr, _ = D.load_split("train", mmap=mmap)
    Xva, yva, _ = D.load_split("val", mmap=mmap)
    sub = D.train_subset_indices(ytr)                  # all images unless TRAIN_SUBSET_N
    idx = D.clean_train_indices(ytr)                   # drawn from within `sub`
    Xtr_used = Xtr if len(sub) == len(ytr) else np.asarray(Xtr[sub])
    print(f"[data] training on {len(sub)} of {len(ytr)} train images; "
          f"val {len(yva)}; clean-train monitor {len(idx)}")
    return TrainData(Xtr_used, ytr[sub], Xva, yva, np.asarray(Xtr[idx]), ytr[idx])


def predict_logits(model: keras.Model, X: np.ndarray, batch_size: int = 256,
                   chunk: int = 2048) -> np.ndarray:
    """Logits for a uint8 array, processed in chunks to bound memory."""
    out = []
    for s in range(0, len(X), chunk):
        xb = np.asarray(X[s:s + chunk], dtype=np.float32)
        out.append(np.asarray(model.predict(xb, batch_size=batch_size, verbose=0),
                              dtype=np.float64).reshape(-1))
    return np.concatenate(out) if out else np.zeros(0)


# ===========================================================================
# Compile
# ===========================================================================
def make_schedule(lr: float, epochs: int, steps_per_epoch: int,
                  warmup_epochs: int) -> keras.optimizers.schedules.LearningRateSchedule:
    """Linear warm-up from 0 to ``lr`` over ``warmup_epochs``, then cosine to 0."""
    warm = warmup_epochs * steps_per_epoch
    total = epochs * steps_per_epoch
    if warm > 0:
        return keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.0, decay_steps=max(total - warm, 1), alpha=0.0,
            warmup_target=lr, warmup_steps=warm)
    return keras.optimizers.schedules.CosineDecay(initial_learning_rate=lr,
                                                  decay_steps=max(total, 1), alpha=0.0)


def compile_model(model: keras.Model, lr: float, epochs: int, steps_per_epoch: int,
                  warmup_epochs: int) -> None:
    """Adam + coupled L2 (added to the loss by kernel_regularizer) + BCE on logits."""
    opt = keras.optimizers.Adam(
        learning_rate=make_schedule(lr, epochs, steps_per_epoch, warmup_epochs),
        beta_1=C.ADAM_BETA_1, beta_2=C.ADAM_BETA_2, epsilon=C.ADAM_EPSILON)
    model.compile(optimizer=opt,
                  loss=keras.losses.BinaryCrossentropy(from_logits=True),
                  metrics=[keras.metrics.BinaryAccuracy(threshold=0.0, name="accuracy")])


# ===========================================================================
# Callbacks
# ===========================================================================
def _paths(run_id: str) -> dict[str, Path]:
    ck = C.CHECKPOINT_DIR / run_id
    bk = C.BACKUP_DIR / run_id
    return dict(ckpt_dir=ck, best=ck / "best.keras", last=ck / "last.keras",
                curves=ck / "epochs.csv", backup_dir=bk, latest=bk / "latest.keras",
                state=bk / "state.json", result=C.RUNS_DIR / f"{run_id}.json")


def _atomic_save(model: keras.Model, target: Path) -> None:
    """Save locally first, then copy to Drive (no half-written checkpoints)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / target.name
        model.save(local)
        part = target.with_suffix(".part")
        shutil.copyfile(local, part)
        part.replace(target)


class EpochMonitor(keras.callbacks.Callback):
    """Per-epoch validation + clean-train evaluation, best checkpoint, resume state."""

    def __init__(self, run_id: str, data: TrainData, phase: int = 1) -> None:
        super().__init__()
        self.p = _paths(run_id)
        self.data, self.phase = data, phase
        self.best = math.inf
        if self.p["curves"].exists():
            prev = pd.read_csv(self.p["curves"])
            if len(prev):
                self.best = float(prev.val_bce.min())
        self.t0 = time.perf_counter()

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        train_seconds = time.perf_counter() - self.t0
        zv = predict_logits(self.model, self.data.X_val)
        zc = predict_logits(self.model, self.data.X_ctrain)
        pv, pc = M.sigmoid(zv), M.sigmoid(zc)
        lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
        row = dict(epoch=epoch + 1, phase=self.phase, lr=lr,
                   train_loss_logged=logs.get("loss"), train_acc_logged=logs.get("accuracy"),
                   val_bce=M.nll(self.data.y_val, pv, zv), val_acc=M.accuracy(self.data.y_val, pv),
                   ctrain_bce=M.nll(self.data.y_ctrain, pc, zc),
                   ctrain_acc=M.accuracy(self.data.y_ctrain, pc),
                   epoch_seconds=train_seconds,
                   eval_seconds=time.perf_counter() - self.t0 - train_seconds)
        self.p["ckpt_dir"].mkdir(parents=True, exist_ok=True)
        if self.p["curves"].exists():
            prev = pd.read_csv(self.p["curves"])
            prev = prev[prev.epoch < row["epoch"]]   # drop rows from an interrupted epoch
            df = pd.concat([prev, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row])
        df.to_csv(self.p["curves"], index=False)
        if row["val_bce"] < self.best:
            self.best = row["val_bce"]
            _atomic_save(self.model, self.p["best"])
        _atomic_save(self.model, self.p["latest"])
        self.p["state"].write_text(json.dumps(dict(epoch=epoch + 1, phase=self.phase)))
        print(f"  epoch {epoch + 1:3d} | lr {lr:.2e} | val_bce {row['val_bce']:.4f} "
              f"val_acc {row['val_acc']:.4f} | ctrain_acc {row['ctrain_acc']:.4f} | "
              f"{train_seconds:.1f}s")


# ===========================================================================
# One run
# ===========================================================================
def _env_info() -> dict:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    name = "CPU"
    if gpus:
        try:
            name = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
        except Exception:  # noqa: BLE001
            name = "GPU"
    return dict(gpu=name, tf_version=tf.__version__, keras_version=keras.__version__,
                numpy_version=np.__version__)


def is_done(run_id: str) -> bool:
    """A run is complete iff its result JSON exists."""
    return _paths(run_id)["result"].exists()


def _fit(model, data: TrainData, spec: RunSpec, epochs_to: int, initial_epoch: int,
         phase: int) -> None:
    cbs = [EpochMonitor(spec.run_id, data, phase), keras.callbacks.TerminateOnNaN()]
    if C.LOADER == "numpy":
        # uint8 is passed as-is (Keras casts each batch to the Input's float32);
        # converting up front would need ~5 GB of RAM.
        model.fit(data.X_train, data.y_train.astype(np.float32),
                  batch_size=C.BATCH_SIZE, shuffle=True, epochs=epochs_to,
                  initial_epoch=initial_epoch, callbacks=cbs, verbose=2)
    else:
        seq = ArraySequence(data.X_train, data.y_train, C.BATCH_SIZE, shuffle=True,
                            seed=spec.seed, workers=C.LOADER_WORKERS)
        model.fit(seq, epochs=epochs_to, initial_epoch=initial_epoch, callbacks=cbs,
                  verbose=2)


def train_run(spec: RunSpec, data: TrainData) -> dict | None:
    """Train one run (resuming if a backup exists) and write its result JSON."""
    if is_done(spec.run_id):
        print(f"[skip] {spec.run_id} already finished")
        return None
    if spec.stage in ("E", "D") and not C.QUICK_MODE:
        if C.MANIFEST_SHA256 is None or C.FROZEN_LR is None or C.TAU is None:
            raise RuntimeError("Set MANIFEST_SHA256, FROZEN_LR, FROZEN_DROPOUT and TAU in "
                               "config.py before any E/D run (pre-registration).")
        if D.manifest_hash() != C.MANIFEST_SHA256:
            raise RuntimeError("data/splits/manifest_v1.csv does not match MANIFEST_SHA256 "
                               "in config.py: the split changed after pre-registration.")
    # Every tuning/main run must use the same training images (TRAIN_SUBSET_N is
    # fixed before tuning); refuse to mix runs trained on different subsets.
    if spec.stage in ("T", "E", "D"):
        for f in C.RUNS_DIR.glob("*.json"):
            prev = json.loads(f.read_text())
            if prev.get("stage") in ("T", "E", "D") and \
                    prev.get("n_train_used", len(data.X_train)) != len(data.X_train):
                raise RuntimeError(f"{f.stem} was trained on {prev['n_train_used']} images, "
                                   f"this run on {len(data.X_train)}: TRAIN_SUBSET_N changed "
                                   "after tuning. Revert it (CHANGELOG F32).")
    p = _paths(spec.run_id)
    A.set_precision_policy()
    keras.utils.set_random_seed(spec.seed)
    steps = math.ceil(len(data.X_train) / C.BATCH_SIZE)
    state = json.loads(p["state"].read_text()) if p["state"].exists() else None
    resumed = state is not None and p["latest"].exists()
    model = base = None
    initial_epoch, phase = 0, 1
    if resumed:
        try:
            model = keras.models.load_model(p["latest"])
            initial_epoch, phase = int(state["epoch"]), int(state.get("phase", 1))
            print(f"[resume] {spec.run_id} from epoch {initial_epoch} (phase {phase})")
        except Exception as exc:  # noqa: BLE001
            print(f"[resume failed: {exc}] restarting {spec.run_id} from scratch")
            shutil.rmtree(p["ckpt_dir"], ignore_errors=True)
            shutil.rmtree(p["backup_dir"], ignore_errors=True)
            model, resumed = None, False
    t_start = time.perf_counter()
    cfg = spec.cfg
    if cfg["kind"] == "mnv2":
        p1, p2 = C.MNV2_PHASE1_EPOCHS, C.MNV2_PHASE2_EPOCHS
        if model is None:
            model, base = A.build_mobilenetv2(augment=cfg.get("augment", True))
            compile_model(model, C.MNV2_PHASE1_LR, p1, steps, C.WARMUP_EPOCHS)
        if phase == 1 and initial_epoch < p1:
            _fit(model, data, spec, p1, initial_epoch, phase=1)
            initial_epoch = p1
        if phase == 1 or (phase == 2 and initial_epoch == p1):
            base = base or A.get_base(model)
            A.unfreeze_top(base)
            compile_model(model, C.MNV2_PHASE2_LR, p2, steps, warmup_epochs=0)
        _fit(model, data, spec, p1 + p2, initial_epoch, phase=2)
    else:
        if model is None:
            model, _ = A.build_from_config(cfg, name=spec.exp_id)
            compile_model(model, cfg["lr"], spec.epochs, steps, C.WARMUP_EPOCHS)
        _fit(model, data, spec, spec.epochs, initial_epoch, phase=1)
    _atomic_save(model, p["last"])
    curves = pd.read_csv(p["curves"])
    best_row = curves.loc[curves.val_bce.idxmin()]
    timed = curves.epoch_seconds.iloc[1:] if len(curves) > 1 else curves.epoch_seconds
    result = dict(
        run_id=spec.run_id, exp_id=spec.exp_id, stage=spec.stage, seed=spec.seed,
        label=cfg.get("label", spec.exp_id),
        cfg=json.dumps({k: v for k, v in cfg.items() if k != "label"}),
        manifest_sha256=D.manifest_hash(), preprocess_version=C.PREPROCESS_VERSION,
        n_train_used=int(len(data.X_train)), train_subset_n=C.TRAIN_SUBSET_N,
        epochs_planned=spec.epochs, epochs_trained=int(curves.epoch.max()),
        best_epoch=int(best_row.epoch), best_val_bce=float(best_row.val_bce),
        best_val_acc=float(best_row.val_acc), last_val_acc=float(curves.val_acc.iloc[-1]),
        curves_path=str(p["curves"]), best_path=str(p["best"]), last_path=str(p["last"]),
        train_seconds_this_session=time.perf_counter() - t_start,
        mean_epoch_seconds=float(timed.mean()), first_epoch_seconds=float(curves.epoch_seconds.iloc[0]),
        params_total=int(model.count_params()),
        params_trainable=int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        params_non_trainable=int(sum(np.prod(w.shape) for w in model.non_trainable_weights)),
        resumed=resumed, quick_mode=C.QUICK_MODE,
        finished_utc=datetime.now(timezone.utc).isoformat(), **_env_info())
    C.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    p["result"].write_text(json.dumps(result, indent=2))
    shutil.rmtree(p["backup_dir"], ignore_errors=True)
    aggregate_runs()
    keras.backend.clear_session()
    return result


def run_all(specs: list[RunSpec], data: TrainData) -> None:
    """Train a list of runs in order, skipping finished ones."""
    for k, spec in enumerate(specs, 1):
        print(f"=== [{k}/{len(specs)}] {spec.run_id} ({spec.cfg.get('label', '')}) ===")
        train_run(spec, data)


# ===========================================================================
# Aggregation, pilot budget, tuning selection
# ===========================================================================
def aggregate_runs() -> pd.DataFrame:
    """Rebuild results/runs.csv from the per-run JSON files on Drive."""
    rows = [json.loads(f.read_text()) for f in sorted(C.RUNS_DIR.glob("*.json"))]
    df = pd.DataFrame(rows)
    C.RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.RUNS_CSV, index=False)
    return df


def budget_table(seconds_per_epoch_b: float) -> pd.DataFrame:
    """Estimated GPU hours per member from the P0 seconds/epoch of model B.

    Cost of other custom models is scaled by their MACs relative to B (a rough
    planning assumption); E10's factor is unknown until its first epoch is
    timed and is set to 1.0 here [NOT YET MEASURED].
    """
    mac_ratio = {"E1": 0.258 / 0.376, "E8": 0.258 / 0.376, "E9": 0.494 / 0.376, "D1": 0.258 / 0.376}
    rows = []
    for member, items in C.MEMBER_RUNS.items():
        hours = 0.0
        for item in items:
            if item == "P0":
                hours += C.PILOT_EPOCHS * seconds_per_epoch_b / 3600
            elif item == "T":
                hours += len(C.TUNING_LRS) * len(C.TUNING_DROPOUTS) * C.E_MAX * seconds_per_epoch_b / 3600
            else:
                n_seeds = len(C.TRAIN_SEEDS) if item in C.MAIN_EXPERIMENTS else 1
                epochs = (C.MNV2_PHASE1_EPOCHS + C.MNV2_PHASE2_EPOCHS if item == "E10" else C.E_MAX)
                hours += n_seeds * epochs * seconds_per_epoch_b * mac_ratio.get(item, 1.0) / 3600
        rows.append(dict(member=member, runs=", ".join(items), est_gpu_hours=hours))
    df = pd.DataFrame(rows)
    df.loc[len(df)] = dict(member="total", runs="", est_gpu_hours=df.est_gpu_hours.sum())
    return df


def pilot_seconds_per_epoch() -> float:
    """Median epoch time of P0 excluding the first (graph tracing) epoch."""
    curves = pd.read_csv(_paths("P0_s7")["curves"])
    timed = curves.epoch_seconds.iloc[1:] if len(curves) > 1 else curves.epoch_seconds
    return float(timed.median())


def select_tuning() -> tuple[pd.DataFrame, dict]:
    """Rank T1-T6 by best validation BCE; derive FROZEN_* and TAU (rule F2).

    Prints the exact lines to paste into config.py. Uses validation data only.
    """
    df = aggregate_runs()
    t = df[df.stage == "T"].copy()
    t["lr"] = t.cfg.map(lambda s: json.loads(s)["lr"])
    t["dropout"] = t.cfg.map(lambda s: json.loads(s)["dropout"])
    t = t.sort_values("best_val_bce")[["run_id", "lr", "dropout", "best_epoch",
                                       "best_val_bce", "best_val_acc", "last_val_acc"]]
    win = t.iloc[0]
    chosen = dict(FROZEN_LR=float(win.lr), FROZEN_DROPOUT=float(win.dropout),
                  TAU=round(C.TAU_FRACTION * float(win.best_val_acc), 4))
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(C.TAB_DIR / "tuning.csv", index=False)
    print("Paste into src/config.py and commit BEFORE any E-run:")
    for k, v in chosen.items():
        print(f"{k} = {v!r}")
    return t, chosen


def epochs_to_tau(curves: pd.DataFrame, tau: float, e_max: int) -> int:
    """First epoch with val_acc >= tau; censored runs get e_max + 1."""
    hit = curves.loc[curves.val_acc >= tau, "epoch"]
    return int(hit.min()) if len(hit) else e_max + 1


def spec_to_dict(spec: RunSpec) -> dict:
    """Serialisable view of a RunSpec (for logs)."""
    return asdict(spec)
