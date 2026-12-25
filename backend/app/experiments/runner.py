"""
Training runner - executes model training via a FIFO background queue.
"""
import queue
import time
import threading
import traceback
import math
import os
import io
import gc
import zipfile
from datetime import UTC, datetime
from pathlib import Path
import numpy as np
import joblib
import json
from typing import Dict, Any, List, Optional

from app.core.config import (
    ARTIFACTS_DIR,
    LIGHT_MODE,
    MAX_TRAIN_ROWS,
    MAX_MODEL_SIZE_MB,
    MAX_CONCURRENT_TRAINING_JOBS,
    MAX_KNN_TRAIN_ROWS,
    STALE_JOB_SECONDS,
)
from app.core.database import SessionLocal, ExperimentRecord, DatasetRecord, enforce_user_quota
from app.preprocessing.pipeline import build_preprocessing_pipeline
from app.models.model_factory import build_model, get_torch
from app.evaluation.metrics import compute_metrics
from app.explainability.importance import compute_model_importances

import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, KFold, TimeSeriesSplit
from sklearn.metrics import get_scorer

# In-memory job store & FIFO queue
_jobs: Dict[str, Dict] = {}
_jobs_lock = threading.Lock()
_job_queue: "queue.Queue[tuple[str, Dict[str, Any]]]" = queue.Queue()
_queue_order: List[str] = []
_active_job_ids: set[str] = set()
_worker_threads: List[threading.Thread] = []
_worker_lock = threading.Lock()
_PROCESS_BOOT_TIME = datetime.now(UTC)

# Bounded preprocessing cache (avoids recomputing identical splits/encodings for multi-model batches)
_PREP_CACHE: Dict[str, Dict[str, Any]] = {}
_PREP_CACHE_ORDER: List[str] = []
_PREP_CACHE_LOCK = threading.Lock()
_MAX_PREP_CACHE = 2

# Kept for compatibility; bounded concurrency is enforced by queue workers
_training_semaphore = threading.Semaphore(1 if LIGHT_MODE else MAX_CONCURRENT_TRAINING_JOBS)
_light_mode_semaphore = _training_semaphore


class JobCancelledError(Exception):
    """Raised when an active training job is cancelled."""


def _get_queue_position_locked(job_id: str) -> Optional[int]:
    if job_id in _active_job_ids:
        return 0
    pos = 0
    for qid in _queue_order:
        j = _jobs.get(qid)
        if not j or j.get("status") != "pending":
            continue
        pos += 1
        if qid == job_id:
            return pos
    return None


def _is_terminal_status(status: Optional[str]) -> bool:
    if not status:
        return False
    return status in ("completed", "skipped", "cancelled") or str(status).startswith("failed")


def _prune_finished_jobs_locked(max_keep: int = 120):
    terminal_ids = [
        jid for jid, info in _jobs.items()
        if _is_terminal_status(info.get("status"))
    ]
    if len(terminal_ids) <= max_keep:
        return
    terminal_ids.sort(key=lambda jid: _jobs[jid].get("finished_at") or _jobs[jid].get("started_at") or 0.0)
    for jid in terminal_ids[: len(terminal_ids) - max_keep]:
        _jobs.pop(jid, None)


def get_job(job_id: str) -> Optional[Dict]:
    with _jobs_lock:
        raw = _jobs.get(job_id)
        if raw is None:
            return None
        copied = {k: v for k, v in raw.items() if not k.startswith("_")}
        if copied.get("status") == "pending":
            copied["queue_position"] = _get_queue_position_locked(job_id)
        elif copied.get("status") == "running":
            copied["queue_position"] = 0
        else:
            copied["queue_position"] = None
        return copied


def _update_job(job_id: str, **kwargs):
    sanitized = {k: _json_value(v) for k, v in kwargs.items()}
    sanitized["last_heartbeat_at"] = time.time()
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(sanitized)


def cancel_job(job_id: str) -> tuple[bool, Optional[str]]:
    """Request cancellation of a pending or running training job."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            return False, None
        status = job.get("status")
        if _is_terminal_status(status):
            return False, status
        ev = job.get("_cancel_event")
        if ev is not None:
            ev.set()
        if status == "pending":
            if job_id in _queue_order:
                _queue_order.remove(job_id)
            job["status"] = "cancelled"
            job["progress"] = 0
            job["message"] = "Cancelled before starting."
            job["finished_at"] = time.time()
            job["queue_position"] = None
            return True, "cancelled"
        job["message"] = "Cancelling..."
        return True, "cancelling"


def check_and_mark_stale_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Detect stalled running jobs or dead worker threads without falsely failing active jobs."""
    now = time.time()
    stale_reason = None
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or not job.get("_managed"):
            return None
        status = job.get("status")
        if _is_terminal_status(status):
            return None
        workers_alive = any(t.is_alive() for t in _worker_threads)
        heartbeat = job.get("last_heartbeat_at") or job.get("started_at") or job.get("queued_at") or now
        if status == "pending" and not workers_alive:
            stale_reason = "Background queue worker stopped unexpectedly."
        elif status == "running" and (not workers_alive or (now - heartbeat) > STALE_JOB_SECONDS):
            stale_reason = "Training job became unresponsive and exceeded the inactivity limit."
        if not stale_reason:
            return None
        job["status"] = "failed"
        job["progress"] = 0
        job["message"] = stale_reason
        job["error"] = stale_reason
        job["finished_at"] = now
        if job_id in _queue_order:
            _queue_order.remove(job_id)
        _active_job_ids.discard(job_id)
        ev = job.get("_cancel_event")
        if ev is not None:
            ev.set()
        result = {k: v for k, v in job.items() if not k.startswith("_")}
    _ensure_workers_started()
    return result


def get_process_boot_time() -> datetime:
    return _PROCESS_BOOT_TIME


def _prep_cache_key(dataset_id: str, size_sig: int, target_col: str, task_type: str, prep_config: Dict[str, Any], seed: int) -> str:
    return json.dumps({
        "dataset_id": dataset_id,
        "size_sig": size_sig,
        "target": target_col,
        "task_type": task_type,
        "prep_config": prep_config,
        "seed": seed,
    }, sort_keys=True)


def _search_space(model_id: str) -> Dict[str, list]:
    spaces = {
        "linear_regression": {
            "fit_intercept": [True, False],
        },
        "logistic_regression": {
            "C": [0.1, 1.0, 10.0],
            "max_iter": [500, 1000],
        },
        "decision_tree": {
            "max_depth": [3, 6, 10, None] if not LIGHT_MODE else [3, 6, 10],
            "min_samples_split": [2, 5, 10],
        },
        "random_forest": {
            "n_estimators": [50, 100] if LIGHT_MODE else [100, 200],
            "max_depth": [6, 12] if LIGHT_MODE else [None, 10, 20],
            "min_samples_split": [2, 5],
        },
        "gradient_boosting": {
            "n_estimators": [50, 100] if LIGHT_MODE else [100, 200],
            "learning_rate": [0.03, 0.1],
            "max_depth": [2, 3],
        },
        "xgboost": {
            "n_estimators": [50, 100] if LIGHT_MODE else [100, 200],
            "max_depth": [3, 6],
            "learning_rate": [0.03, 0.1],
            "subsample": [0.7, 1.0],
        },
        "knn": {
            "n_neighbors": [3, 5, 7, 11],
            "weights": ["uniform", "distance"],
        },
    }
    return spaces.get(model_id, {})


def _json_value(value):
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if hasattr(value, "__class__") and "device" in value.__class__.__name__.lower():
        return str(value)
    return value


def _run_tuning(model, model_id, task_type, model_config, X_train, y_train, job_config, job_id):
    method = job_config.get("tuning_method", "none")
    if method == "none":
        return model, {}, None, []

    search_space = _search_space(model_id)
    if not search_space:
        _update_job(job_id, message=f"Tuning is not configured for {model_id}; training with selected parameters.")
        return model, {}, None, []

    folds = max(2, min(int(job_config.get("cv_folds", 3)), len(y_train)))
    if task_type in ("binary_classification", "multiclass_classification"):
        _, class_counts = np.unique(y_train, return_counts=True)
        folds = min(folds, int(class_counts.min()))
        if folds < 2:
            raise ValueError("Cross-validation needs at least two training examples in every class.")
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=job_config.get("random_seed", 42))
    elif task_type == "time_series":
        folds = min(folds, len(y_train) - 1)
        if folds < 2:
            raise ValueError("Time-series cross-validation needs at least three training rows.")
        splitter = TimeSeriesSplit(n_splits=folds)
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=job_config.get("random_seed", 42))

    requested_method = method
    if method == "optuna":
        try:
            import optuna
        except ImportError:
            method = "random"
            _update_job(job_id, message="Optuna is not installed; using randomized search instead.")

    scoring = job_config.get("scoring") or (
        "neg_root_mean_squared_error" if task_type in ("regression", "time_series") else "f1_weighted"
    )
    # Validate scoring before spending time on the search.
    get_scorer(scoring)
    n_iter = max(1, int(job_config.get("n_iter", 20)))
    if len(job_config.get("dataset_path", "")) and job_config.get("dataset_rows", 0) > 50_000 and len(y_train) > 20_000:
        if task_type == "time_series":
            sample_indices = np.arange(len(y_train) - 20_000, len(y_train))
        elif task_type == "regression":
            sample_indices = np.random.RandomState(job_config.get("random_seed", 42)).choice(
                len(y_train), 20_000, replace=False
            )
        else:
            from sklearn.model_selection import train_test_split
            sample_indices, _ = train_test_split(
                np.arange(len(y_train)),
                train_size=20_000,
                stratify=y_train,
                random_state=job_config.get("random_seed", 42),
            )
        X_search, y_search = X_train[sample_indices], y_train[sample_indices]
    else:
        X_search, y_search = X_train, y_train

    cv_n_jobs = 1 if LIGHT_MODE else min(4, max(1, (os.cpu_count() or 2) // 2))
    trials = []
    if method == "optuna":
        study = optuna.create_study(direction="maximize")

        def objective(trial):
            params = {
                key: trial.suggest_categorical(key, values)
                for key, values in search_space.items()
            }
            candidate = build_model(model_id, task_type, {**model_config, **params}).estimator
            from sklearn.model_selection import cross_val_score
            score = float(np.mean(cross_val_score(
                candidate, X_search, y_search, cv=splitter, scoring=scoring, n_jobs=cv_n_jobs,
            )))
            trial.set_user_attr("params", _json_value(params))
            _update_job(job_id, progress=min(75, 30 + int(45 * (trial.number + 1) / n_iter)),
                        message=f"Hyperparameter tuning trial {trial.number + 1}/{n_iter}")
            return score

        study.optimize(objective, n_trials=n_iter)
        best_params = _json_value(study.best_trial.user_attrs["params"])
        best_score = float(study.best_value)
        for trial in study.trials:
            trials.append({
                "params": _json_value(trial.user_attrs.get("params", {})),
                "mean_score": float(trial.value) if trial.value is not None else None,
                "std_score": None,
            })
    else:
        search_cls = GridSearchCV if method == "grid" else RandomizedSearchCV
        search_kwargs = {
            "estimator": model.estimator,
            "param_grid" if method == "grid" else "param_distributions": search_space,
            "scoring": scoring,
            "cv": splitter,
            "n_jobs": cv_n_jobs,
            "refit": True,
            "error_score": "raise",
        }
        if method != "grid":
            search_kwargs["n_iter"] = n_iter
            search_kwargs["random_state"] = job_config.get("random_seed", 42)
        search = search_cls(**search_kwargs)
        _update_job(job_id, progress=30, message=f"Running {method} hyperparameter search...")
        search.fit(X_search, y_search)
        best_params = _json_value(search.best_params_)
        best_score = float(search.best_score_)
        cv_results = search.cv_results_
        for index, params in enumerate(cv_results["params"]):
            trials.append({
                "params": _json_value(params),
                "mean_score": float(cv_results["mean_test_score"][index]),
                "std_score": float(cv_results["std_test_score"][index]),
            })
        model.estimator = search.best_estimator_

    trials.sort(key=lambda trial: trial["mean_score"] if trial["mean_score"] is not None else float("-inf"), reverse=True)
    model._best_params = best_params
    model._best_cv_score = best_score
    model._tuning_trials = trials
    model._tuning_method = requested_method
    return model, best_params, best_score, trials


def _ensure_workers_started():
    target_workers = 1 if LIGHT_MODE else MAX_CONCURRENT_TRAINING_JOBS
    with _worker_lock:
        _worker_threads[:] = [t for t in _worker_threads if t.is_alive()]
        while len(_worker_threads) < target_workers:
            idx = len(_worker_threads) + 1
            worker = threading.Thread(target=_queue_worker_loop, daemon=True, name=f"training-queue-{idx}")
            worker.start()
            _worker_threads.append(worker)


def _queue_worker_loop():
    while True:
        job_id, job_config = _job_queue.get()
        try:
            with _jobs_lock:
                job = _jobs.get(job_id)
                if job_id in _queue_order:
                    _queue_order.remove(job_id)
                if not job or _is_terminal_status(job.get("status")) or (
                    job.get("_cancel_event") is not None and job["_cancel_event"].is_set()
                ):
                    continue
                _active_job_ids.add(job_id)
            _execute_training_job(job_id, job_config)
        except Exception:
            traceback.print_exc()
        finally:
            with _jobs_lock:
                _active_job_ids.discard(job_id)
                _prune_finished_jobs_locked()
            _job_queue.task_done()


def _execute_training_job(job_id: str, job_config: Dict[str, Any]):
    with _jobs_lock:
        job = _jobs.get(job_id)
        cancel_event = job.get("_cancel_event") if job else None
        if job:
            job["started_at"] = time.time()
            job["last_heartbeat_at"] = job["started_at"]
            job["started_at_iso"] = datetime.now(UTC).isoformat()

    def _check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Training cancelled by user.")

    db = SessionLocal()
    model = None
    X_train = X_test = y_train = y_test = df = None
    try:
        _check_cancelled()
        _update_job(job_id, status="running", progress=5, message="Loading dataset...")

        exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == job_id).first()
        if exp and exp.status == "pending":
            exp.status = "running"
            exp.updated_at = datetime.now(UTC)
            db.commit()

        # 1. Load dataset (reconstitute from DB if missing on disk after server restart)
        dataset_path = job_config.get("dataset_path", "")
        dataset_id = job_config.get("dataset_id")
        dataset_record = None
        if dataset_id:
            dataset_record = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()

        dataset_size_sig = int(dataset_record.size_bytes or 0) if dataset_record else (
            os.path.getsize(dataset_path) if os.path.exists(dataset_path) else 0
        )
        prep_config = dict(job_config["preprocessing_config"])
        seed = int(job_config.get("random_seed", 42))
        prep_config["random_seed"] = seed
        deep_model = job_config["model_id"] in {"pytorch_mlp", "tabnet", "ft_transformer"}

        cache_key = _prep_cache_key(
            str(dataset_id or dataset_path),
            dataset_size_sig,
            job_config["target_column"],
            job_config["task_type"],
            prep_config,
            seed,
        )
        cached_prep = None
        if not LIGHT_MODE:
            with _PREP_CACHE_LOCK:
                if cache_key in _PREP_CACHE:
                    cached_prep = _PREP_CACHE[cache_key]

        _check_cancelled()
        if cached_prep is not None:
            _update_job(job_id, progress=25, message="Reusing cached preprocessing...")
            prep_result = cached_prep
            job_config["dataset_rows"] = prep_result.get("n_train", 0) + prep_result.get("n_test", 0)
        else:
            if (not os.path.exists(dataset_path) or os.path.getsize(dataset_path) == 0) and dataset_record and dataset_record.file_content:
                Path(dataset_path).parent.mkdir(parents=True, exist_ok=True)
                with open(dataset_path, "wb") as f:
                    f.write(dataset_record.file_content)

            if os.path.exists(dataset_path):
                df = pd.read_csv(dataset_path, low_memory=False)
            elif dataset_record and dataset_record.file_content:
                df = pd.read_csv(io.BytesIO(dataset_record.file_content), low_memory=False)
            else:
                raise FileNotFoundError(f"Dataset file could not be found at {dataset_path}")

            job_config["dataset_rows"] = len(df)
            try:
                torch_module = get_torch() if deep_model else None
            except Exception:
                torch_module = None
            use_cuda = bool(torch_module and torch_module.cuda.is_available())

            # Sampling for Light Mode or Huge Datasets (>100k)
            if LIGHT_MODE and len(df) > MAX_TRAIN_ROWS:
                orig_len = len(df)
                if job_config["task_type"] == "time_series":
                    df = df.tail(MAX_TRAIN_ROWS)
                elif job_config["task_type"] in ("binary_classification", "multiclass_classification"):
                    from sklearn.model_selection import train_test_split
                    target_col = job_config.get("target_column")
                    try:
                        df, _ = train_test_split(
                            df,
                            train_size=MAX_TRAIN_ROWS,
                            stratify=df[target_col] if target_col in df.columns else None,
                            random_state=seed,
                        )
                    except Exception:
                        df = df.sample(MAX_TRAIN_ROWS, random_state=seed)
                else:
                    df = df.sample(MAX_TRAIN_ROWS, random_state=seed)
                _update_job(
                    job_id,
                    warning=f"Light mode: dataset sampled from {orig_len} to {len(df)} rows for memory safety.",
                    message=f"Dataset sampled to {len(df)} rows (light mode).",
                )
            elif not LIGHT_MODE and len(df) > 100_000 and (not deep_model or not use_cuda):
                if job_config["task_type"] == "time_series":
                    df = df.tail(100_000)
                else:
                    df = df.sample(100_000, random_state=seed)
                if deep_model:
                    device = "cuda" if use_cuda else "cpu"
                    epochs = int(job_config.get("model_config", {}).get("max_epochs", 50))
                    estimate = max(1, int(np.ceil(100_000 * epochs / 500_000)))
                    _update_job(
                        job_id,
                        message=f"CPU deep-model training sampled data to 100,000 rows; estimated time about {estimate} min.",
                        warning=f"Dataset exceeded 100,000 rows; CPU training is sampled to 100,000 rows. Estimated training time: about {estimate} min.",
                        device=device,
                    )
                else:
                    _update_job(job_id, message="Dataset sampled to 100,000 rows for training.")

            _check_cancelled()
            _update_job(job_id, progress=15, message="Preprocessing data...")

            # 2. Preprocess
            prep_result = build_preprocessing_pipeline(
                df,
                job_config["target_column"],
                job_config["task_type"],
                prep_config,
            )
            if not LIGHT_MODE and not prep_result.get("warnings"):
                with _PREP_CACHE_LOCK:
                    if len(_PREP_CACHE) >= _MAX_PREP_CACHE and _PREP_CACHE_ORDER:
                        oldest = _PREP_CACHE_ORDER.pop(0)
                        _PREP_CACHE.pop(oldest, None)
                    _PREP_CACHE[cache_key] = prep_result
                    _PREP_CACHE_ORDER.append(cache_key)

        X_train = prep_result["X_train"]
        X_test = prep_result["X_test"]
        y_train = prep_result["y_train"]
        y_test = prep_result["y_test"]
        feature_names = prep_result["feature_names"]
        class_names = prep_result["class_names"]
        preprocessor = prep_result["preprocessor"]
        label_encoder = prep_result["label_encoder"]

        _check_cancelled()

        model_config = job_config["model_config"].copy()
        model_config["random_seed"] = seed

        # Reproducible model-specific sampling for KNN on large datasets (> MAX_KNN_TRAIN_ROWS)
        # without reducing training data for other models or changing the evaluation test split.
        sampling_info: Dict[str, Any] = {
            "applied": False,
            "model_id": job_config["model_id"],
            "original_train_rows": int(len(X_train)),
            "samples_used": int(len(X_train)),
            "strategy": "full_training_set",
            "seed": seed,
            "reason": None,
        }
        knn_sampled = False
        if job_config["model_id"] == "knn":
            try:
                knn_limit = max(100, int(model_config.get("max_train_rows") or MAX_KNN_TRAIN_ROWS))
            except (TypeError, ValueError):
                knn_limit = MAX_KNN_TRAIN_ROWS
            if len(X_train) > knn_limit:
                original_train_rows = int(len(X_train))
                task_t = job_config["task_type"]
                if task_t in ("binary_classification", "multiclass_classification"):
                    from sklearn.model_selection import train_test_split
                    try:
                        sample_idx, _ = train_test_split(
                            np.arange(original_train_rows),
                            train_size=knn_limit,
                            stratify=y_train,
                            random_state=seed,
                        )
                        strategy = "stratified"
                    except ValueError:
                        sample_idx = np.random.RandomState(seed).choice(
                            original_train_rows, size=knn_limit, replace=False
                        )
                        strategy = "random_fallback"
                elif task_t == "time_series":
                    sample_idx = np.arange(original_train_rows - knn_limit, original_train_rows)
                    strategy = "chronological_tail"
                else:
                    sample_idx = np.sort(
                        np.random.RandomState(seed).choice(
                            original_train_rows, size=knn_limit, replace=False
                        )
                    )
                    strategy = "random"
                X_train = X_train[sample_idx]
                y_train = y_train[sample_idx]
                knn_sampled = True
                note = (
                    f"KNN used reproducible {strategy} sampling: {len(X_train):,} of "
                    f"{original_train_rows:,} training rows (limit: {knn_limit:,}); "
                    f"evaluated on full {len(X_test):,}-row test set."
                )
                sampling_info = {
                    "applied": True,
                    "model_id": "knn",
                    "original_train_rows": original_train_rows,
                    "samples_used": int(len(X_train)),
                    "max_train_rows": knn_limit,
                    "strategy": strategy,
                    "seed": seed,
                    "reason": note,
                }
                _update_job(job_id, warning=note, sampling_info=sampling_info)

        _update_job(job_id, progress=30, message="Training model...", sampling_info=sampling_info)

        # 3. Build and train model
        model = build_model(job_config["model_id"], job_config["task_type"], model_config)

        model, best_params, best_cv_score, tuning_trials = _run_tuning(
            model, job_config["model_id"], job_config["task_type"], model_config,
            X_train, y_train, job_config, job_id,
        )

        # Use 20% of train as validation for neural early stopping; classical models without
        # early stopping (like sampled KNN) can train on the full selected training rows.
        if job_config["model_id"] in {"pytorch_mlp", "tabnet", "ft_transformer"}:
            val_size = 0.2
            n_val = max(1, int(len(X_train) * val_size))
            X_val = X_train[-n_val:]
            y_val = y_train[-n_val:]
            X_tr = X_train[:-n_val]
            y_tr = y_train[:-n_val]
        elif knn_sampled:
            X_val, y_val = None, None
            X_tr, y_tr = X_train, y_train
        else:
            val_size = 0.2
            n_val = max(1, int(len(X_train) * val_size))
            X_val = X_train[-n_val:]
            y_val = y_train[-n_val:]
            X_tr = X_train[:-n_val]
            y_tr = y_train[:-n_val]

        def progress_cb(epoch, total, loss, validation_score=None):
            _check_cancelled()
            pct = 30 + int(50 * epoch / total)
            row = {
                "epoch": epoch,
                "train_loss": float(loss),
                "val_loss": float(validation_score) if validation_score is not None and job_config["task_type"] in ("regression", "time_series") else None,
                "val_score": float(validation_score) if validation_score is not None else None,
            }
            current = get_job(job_id) or {}
            history = [*current.get("training_history", []), row]
            validation_text = f", validation={validation_score:.4f}" if validation_score is not None else ""
            _update_job(
                job_id, progress=pct,
                message=f"Training epoch {epoch}/{total}, loss={loss:.4f}{validation_text}",
                training_history=history,
            )

        _check_cancelled()
        if deep_model:
            dev = getattr(model, "device", "cpu")
            _update_job(job_id, device=str(dev) if dev is not None else "cpu")
            fit_result = model.fit(X_tr, y_tr, X_val, y_val, progress_callback=progress_cb)
        else:
            fit_result = model.fit(X_tr, y_tr)

        _check_cancelled()
        train_duration = fit_result["train_duration_s"]
        training_history = fit_result.get("training_history", [])

        _update_job(job_id, progress=80, message="Evaluating model...")

        # 4. Evaluate
        t_infer = time.time()
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        infer_duration = time.time() - t_infer

        metrics = compute_metrics(y_test, y_pred, y_proba, job_config["task_type"], class_names)
        forecast_data = None
        if prep_result.get("is_time_series"):
            forecast_data = [
                {"date": date, "actual": float(actual), "forecast": float(forecast)}
                for date, actual, forecast in zip(prep_result["test_dates"], y_test, y_pred)
            ]

        _check_cancelled()
        _update_job(job_id, progress=88, message="Computing feature importance...")

        # 5. Feature importance (guarded, fast LinearExplainer / TreeExplainer)
        try:
            importance_result = compute_model_importances(
                model, X_train, X_test, y_test, feature_names, job_config["task_type"],
                allow_slow_shap=False,
            )
        except Exception:
            importance_result = {"method": "unavailable", "importances": [], "fallback_used": True}

        _check_cancelled()
        _update_job(job_id, progress=93, message="Saving model artifact...")

        # 6. Save artifacts
        artifact_dir = ARTIFACTS_DIR / job_id
        artifact_dir.mkdir(parents=True, exist_ok=True)

        model_path = str(artifact_dir / "model.pkl")
        if job_config["model_id"] == "pytorch_mlp":
            model.save(str(artifact_dir / "model.pt"))
            model_path = str(artifact_dir / "model.pt")
        else:
            model.save(model_path)

        joblib.dump(preprocessor, str(artifact_dir / "preprocessor.pkl"))
        if label_encoder:
            joblib.dump(label_encoder, str(artifact_dir / "label_encoder.pkl"))

        meta = {
            "experiment_id": job_id,
            "model_id": job_config["model_id"],
            "task_type": job_config["task_type"],
            "target_column": job_config["target_column"],
            "feature_names": feature_names,
            "input_feature_cols": prep_result["input_feature_cols"],
            "class_names": class_names,
            "model_type": job_config["model_id"] if deep_model else "sklearn",
            "device": str(getattr(model, "device", "cpu")),
        }
        with open(str(artifact_dir / "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        # Check model size for DB persistence (max 20MB)
        max_model_bytes = MAX_MODEL_SIZE_MB * 1024 * 1024
        model_size = Path(model_path).stat().st_size
        model_persisted = model_size <= max_model_bytes

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(str(artifact_dir / "meta.json"), arcname="meta.json")
            zf.write(str(artifact_dir / "preprocessor.pkl"), arcname="preprocessor.pkl")
            if (artifact_dir / "label_encoder.pkl").exists():
                zf.write(str(artifact_dir / "label_encoder.pkl"), arcname="label_encoder.pkl")
            if model_persisted:
                zf.write(model_path, arcname=Path(model_path).name)

        artifact_bytes = zip_buffer.getvalue()

        # 7. Persist to DB
        exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == job_id).first()
        if exp:
            exp.metrics = metrics
            exp.train_duration_s = round(train_duration, 3)
            exp.inference_duration_s = round(infer_duration, 4)
            exp.n_features = int(X_train.shape[1])
            exp.n_train_rows = int(len(X_tr)) if knn_sampled else int(len(X_train))
            exp.n_test_rows = int(len(X_test))
            exp.sampling_info = sampling_info
            exp.status = "completed"
            exp.artifact_path = str(artifact_dir)
            exp.artifact_data = artifact_bytes
            if not model_persisted:
                exp.error_message = "model not persisted, retrain to predict"
                _update_job(
                    job_id,
                    warning=f"Model exceeds {MAX_MODEL_SIZE_MB} MB limit; metrics saved but model artifact was not persisted to database.",
                )
            exp.training_history = training_history
            exp.best_params = best_params or None
            exp.best_cv_score = best_cv_score
            exp.tuning_trials = tuning_trials or None
            exp.forecast_data = forecast_data

            try:
                from app.api.reports import _build_html_report
                from app.api.experiments import _serialize_experiment
                exp.report_html = _build_html_report(exp)
                exp.report_json = _serialize_experiment(exp)
            except Exception:
                pass

            db.commit()
            enforce_user_quota(exp.owner_id, db)

        _update_job(
            job_id,
            status="completed",
            progress=100,
            finished_at=time.time(),
            message="Training complete!",
            metrics=metrics,
            importance=importance_result,
            training_history=training_history,
            device=str(getattr(model, "device", "cpu")),
            n_features=int(X_train.shape[1]),
            n_train=int(len(X_tr)) if knn_sampled else int(len(X_train)),
            n_test=int(len(X_test)),
            train_duration_s=round(train_duration, 3),
            best_params=best_params,
            best_cv_score=best_cv_score,
            tuning_trials=tuning_trials,
            forecast_data=forecast_data,
            sampling_info=sampling_info,
        )

    except JobCancelledError as exc:
        _update_job(job_id, status="cancelled", progress=0, finished_at=time.time(), message=str(exc))
        try:
            db.rollback()
            exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == job_id).first()
            if exp:
                exp.status = "cancelled"
                exp.error_message = str(exc)
                db.commit()
        except Exception:
            db.rollback()
    except Exception as e:
        err_msg = traceback.format_exc()
        _update_job(job_id, status="failed", progress=0, finished_at=time.time(), message=str(e), error=err_msg)
        try:
            db.rollback()
            exp = db.query(ExperimentRecord).filter(ExperimentRecord.id == job_id).first()
            if exp:
                exp.status = "failed"
                exp.error_message = str(e)
                db.commit()
        except Exception:
            db.rollback()
    finally:
        try:
            del model, X_train, X_test, y_train, y_test, df
        except Exception:
            pass
        gc.collect()
        db.close()


def run_training_job(experiment_id: str, job_config: Dict[str, Any]):
    """Enqueue a training job for FIFO background execution."""
    job_id = experiment_id
    now = time.time()
    cancel_event = threading.Event()
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "pending",
            "progress": 0,
            "message": "Queued...",
            "experiment_id": experiment_id,
            "model_id": job_config.get("model_id"),
            "queued_at": now,
            "queued_at_iso": datetime.now(UTC).isoformat(),
            "started_at": now,
            "last_heartbeat_at": now,
            "_cancel_event": cancel_event,
            "_managed": True,
        }
        _queue_order.append(job_id)
        pos = _get_queue_position_locked(job_id)
        if _active_job_ids:
            _jobs[job_id]["message"] = f"Waiting in queue (#{pos})..."
    _ensure_workers_started()
    _job_queue.put((job_id, job_config))
    return job_id
