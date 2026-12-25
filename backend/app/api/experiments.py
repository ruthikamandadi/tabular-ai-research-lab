"""
Experiment creation, tracking, results, and explainability endpoints.
"""
import hashlib
import io
import uuid
import json
import zipfile
import joblib
import numpy as np
import pandas as pd
import time
import math
import logging
from datetime import UTC
from pathlib import Path

from fastapi import APIRouter, HTTPException, Depends, Query, Request
from pydantic import AliasChoices, BaseModel, Field
from sqlalchemy.orm import Session, defer

from app.core.database import get_db, ExperimentRecord, DatasetRecord
from app.core.auth import request_user_id, require_authenticated_user
from app.core.datetime_utils import parse_datetime

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/experiments",
    tags=["experiments"],
    dependencies=[Depends(require_authenticated_user)],
)


def _sanitize_for_json(value):
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(x) for x in value]
    if isinstance(value, np.generic):
        return _sanitize_for_json(value.item())
    if isinstance(value, np.ndarray):
        return [_sanitize_for_json(x) for x in value.tolist()]
    if hasattr(value, "__class__") and "device" in value.__class__.__name__.lower():
        return str(value)
    return value


class ExperimentCreate(BaseModel):
    dataset_id: str
    target_column: str
    task_type: str
    model_id: str
    hyperparameters: dict = Field(
        default_factory=dict,
        validation_alias=AliasChoices("model_config", "hyperparameters"),
    )
    preprocessing_config: dict = Field(default_factory=dict)
    random_seed: int = 42


@router.get("/models/available")
def get_models():
    from app.models.model_factory import get_available_models

    return get_available_models()


@router.post("")
def create_experiment(body: ExperimentCreate, request: Request, db: Session = Depends(get_db)):
    # Validate dataset
    owner_id = request_user_id(request)
    dataset = db.query(DatasetRecord).filter(
        DatasetRecord.id == body.dataset_id,
        DatasetRecord.owner_id == owner_id,
    ).first()
    if not dataset:
        raise HTTPException(404, "Dataset not found.")

    # Validate task type
    valid_tasks = ["binary_classification", "multiclass_classification", "regression", "time_series"]
    if body.task_type not in valid_tasks:
        raise HTTPException(400, f"task_type must be one of: {valid_tasks}")

    # Validate target column & task type compatibility BEFORE queuing preprocessing/training
    dataset_cols = list(dataset.columns or [])
    if dataset_cols and body.target_column not in dataset_cols:
        raise HTTPException(400, f"Target column '{body.target_column}' not found in dataset '{dataset.name}'.")

    from app.api.datasets import _validate_target
    try:
        dataset_file = Path(dataset.filepath)
        if (not dataset_file.exists() or dataset_file.stat().st_size == 0) and dataset.file_content:
            dataset_file.parent.mkdir(parents=True, exist_ok=True)
            dataset_file.write_bytes(dataset.file_content)

        if body.task_type == "time_series":
            date_column = body.preprocessing_config.get("time_series_date_column")
            if not date_column:
                raise HTTPException(400, "Choose a date column for time-series forecasting.")
            if date_column == body.target_column:
                raise HTTPException(400, "The time-series date column and target column must be different.")
            cols_to_read = [date_column, body.target_column]
        else:
            cols_to_read = [body.target_column]

        try:
            if dataset_file.exists():
                frame = pd.read_csv(dataset_file, usecols=cols_to_read, low_memory=False)
            elif dataset.file_content:
                frame = pd.read_csv(io.BytesIO(dataset.file_content), usecols=cols_to_read, low_memory=False)
            else:
                raise FileNotFoundError("Dataset file could not be found.")
        except ValueError as exc:
            raise HTTPException(400, f"Target or date column is not present in the dataset: {exc}") from exc

        _validate_target(frame, body.target_column, body.task_type)

        if body.task_type == "time_series":
            date_column = body.preprocessing_config.get("time_series_date_column")
            if not pd.api.types.is_numeric_dtype(frame[body.target_column]):
                raise HTTPException(400, "Time-series target must be numeric.")
            parsed_dates = parse_datetime(frame[date_column])
            if parsed_dates.isna().any():
                raise HTTPException(400, f"Date column '{date_column}' contains invalid or missing dates.")
            if not parsed_dates.is_monotonic_increasing:
                raise HTTPException(400, f"Date column '{date_column}' must be sorted in ascending chronological order.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, f"Could not validate dataset target/task configuration: {exc}") from exc

    # Validate model for task
    from app.models.model_factory import get_available_models

    available = get_available_models()
    model_info = next((m for m in available if m["id"] == body.model_id), None)
    if not model_info:
        raise HTTPException(400, f"Unknown model: {body.model_id}")
    if model_info.get("disabled"):
        raise HTTPException(400, model_info.get("disabled_reason") or f"Model '{body.model_id}' is disabled.")
    if body.task_type not in model_info["tasks"]:
        raise HTTPException(400, f"Model '{body.model_id}' does not support task '{body.task_type}'.")

    # Prevent accidental duplicate active training jobs with the exact same configuration
    active_candidates = (
        db.query(ExperimentRecord)
        .filter(
            ExperimentRecord.owner_id == owner_id,
            ExperimentRecord.dataset_id == body.dataset_id,
            ExperimentRecord.target_column == body.target_column,
            ExperimentRecord.task_type == body.task_type,
            ExperimentRecord.model_name == model_info["name"],
            ExperimentRecord.status.in_(["pending", "running"]),
        )
        .all()
    )
    for active in active_candidates:
        if (
            (active.model_config or {}) == (body.hyperparameters or {})
            and (active.preprocessing_config or {}) == (body.preprocessing_config or {})
            and active.random_seed == body.random_seed
        ):
            return {
                "experiment_id": active.id,
                "status": active.status,
                "message": "Training already in progress.",
                "deduplicated": True,
            }

    experiment_id = str(uuid.uuid4())

    exp = ExperimentRecord(
        id=experiment_id,
        owner_id=owner_id,
        dataset_id=body.dataset_id,
        dataset_name=dataset.name,
        target_column=body.target_column,
        task_type=body.task_type,
        model_name=model_info["name"],
        model_config=body.hyperparameters,
        preprocessing_config=body.preprocessing_config,
        train_size=1.0 - body.preprocessing_config.get("test_size", 0.2),
        test_size=body.preprocessing_config.get("test_size", 0.2),
        random_seed=body.random_seed,
        status="pending",
    )
    db.add(exp)
    db.commit()

    # Start background job
    job_config = {
        "dataset_path": dataset.filepath,
        "dataset_id": body.dataset_id,
        "target_column": body.target_column,
        "task_type": body.task_type,
        "model_id": body.model_id,
        "model_config": body.hyperparameters,
        "preprocessing_config": body.preprocessing_config,
        "random_seed": body.random_seed,
        "experiment_id": experiment_id,
    }
    from app.experiments.runner import run_training_job

    run_training_job(experiment_id, job_config)

    return {"experiment_id": experiment_id, "status": "pending", "message": "Training started."}


@router.get("")
def list_experiments(request: Request, db: Session = Depends(get_db)):
    records = (
        db.query(ExperimentRecord)
        .options(
            defer(ExperimentRecord.artifact_data),
            defer(ExperimentRecord.report_html),
            defer(ExperimentRecord.report_json),
            defer(ExperimentRecord.explanation_data),
        )
        .filter(ExperimentRecord.owner_id == request_user_id(request))
        .order_by(ExperimentRecord.created_at.desc())
        .all()
    )
    return [_serialize_experiment(r) for r in records]


@router.get("/{experiment_id}")
def get_experiment(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    record = (
        db.query(ExperimentRecord)
        .options(
            defer(ExperimentRecord.artifact_data),
            defer(ExperimentRecord.report_html),
            defer(ExperimentRecord.report_json),
            defer(ExperimentRecord.explanation_data),
        )
        .filter(
            ExperimentRecord.id == experiment_id,
            ExperimentRecord.owner_id == request_user_id(request),
        )
        .first()
    )
    if not record:
        raise HTTPException(404, "Experiment not found.")
    return _serialize_experiment(record)


@router.get("/{experiment_id}/status")
def get_experiment_status(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    owner_id = request_user_id(request)
    record = (
        db.query(ExperimentRecord)
        .options(
            defer(ExperimentRecord.artifact_data),
            defer(ExperimentRecord.report_html),
            defer(ExperimentRecord.report_json),
            defer(ExperimentRecord.explanation_data),
        )
        .filter(
            ExperimentRecord.id == experiment_id,
            ExperimentRecord.owner_id == owner_id,
        )
        .first()
    )
    if not record:
        raise HTTPException(404, "Experiment not found.")

    from app.experiments.runner import (
        check_and_mark_stale_job,
        get_job,
        get_process_boot_time,
    )

    try:
        stale_job = check_and_mark_stale_job(experiment_id)
        if stale_job is not None:
            record.status = "failed"
            record.error_message = stale_job.get("error") or "Training job became unresponsive."
            db.commit()

        job = get_job(experiment_id)
        if job:
            status = job.get("status") or record.status or "pending"
            progress = job.get("progress")
            if progress is None:
                progress = 100 if status == "completed" else 0

            started_at = job.get("started_at")
            if status == "completed" and record.train_duration_s is not None:
                elapsed_seconds = round(record.train_duration_s, 1)
            elif job.get("finished_at") and isinstance(started_at, (int, float)):
                elapsed_seconds = round(max(0.0, job["finished_at"] - started_at), 1)
            elif isinstance(started_at, (int, float)):
                elapsed_seconds = round(max(0.0, time.time() - started_at), 1)
            elif record.train_duration_s is not None:
                elapsed_seconds = round(record.train_duration_s, 1)
            else:
                elapsed_seconds = None

            message = job.get("message")
            if not message:
                if status == "completed":
                    message = "Training complete!"
                elif status == "skipped":
                    message = record.error_message or "Model was skipped."
                elif status == "cancelled":
                    message = record.error_message or "Training cancelled."
                elif status and str(status).startswith("failed"):
                    message = record.error_message or "Training failed."
                else:
                    message = "Queued..."

            error = job.get("error") or (record.error_message if status in ("failed", "skipped", "cancelled") or (status and str(status).startswith("failed")) else None)
            metrics = job.get("metrics") or record.metrics
            device_val = job.get("device")
            if device_val is None:
                device_val = (record.model_config or {}).get("device")
            device_str = str(device_val) if device_val is not None else None
            sampling_info = job.get("sampling_info") or record.sampling_info
            warning = job.get("warning") or (
                sampling_info.get("reason")
                if isinstance(sampling_info, dict) and sampling_info.get("applied")
                else None
            )

            response_data = {
                "experiment_id": experiment_id,
                "model_id": job.get("model_id"),
                "model_name": record.model_name,
                "status": status,
                "progress": progress,
                "queue_position": job.get("queue_position"),
                "started_at": job.get("started_at_iso") or job.get("queued_at_iso") or (record.created_at.isoformat() if record.created_at else None),
                "elapsed_seconds": elapsed_seconds,
                "train_duration_s": job.get("train_duration_s") or record.train_duration_s,
                "message": message,
                "metrics": metrics,
                "error": error,
                "training_history": job.get("training_history") or record.training_history or [],
                "device": device_str,
                "warning": warning,
                "best_params": job.get("best_params") or record.best_params,
                "best_cv_score": job.get("best_cv_score") if job.get("best_cv_score") is not None else record.best_cv_score,
                "tuning_trials": job.get("tuning_trials") or record.tuning_trials,
                "sampling_info": sampling_info,
            }
            return _sanitize_for_json(response_data)

        # Fall back to DB; if row was left pending/running before this server booted, mark interrupted
        if record.status in ("pending", "running") and record.created_at is not None:
            created = record.created_at.replace(tzinfo=UTC) if record.created_at.tzinfo is None else record.created_at
            if created < get_process_boot_time():
                record.status = "failed: server restarted"
                record.error_message = "Training was interrupted. Please try again with fewer rows."
                db.commit()

        status = record.status or "pending"
        is_failed = bool(status and str(status).startswith("failed"))
        progress = 100 if status in ("completed", "skipped") else 0
        elapsed_seconds = round(record.train_duration_s, 1) if record.train_duration_s is not None else None
        message = (
            record.error_message if (is_failed or status in ("skipped", "cancelled"))
            else ("Training complete!" if status == "completed" else "Queued...")
        )
        device_val = (record.model_config or {}).get("device")
        sampling_info = record.sampling_info
        warning = (
            sampling_info.get("reason")
            if isinstance(sampling_info, dict) and sampling_info.get("applied")
            else None
        )

        response_data = {
            "experiment_id": experiment_id,
            "model_name": record.model_name,
            "status": status,
            "progress": progress,
            "queue_position": None,
            "started_at": record.created_at.isoformat() if record.created_at else None,
            "elapsed_seconds": elapsed_seconds,
            "train_duration_s": record.train_duration_s,
            "message": message,
            "metrics": record.metrics,
            "error": record.error_message if (is_failed or status in ("skipped", "cancelled")) else None,
            "training_history": record.training_history or [],
            "device": str(device_val) if device_val is not None else None,
            "warning": warning,
            "best_params": record.best_params,
            "best_cv_score": record.best_cv_score,
            "tuning_trials": record.tuning_trials,
            "sampling_info": sampling_info,
        }
        return _sanitize_for_json(response_data)
    except Exception as exc:
        logger.exception("Error preparing experiment status for %s", experiment_id)
        raise HTTPException(500, f"Could not retrieve status for experiment {experiment_id}: {exc}") from exc


@router.post("/{experiment_id}/cancel")
def cancel_experiment(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    owner_id = request_user_id(request)
    record = db.query(ExperimentRecord).filter(
        ExperimentRecord.id == experiment_id,
        ExperimentRecord.owner_id == owner_id,
    ).first()
    if not record:
        raise HTTPException(404, "Experiment not found.")

    from app.experiments.runner import cancel_job

    cancelled, new_state = cancel_job(experiment_id)
    if not cancelled:
        # If orphaned in DB as pending/running, cancel DB record directly
        if record.status in ("pending", "running"):
            record.status = "cancelled"
            record.error_message = "Training cancelled by user."
            db.commit()
            return {"experiment_id": experiment_id, "status": "cancelled", "message": "Training cancelled."}
        return {"experiment_id": experiment_id, "status": record.status, "message": f"Experiment is already {record.status}."}

    if new_state == "cancelled":
        record.status = "cancelled"
        record.error_message = "Training cancelled by user."
        db.commit()
    return {"experiment_id": experiment_id, "status": new_state, "message": "Cancellation requested."}


@router.get("/{experiment_id}/results")
def get_experiment_results(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    record = db.query(ExperimentRecord).filter(
        ExperimentRecord.id == experiment_id,
        ExperimentRecord.owner_id == request_user_id(request),
    ).first()
    if not record:
        raise HTTPException(404, "Experiment not found.")
    if record.status != "completed":
        raise HTTPException(400, f"Experiment status is '{record.status}', not completed.")
    return _sanitize_for_json({
        "metrics": record.metrics,
        "training_history": record.training_history,
        "n_features": record.n_features,
        "n_train_rows": record.n_train_rows,
        "n_test_rows": record.n_test_rows,
        "train_duration_s": record.train_duration_s,
        "inference_duration_s": record.inference_duration_s,
        "forecast_data": record.forecast_data,
        "sampling_info": record.sampling_info,
        "best_params": record.best_params,
        "best_cv_score": record.best_cv_score,
    })


@router.get("/{experiment_id}/explanations")
def get_explanations(
    experiment_id: str,
    request: Request,
    refresh: bool = False,
    n_repeats: int = Query(3, ge=1, le=10),
    max_samples: int = Query(500, ge=20, le=2000),
    db: Session = Depends(get_db),
):
    owner_id = request_user_id(request)
    record = db.query(ExperimentRecord).filter(
        ExperimentRecord.id == experiment_id,
        ExperimentRecord.owner_id == owner_id,
    ).first()
    if not record:
        raise HTTPException(404, "Experiment not found.")
    if record.status != "completed":
        raise HTTPException(
            400,
            f"Experiment status is '{record.status}'; explanations require a completed experiment.",
        )
    if record.error_message == "model not persisted, retrain to predict":
        raise HTTPException(400, "Model not persisted, retrain to predict.")

    from app.core.config import ARTIFACTS_DIR
    from app.explainability.importance import (
        build_importance_interpretation,
        compute_model_importances,
        select_representative_indices,
    )

    artifact_dir = Path(record.artifact_path or (ARTIFACTS_DIR / experiment_id))
    meta_path = artifact_dir / "meta.json"
    if (not meta_path.exists() or not (artifact_dir / "preprocessor.pkl").exists()) and record.artifact_data:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(io.BytesIO(record.artifact_data)) as zf:
                zf.extractall(artifact_dir)
        except Exception as exc:
            logger.exception("Failed restoring artifacts for experiment %s", experiment_id)
            raise HTTPException(500, f"Failed to restore model artifacts from database: {exc}")

    if not meta_path.exists():
        logger.warning("Artifact metadata missing for experiment %s", experiment_id)
        raise HTTPException(400, "Artifact metadata is missing or corrupted. Please retrain the model.")

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception as exc:
        logger.exception("Corrupted meta.json for experiment %s", experiment_id)
        raise HTTPException(400, f"Model metadata is corrupted: {exc}") from exc

    model_file = "model.pt" if meta.get("model_type") == "pytorch_mlp" else "model.pkl"
    model_path = artifact_dir / model_file
    preprocessor_path = artifact_dir / "preprocessor.pkl"
    if not model_path.exists() or not preprocessor_path.exists():
        raise HTTPException(400, "Saved model or preprocessing pipeline is missing. Please retrain to explain.")

    try:
        model_stat = model_path.stat()
        sig_payload = {
            "experiment_id": record.id,
            "dataset_id": record.dataset_id,
            "model_name": record.model_name,
            "model_config": record.model_config or {},
            "preprocessing_config": record.preprocessing_config or {},
            "target_column": record.target_column,
            "task_type": record.task_type,
            "n_features": record.n_features,
            "model_mtime": model_stat.st_mtime_ns,
            "model_size": model_stat.st_size,
            "n_repeats": n_repeats,
            "max_samples": max_samples,
        }
        cache_signature = hashlib.sha256(
            json.dumps(sig_payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
    except Exception:
        cache_signature = ""

    cache_file = artifact_dir / "explanations.json"
    if not refresh and cache_signature:
        cached = record.explanation_data
        if (not cached or not isinstance(cached, dict)) and cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cached = json.load(f)
            except Exception:
                cached = None
        if (
            isinstance(cached, dict)
            and cached.get("cache_signature") == cache_signature
            and cached.get("importances")
        ):
            return {**cached, "cached": True}

    # Load model and preprocessor
    try:
        preprocessor = joblib.load(str(preprocessor_path))
        from app.models.model_factory import load_model_wrapper

        model = load_model_wrapper(
            str(model_path),
            meta.get("model_type", "sklearn"),
        )
    except (RuntimeError, OSError, ModuleNotFoundError, ImportError) as e:
        logger.warning("Optional dependency or artifact load error for %s: %s", experiment_id, e)
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        logger.exception("Failed to load model artifacts for %s", experiment_id)
        raise HTTPException(500, f"Failed to load saved model artifacts: {e}") from e

    # Load dataset
    dataset = db.query(DatasetRecord).filter(
        DatasetRecord.id == record.dataset_id,
        DatasetRecord.owner_id == owner_id,
    ).first()
    if not dataset:
        raise HTTPException(404, "Original dataset not found.")

    dataset_file = Path(dataset.filepath)
    if not dataset_file.exists() and dataset.file_content:
        dataset_file.parent.mkdir(parents=True, exist_ok=True)
        dataset_file.write_bytes(dataset.file_content)

    try:
        if dataset_file.exists():
            df = pd.read_csv(str(dataset_file), low_memory=False)
        elif dataset.file_content:
            df = pd.read_csv(io.BytesIO(dataset.file_content), low_memory=False)
        else:
            raise HTTPException(404, "Original dataset file not found.")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed reading dataset for experiment %s", experiment_id)
        raise HTTPException(400, f"Could not read source dataset: {exc}") from exc

    if record.target_column not in df.columns:
        raise HTTPException(
            400,
            f"Target column '{record.target_column}' no longer exists in dataset '{dataset.filename}'.",
        )

    input_cols = meta.get("input_feature_cols", [])
    missing_cols = [c for c in input_cols if c not in df.columns]
    if missing_cols and record.task_type == "time_series":
        try:
            from app.preprocessing.pipeline import _prepare_time_series_frame
            df = _prepare_time_series_frame(
                df,
                record.target_column,
                record.preprocessing_config or {},
            )
            missing_cols = [c for c in input_cols if c not in df.columns]
        except Exception as exc:
            logger.warning("Time-series frame preparation failed for %s: %s", experiment_id, exc)

    if missing_cols:
        raise HTTPException(
            400,
            f"Dataset columns do not match saved preprocessing schema (missing: {', '.join(missing_cols[:5])}).",
        )

    work_df = df
    if record.task_type not in ("regression", "time_series"):
        work_df = work_df.loc[work_df[record.target_column].notna()]
    if len(work_df) == 0:
        raise HTTPException(400, "No valid rows available in dataset to compute explanations.")

    raw_target = work_df[record.target_column]
    y_for_sampling = (
        raw_target if (pd.api.types.is_numeric_dtype(raw_target) or pd.api.types.is_bool_dtype(raw_target))
        else raw_target.astype(str).str.strip()
    )
    sample_idx = select_representative_indices(
        len(work_df),
        y_for_sampling.to_numpy(),
        record.task_type,
        max_samples=max_samples,
        random_state=42,
    )
    sample_df = work_df.iloc[sample_idx]

    try:
        X = sample_df[input_cols]
        X_transformed = preprocessor.transform(X)
    except Exception as exc:
        logger.exception("Preprocessing transform failed during explanation for %s", experiment_id)
        raise HTTPException(400, f"Preprocessing mismatch while transforming explanation rows: {exc}") from exc

    target = sample_df[record.target_column]
    if record.task_type not in ("regression", "time_series"):
        le_path = artifact_dir / "label_encoder.pkl"
        if le_path.exists():
            le = joblib.load(str(le_path))
            cleaned_target = (
                target if (pd.api.types.is_numeric_dtype(target) or pd.api.types.is_bool_dtype(target))
                else target.astype(str).str.strip()
            )
            y = le.transform(cleaned_target.astype(str))
        else:
            y = target.values
    else:
        y = pd.to_numeric(target, errors="coerce").fillna(0).values

    feature_names = meta.get("feature_names", [f"f_{i}" for i in range(X_transformed.shape[1])])

    try:
        if meta.get("model_type") == "tabnet":
            attributions, _ = model.explain(X_transformed)
            mean_attributions = np.abs(np.asarray(attributions)).mean(axis=0)
            ranked_importances = [
                {
                    "feature": feature_names[index] if index < len(feature_names) else f"feature_{index}",
                    "importance": round(float(value), 6),
                    "method": "TabNet explain",
                }
                for index, value in enumerate(mean_attributions)
            ]
            ranked_importances.sort(key=lambda item: item["importance"], reverse=True)
            top_tabnet = ranked_importances[:30]
            importance = {
                "method": "TabNet explain",
                "importances": top_tabnet,
                "fallback_used": False,
                "samples_used": int(len(X_transformed)),
                "n_repeats": None,
                "feature_count": len(feature_names),
                "interpretation": build_importance_interpretation(
                    top_tabnet,
                    "TabNet explain",
                    model_name=record.model_name,
                    target_column=record.target_column,
                    samples_used=int(len(X_transformed)),
                ),
            }
        else:
            importance = compute_model_importances(
                model,
                X_transformed,
                X_transformed,
                y,
                feature_names,
                record.task_type,
                allow_slow_shap=True,
                n_repeats=n_repeats,
                max_samples=max_samples,
                random_state=42,
            )
            importance["interpretation"] = build_importance_interpretation(
                importance.get("importances", []),
                importance.get("method") or "permutation",
                model_name=record.model_name,
                target_column=record.target_column,
                samples_used=importance.get("samples_used"),
                n_repeats=importance.get("n_repeats"),
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed computing explanations for experiment %s", experiment_id)
        raise HTTPException(500, f"Failed to compute feature importance: {exc}") from exc

    payload = _sanitize_for_json({
        **importance,
        "experiment_id": record.id,
        "model_name": record.model_name,
        "dataset_name": dataset.filename,
        "target_column": record.target_column,
        "task_type": record.task_type,
        "raw_feature_count": len(input_cols),
        "feature_count": len(feature_names),
        "cached": False,
        "cache_signature": cache_signature,
    })

    try:
        record.explanation_data = payload
        db.commit()
    except Exception as exc:
        logger.warning("Could not persist cached explanations in DB for %s: %s", experiment_id, exc)
        db.rollback()

    try:
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(payload, f)
    except Exception as exc:
        logger.warning("Could not write explanation cache file for %s: %s", experiment_id, exc)

    return payload


@router.delete("/{experiment_id}")
def delete_experiment(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    record = db.query(ExperimentRecord).filter(
        ExperimentRecord.id == experiment_id,
        ExperimentRecord.owner_id == request_user_id(request),
    ).first()
    if not record:
        raise HTTPException(404, "Experiment not found.")
    db.delete(record)
    db.commit()
    return {"message": "Experiment deleted."}


def _serialize_experiment(r: ExperimentRecord) -> dict:
    return _sanitize_for_json({
        "id": r.id,
        "dataset_id": r.dataset_id,
        "dataset_name": r.dataset_name,
        "target_column": r.target_column,
        "task_type": r.task_type,
        "model_name": r.model_name,
        "model_config": r.model_config,
        "preprocessing_config": r.preprocessing_config,
        "train_size": r.train_size,
        "test_size": r.test_size,
        "random_seed": r.random_seed,
        "n_features": r.n_features,
        "n_train_rows": r.n_train_rows,
        "n_test_rows": r.n_test_rows,
        "metrics": r.metrics,
        "train_duration_s": r.train_duration_s,
        "inference_duration_s": r.inference_duration_s,
        "status": r.status,
        "error_message": r.error_message,
        "training_history": r.training_history,
        "forecast_data": r.forecast_data,
        "sampling_info": r.sampling_info,
        "best_params": r.best_params,
        "best_cv_score": r.best_cv_score,
        "created_at": r.created_at.isoformat() if r.created_at else None,
        "updated_at": r.updated_at.isoformat() if r.updated_at else None,
    })
