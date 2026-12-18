"""
Prediction endpoints: batch CSV prediction, single-row prediction, schema, and history.
"""
import io
import json
import logging
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.auth import request_user_id, require_authenticated_user
from app.core.config import ARTIFACTS_DIR
from app.core.database import DatasetRecord, ExperimentRecord, PredictionRecord, get_db
from app.core.datetime_utils import parse_datetime

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/models",
    tags=["predictions"],
    dependencies=[Depends(require_authenticated_user)],
)

_NULL_LIKE_STRINGS = {"", "none", "null", "nan", "na", "n/a"}


def _load_model_and_meta(experiment_id: str, owner_id: str, db: Session):
    record = db.query(ExperimentRecord).filter(
        ExperimentRecord.id == experiment_id,
        ExperimentRecord.owner_id == owner_id,
    ).first()
    if not record:
        raise HTTPException(404, "Experiment not found.")
    if record.status != "completed":
        raise HTTPException(400, "Experiment has not completed.")

    if record.error_message == "model not persisted, retrain to predict":
        raise HTTPException(400, "Model not persisted, retrain to predict.")

    artifact_dir = Path(record.artifact_path or (ARTIFACTS_DIR / experiment_id))
    meta_path = artifact_dir / "meta.json"

    # Reconstruct from DB if ephemeral disk was cleared after server restart
    if (not meta_path.exists() or not (artifact_dir / "preprocessor.pkl").exists()) and record.artifact_data:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(io.BytesIO(record.artifact_data)) as zf:
                zf.extractall(artifact_dir)
        except Exception as exc:
            logger.exception("Failed to extract model artifacts for %s", experiment_id)
            raise HTTPException(500, f"Failed to restore model artifacts from database: {exc}")

    if not meta_path.exists():
        raise HTTPException(400, "Artifact metadata missing. Retrain this model to regenerate artifacts.")

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    model_file = "model.pt" if meta.get("model_type") == "pytorch_mlp" else "model.pkl"
    if not (artifact_dir / model_file).exists():
        raise HTTPException(400, "Model not persisted, retrain to predict.")

    try:
        preprocessor = joblib.load(str(artifact_dir / "preprocessor.pkl"))
        label_encoder = None
        le_path = artifact_dir / "label_encoder.pkl"
        if le_path.exists():
            label_encoder = joblib.load(str(le_path))

        from app.models.model_factory import load_model_wrapper
        model = load_model_wrapper(
            str(artifact_dir / model_file),
            meta.get("model_type", "sklearn"),
        )
    except HTTPException:
        raise
    except (RuntimeError, OSError, ModuleNotFoundError, ImportError) as exc:
        logger.warning("Cannot load model wrapper for %s: %s", experiment_id, exc)
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error loading model artifacts for %s", experiment_id)
        raise HTTPException(500, f"Could not load trained model artifacts: {exc}") from exc

    return model, preprocessor, label_encoder, meta, record


def _inspect_preprocessor(preprocessor) -> Dict[str, Any]:
    """Extract column roles and fitted category metadata from ColumnTransformer."""
    roles: Dict[str, str] = {}
    categories: Dict[str, List[Any]] = {}
    category_is_numeric: Dict[str, bool] = {}
    category_is_int: Dict[str, bool] = {}
    category_is_bool: Dict[str, bool] = {}

    transformers = getattr(preprocessor, "transformers_", None) or getattr(preprocessor, "transformers", [])
    for name, transformer, cols in transformers:
        if name == "remainder" or cols is None:
            continue
        col_list = list(cols) if isinstance(cols, (list, tuple, pd.Index, np.ndarray)) else [cols]
        role = name if name in ("numeric", "categorical", "text", "date", "image") else "text"
        if role == "image":
            role = "image_path"
        for c in col_list:
            roles[c] = role

        if name == "categorical" and hasattr(transformer, "named_steps"):
            encoder = transformer.named_steps.get("encoder")
            imputer = transformer.named_steps.get("imputer")
            fill_val = getattr(imputer, "fill_value", None) if imputer is not None else None
            imputer_strategy = getattr(imputer, "strategy", None) if imputer is not None else None
            fitted_cats = getattr(encoder, "categories_", None)
            if fitted_cats is not None:
                for idx, col in enumerate(col_list):
                    if idx < len(fitted_cats):
                        raw_vals = [v for v in fitted_cats[idx].tolist() if not pd.isna(v)]
                        is_bool = len(raw_vals) > 0 and all(isinstance(v, (bool, np.bool_)) for v in raw_vals)
                        is_num = (not is_bool) and len(raw_vals) > 0 and all(
                            isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
                            for v in raw_vals
                        )
                        is_int = is_num and all(isinstance(v, (int, np.integer)) for v in raw_vals)
                        category_is_bool[col] = is_bool
                        category_is_numeric[col] = is_num
                        category_is_int[col] = is_int
                        # Exclude synthetic constant fill_value "missing" from dropdown UI options
                        clean_vals = [
                            v for v in raw_vals
                            if not (imputer_strategy == "constant" and v == fill_val)
                        ]
                        categories[col] = clean_vals

    return {
        "roles": roles,
        "categories": categories,
        "category_is_numeric": category_is_numeric,
        "category_is_int": category_is_int,
        "category_is_bool": category_is_bool,
    }


def _coerce_bool_value(v: Any) -> Optional[bool]:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        if v == 1:
            return True
        if v == 0:
            return False
        return None
    if isinstance(v, str):
        low = v.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    return None


def _prepare_inference_dataframe(
    df: pd.DataFrame,
    preprocessor,
    input_cols: List[str],
    dtypes: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Validate and coerce input DataFrame columns to match training preprocessor expectations."""
    if df.empty:
        raise HTTPException(400, "Input contains no rows to predict.")

    info = _inspect_preprocessor(preprocessor)
    roles = info["roles"]
    category_is_numeric = info["category_is_numeric"]
    category_is_int = info["category_is_int"]
    category_is_bool = info["category_is_bool"]
    dtypes = dtypes or {}

    X = df[input_cols].copy()

    for col in input_cols:
        role = roles.get(col, "text")
        col_dtype = str(dtypes.get(col, "")).lower()
        series = X[col]

        if role == "numeric":
            # Normalize null-like strings to NaN; allow booleans (True/False -> 1.0/0.0)
            def _clean_num(v):
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    return np.nan
                if isinstance(v, (bool, np.bool_)):
                    return 1.0 if v else 0.0
                if isinstance(v, str):
                    low = v.strip().lower()
                    if low in _NULL_LIKE_STRINGS:
                        return np.nan
                    if col_dtype == "bool" or low in ("true", "false"):
                        if low == "true":
                            return 1.0
                        if low == "false":
                            return 0.0
                return v

            cleaned = series.map(_clean_num)
            non_null_mask = cleaned.notna()
            parsed = pd.to_numeric(cleaned, errors="coerce")
            invalid_mask = non_null_mask & (parsed.isna() | np.isinf(parsed))
            if invalid_mask.any():
                bad_val = cleaned[invalid_mask].iloc[0]
                raise HTTPException(
                    400,
                    f"Invalid numeric value for column '{col}': '{bad_val}'. Enter a valid number or leave blank.",
                )
            X[col] = parsed.astype(float)

        elif role == "categorical":
            cleaned = series.map(
                lambda v: np.nan
                if (v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and v.strip() == ""))
                else v
            )
            if category_is_bool.get(col, False):
                def _to_bool_or_fail(v):
                    if pd.isna(v):
                        return np.nan
                    b = _coerce_bool_value(v)
                    if b is None:
                        raise HTTPException(400, f"Invalid boolean value for column '{col}': '{v}'. Expected true or false.")
                    return b
                X[col] = cleaned.map(_to_bool_or_fail)
            elif category_is_numeric.get(col, False):
                non_null_mask = cleaned.notna()
                parsed = pd.to_numeric(cleaned, errors="coerce")
                invalid_mask = non_null_mask & parsed.isna()
                if invalid_mask.any():
                    bad_val = cleaned[invalid_mask].iloc[0]
                    raise HTTPException(
                        400,
                        f"Invalid numeric category for column '{col}': '{bad_val}'.",
                    )
                if category_is_int.get(col, False):
                    X[col] = parsed.map(lambda v: np.nan if pd.isna(v) else (int(v) if float(v).is_integer() else float(v)))
                else:
                    X[col] = parsed
            else:
                X[col] = cleaned.map(lambda v: np.nan if pd.isna(v) else str(v))

        elif role == "date":
            cleaned = series.map(
                lambda v: np.nan
                if (v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and v.strip() == ""))
                else str(v)
            )
            non_null_mask = cleaned.notna()
            if non_null_mask.any():
                parsed_dates = parse_datetime(cleaned[non_null_mask])
                if parsed_dates.isna().any():
                    bad_val = cleaned[non_null_mask][parsed_dates.isna()].iloc[0]
                    raise HTTPException(
                        400,
                        f"Invalid date value for column '{col}': '{bad_val}'. Use YYYY-MM-DD format.",
                    )
            X[col] = cleaned

        else:
            # text or image_path
            X[col] = series.map(lambda v: "" if pd.isna(v) else str(v))

    return X


def _transform_and_predict(preprocessor, model, X: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    try:
        X_transformed = preprocessor.transform(X)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Preprocessing transform failed during inference")
        raise HTTPException(400, f"Input preprocessing failed: {exc}") from exc

    try:
        y_pred = model.predict(X_transformed)
        y_proba = model.predict_proba(X_transformed)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Model prediction failed during inference")
        raise HTTPException(400, f"Model prediction failed: {exc}") from exc

    return np.asarray(y_pred), (np.asarray(y_proba) if y_proba is not None else None)


def _record_prediction_history(
    db: Session,
    experiment_id: str,
    owner_id: str,
    mode: str,
    row_count: int,
    input_features: Optional[Dict[str, Any]],
    predicted_value: Optional[str],
    class_probabilities: Optional[Dict[str, float]],
    warnings: Optional[List[str]],
):
    try:
        db.add(
            PredictionRecord(
                experiment_id=experiment_id,
                owner_id=owner_id,
                mode=mode,
                row_count=row_count,
                input_features=input_features,
                predicted_value=predicted_value,
                class_probabilities=class_probabilities,
                warnings=warnings,
            )
        )
        db.commit()
    except Exception:
        db.rollback()
        logger.warning("Could not save prediction history entry", exc_info=True)


@router.post("/{experiment_id}/predict-csv")
async def predict_csv(
    experiment_id: str,
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Batch prediction from CSV upload."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported.")

    content = await file.read()
    if not content.strip():
        raise HTTPException(400, "Uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(content), low_memory=False)
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}")

    if df.empty:
        raise HTTPException(400, "Uploaded CSV contains no data rows.")

    owner_id = request_user_id(request)
    model, preprocessor, label_encoder, meta, record = _load_model_and_meta(
        experiment_id, owner_id, db
    )
    input_cols = meta["input_feature_cols"]

    # Preserve original rows (excluding target column if included)
    target_col = record.target_column
    original_df = df.drop(columns=[target_col]) if target_col in df.columns else df.copy()

    missing = [c for c in input_cols if c not in original_df.columns]
    if missing:
        raise HTTPException(400, f"Missing required columns in input CSV: {', '.join(missing)}")

    dataset = db.query(DatasetRecord).filter(
        DatasetRecord.id == record.dataset_id,
        DatasetRecord.owner_id == owner_id,
    ).first()
    dtypes = (dataset.dtypes or {}) if dataset else {}

    X = _prepare_inference_dataframe(original_df, preprocessor, input_cols, dtypes=dtypes)
    y_pred, y_proba = _transform_and_predict(preprocessor, model, X)

    # Decode labels according to task type
    predictions = []
    class_names = meta.get("class_names", [])
    is_classification = record.task_type in ("binary_classification", "multiclass_classification") or label_encoder is not None
    for i, pred in enumerate(y_pred):
        row: Dict[str, Any] = {}
        if is_classification:
            if label_encoder is not None:
                row["prediction"] = str(label_encoder.inverse_transform([int(pred)])[0])
            elif class_names and 0 <= int(pred) < len(class_names):
                row["prediction"] = str(class_names[int(pred)])
            else:
                row["prediction"] = str(pred)
            if y_proba is not None:
                for j, cls in enumerate(class_names):
                    if j < y_proba.shape[1]:
                        val = float(y_proba[i, j])
                        row[f"prob_{cls}"] = round(val, 4) if math.isfinite(val) else 0.0
        else:
            val = float(pred)
            row["prediction"] = round(val, 6) if math.isfinite(val) else None
        predictions.append(row)

    _record_prediction_history(
        db=db,
        experiment_id=experiment_id,
        owner_id=owner_id,
        mode="batch",
        row_count=len(original_df),
        input_features={"filename": file.filename, "rows": len(original_df)},
        predicted_value=f"{len(original_df)} rows predicted",
        class_probabilities=None,
        warnings=[],
    )

    result_df = pd.concat([original_df.reset_index(drop=True), pd.DataFrame(predictions)], axis=1)
    output = io.StringIO()
    result_df.to_csv(output, index=False)
    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=predictions_{experiment_id[:8]}.csv"},
    )


class SingleRowPredictRequest(BaseModel):
    features: Dict[str, Any]


@router.post("/{experiment_id}/predict-single")
def predict_single(
    experiment_id: str,
    request: Request,
    body: SingleRowPredictRequest,
    db: Session = Depends(get_db),
):
    """Single-row prediction from JSON feature dict."""
    owner_id = request_user_id(request)
    model, preprocessor, label_encoder, meta, record = _load_model_and_meta(
        experiment_id, owner_id, db
    )
    input_cols = meta["input_feature_cols"]

    row = {}
    missing_keys = []
    target_excluded = record.target_column in body.features
    clean_features = {k: v for k, v in body.features.items() if k != record.target_column}

    for col in input_cols:
        if col in clean_features:
            val = clean_features[col]
            if isinstance(val, str) and val.strip() == "":
                row[col] = None
                missing_keys.append(col)
            else:
                row[col] = val
        else:
            row[col] = None
            missing_keys.append(col)

    dataset = db.query(DatasetRecord).filter(
        DatasetRecord.id == record.dataset_id,
        DatasetRecord.owner_id == owner_id,
    ).first()
    dtypes = (dataset.dtypes or {}) if dataset else {}

    df = pd.DataFrame([row])
    X = _prepare_inference_dataframe(df, preprocessor, input_cols, dtypes=dtypes)
    y_pred, y_proba = _transform_and_predict(preprocessor, model, X)

    pred_val = y_pred[0]
    class_names = meta.get("class_names", [])
    is_classification = record.task_type in ("binary_classification", "multiclass_classification") or label_encoder is not None
    result: Dict[str, Any] = {
        "task_type": record.task_type or ("binary_classification" if is_classification else "regression"),
        "target_column": record.target_column,
        "model_name": record.model_name,
        "dataset_name": record.dataset_name,
        "output_type": "class" if is_classification else "numeric",
    }

    if is_classification:
        if label_encoder is not None:
            result["prediction"] = str(label_encoder.inverse_transform([int(pred_val)])[0])
        elif class_names and 0 <= int(pred_val) < len(class_names):
            result["prediction"] = str(class_names[int(pred_val)])
        else:
            result["prediction"] = str(pred_val)
        if y_proba is not None:
            result["class_probabilities"] = {
                cls: round(float(y_proba[0, j]), 4) if math.isfinite(float(y_proba[0, j])) else 0.0
                for j, cls in enumerate(class_names)
                if j < y_proba.shape[1]
            }
    else:
        val = float(pred_val)
        result["prediction"] = round(val, 6) if math.isfinite(val) else 0.0

    warnings_list = []
    if target_excluded:
        warnings_list.append(f"Target column '{record.target_column}' was excluded from prediction inputs.")
    if missing_keys:
        warnings_list.append(f"Missing values imputed for: {', '.join(missing_keys)}")
    result["warnings"] = warnings_list
    result["imputed_fields"] = missing_keys
    result["input_features"] = clean_features

    _record_prediction_history(
        db=db,
        experiment_id=experiment_id,
        owner_id=owner_id,
        mode="single",
        row_count=1,
        input_features=clean_features,
        predicted_value=str(result["prediction"]),
        class_probabilities=result.get("class_probabilities"),
        warnings=warnings_list,
    )

    return result


@router.get("/{experiment_id}/schema")
def get_model_schema(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    """Return expected input feature schema (including column roles and categorical options) for a trained model."""
    owner_id = request_user_id(request)
    model, preprocessor, label_encoder, meta, record = _load_model_and_meta(
        experiment_id, owner_id, db
    )

    dataset = db.query(DatasetRecord).filter(
        DatasetRecord.id == record.dataset_id,
        DatasetRecord.owner_id == owner_id,
    ).first()

    input_cols = meta["input_feature_cols"]
    dtypes = (dataset.dtypes or {}) if dataset else {}
    prep_info = _inspect_preprocessor(preprocessor)
    roles = prep_info["roles"]
    fitted_categories = prep_info["categories"]

    schema = []
    for col in input_cols:
        dtype_str = str(dtypes.get(col, "unknown"))
        role = roles.get(col)
        if not role:
            role = "numeric" if ("int" in dtype_str or "float" in dtype_str or dtype_str == "bool") else "text"

        options = fitted_categories.get(col, [])
        if dtype_str == "bool" and not options:
            role = "boolean"
            input_type = "select"
            options = ["true", "false"]
        elif role == "categorical" and options:
            input_type = "select"
            options = [str(v).lower() if isinstance(v, (bool, np.bool_)) else str(v) for v in options]
        elif role == "numeric":
            input_type = "number"
        elif role == "date":
            input_type = "date"
        else:
            input_type = "text"

        schema.append({
            "column": col,
            "dtype": dtype_str,
            "kind": role,
            "input_type": input_type,
            "options": [str(v) for v in options],
            "step": "any",
            "required": False,
        })

    return {
        "experiment_id": experiment_id,
        "model_name": record.model_name,
        "dataset_name": record.dataset_name,
        "target_column": record.target_column,
        "target_is_categorical": record.task_type in ("binary_classification", "multiclass_classification"),
        "target_dtype": str(dtypes.get(record.target_column, "unknown")),
        "task_type": record.task_type,
        "input_schema": schema,
        "class_names": meta.get("class_names"),
        "feature_count": len(meta.get("feature_names", [])),
    }


def _serialize_history_row(r: PredictionRecord, exp: Optional[ExperimentRecord]) -> Dict[str, Any]:
    return {
        "id": r.id,
        "experiment_id": r.experiment_id,
        "model_name": exp.model_name if exp else "Unknown Model",
        "dataset_name": exp.dataset_name if exp else "Unknown Dataset",
        "target_column": exp.target_column if exp else "",
        "task_type": exp.task_type if exp else "",
        "mode": r.mode,
        "row_count": r.row_count,
        "input_features": r.input_features,
        "predicted_value": r.predicted_value,
        "class_probabilities": r.class_probabilities,
        "warnings": r.warnings or [],
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }


@router.get("/history/all")
def get_all_prediction_history(request: Request, db: Session = Depends(get_db)):
    """Return recent prediction history across all experiments owned by the current user."""
    owner_id = request_user_id(request)
    rows = (
        db.query(PredictionRecord)
        .filter(PredictionRecord.owner_id == owner_id)
        .order_by(PredictionRecord.created_at.desc())
        .limit(50)
        .all()
    )
    if not rows:
        return []
    exp_ids = list({r.experiment_id for r in rows})
    exps = {
        e.id: e
        for e in db.query(ExperimentRecord).filter(
            ExperimentRecord.id.in_(exp_ids),
            ExperimentRecord.owner_id == owner_id,
        ).all()
    }
    return [_serialize_history_row(r, exps.get(r.experiment_id)) for r in rows]


@router.get("/{experiment_id}/history")
def get_prediction_history(experiment_id: str, request: Request, db: Session = Depends(get_db)):
    """Return recent prediction history for an experiment owned by the current user."""
    owner_id = request_user_id(request)
    record = db.query(ExperimentRecord).filter(
        ExperimentRecord.id == experiment_id,
        ExperimentRecord.owner_id == owner_id,
    ).first()
    if not record:
        raise HTTPException(404, "Experiment not found.")

    rows = (
        db.query(PredictionRecord)
        .filter(
            PredictionRecord.experiment_id == experiment_id,
            PredictionRecord.owner_id == owner_id,
        )
        .order_by(PredictionRecord.created_at.desc())
        .limit(25)
        .all()
    )
    return [_serialize_history_row(r, record) for r in rows]
