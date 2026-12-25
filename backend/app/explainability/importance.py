"""
Explainability: SHAP + Permutation Importance fallback.
"""
import numpy as np
from typing import Dict, Any, List, Optional, Callable
import warnings

warnings.filterwarnings("ignore")


def select_representative_indices(
    n_rows: int,
    y: Optional[np.ndarray],
    task_type: str,
    max_samples: int = 500,
    random_state: int = 42,
) -> np.ndarray:
    """
    Select reproducible representative row indices (stratified for classification when feasible).
    """
    if n_rows <= max_samples or max_samples <= 0:
        return np.arange(n_rows)

    if y is not None and task_type not in ("regression", "time_series"):
        try:
            from sklearn.model_selection import train_test_split
            unique_vals, counts = np.unique(y, return_counts=True)
            if len(unique_vals) >= 2 and np.all(counts >= 2) and max_samples >= len(unique_vals):
                indices, _ = train_test_split(
                    np.arange(n_rows),
                    train_size=max_samples,
                    stratify=y,
                    random_state=random_state,
                )
                return np.sort(indices)
        except Exception:
            pass

    rng = np.random.RandomState(random_state)
    return np.sort(rng.choice(n_rows, max_samples, replace=False))


def build_importance_interpretation(
    importances: List[Dict[str, Any]],
    method: str,
    model_name: Optional[str] = None,
    target_column: Optional[str] = None,
    samples_used: Optional[int] = None,
    n_repeats: Optional[int] = None,
) -> str:
    """Build a concise factual interpretation of the computed top features."""
    if not importances:
        return (
            "No non-zero feature importances could be calculated for this model configuration. "
            "Importance reflects model reliance rather than causation."
        )

    top_items = importances[:3]
    top_text = ", ".join(
        f"{item['feature']} ({float(item['importance']):.4f})"
        for item in top_items
    )
    model_label = model_name or "this model"
    target_label = f" for '{target_column}'" if target_column else ""
    method_label = (
        "permutation importance" if method == "permutation"
        else "SHAP" if method == "SHAP"
        else "model built-in importance" if method == "model_built_in"
        else str(method or "feature attribution")
    )
    scope_parts = []
    if samples_used:
        scope_parts.append(f"{samples_used} representative samples")
    if method == "permutation" and n_repeats:
        scope_parts.append(f"{n_repeats} permutation repeats")
    scope_text = f" across {' and '.join(scope_parts)}" if scope_parts else ""

    return (
        f"Using {method_label}{scope_text}, {model_label}{target_label} relied most heavily on "
        f"{top_text}. Importance scores measure predictive reliance and association in the trained "
        f"model, not causal relationships."
    )


def compute_permutation_importance(
    model_predict_fn: Callable,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    task_type: str,
    n_repeats: int = 3,
    max_samples: int = 500,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """
    Model-agnostic permutation importance on a reproducible representative sample.
    Works for any model with a predict function.
    """
    from sklearn.metrics import accuracy_score, mean_squared_error

    sample_idx = select_representative_indices(
        len(X_test), y_test, task_type, max_samples=max_samples, random_state=random_state
    )
    X_eval = np.asarray(X_test[sample_idx])
    y_eval = np.asarray(y_test[sample_idx])

    if task_type in ("regression", "time_series"):
        def scorer(y_true, y_pred):
            return -float(np.sqrt(mean_squared_error(y_true, y_pred)))
    else:
        def scorer(y_true, y_pred):
            return float(accuracy_score(y_true, y_pred))

    n_rows = len(X_eval)
    if n_rows == 0 or X_eval.shape[1] == 0:
        return []

    repeats = max(1, int(n_repeats))
    base_score = scorer(y_eval, model_predict_fn(X_eval))
    importances = []

    rng = np.random.RandomState(random_state)
    for i in range(X_eval.shape[1]):
        batch_blocks = []
        for _ in range(repeats):
            X_perm = X_eval.copy()
            X_perm[:, i] = rng.permutation(X_perm[:, i])
            batch_blocks.append(X_perm)
        X_batch = np.vstack(batch_blocks) if repeats > 1 else batch_blocks[0]
        batch_preds = np.asarray(model_predict_fn(X_batch))

        scores = []
        for r in range(repeats):
            perm_pred = batch_preds[r * n_rows : (r + 1) * n_rows]
            scores.append(base_score - scorer(y_eval, perm_pred))

        mean_imp = float(np.mean(scores))
        std_imp = float(np.std(scores))
        importances.append({
            "feature": feature_names[i] if i < len(feature_names) else f"feature_{i}",
            "importance": round(mean_imp, 6),
            "std": round(std_imp, 6),
            "method": "permutation",
        })

    importances.sort(key=lambda x: abs(x["importance"]), reverse=True)
    return importances


def _is_shap_supported_estimator(sklearn_estimator) -> tuple[bool, bool, str]:
    if sklearn_estimator is None:
        return False, False, ""
    est_name = type(sklearn_estimator).__name__.lower()
    if "kneighbors" in est_name:
        return False, False, est_name
    is_tree = hasattr(sklearn_estimator, "estimators_") or hasattr(sklearn_estimator, "tree_") or "xgb" in est_name
    is_linear = hasattr(sklearn_estimator, "coef_")
    return is_tree, is_linear, est_name


def compute_shap_importance(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    task_type: str,
    max_samples: int = 200,
    random_state: int = 42,
    allow_kernel_shap: bool = False,
) -> Optional[List[Dict[str, Any]]]:
    """
    SHAP-based global importance for tree and linear models.
    Skips KernelSHAP by default to avoid severe runtime bottlenecks on KNN/neural models.
    """
    try:
        sklearn_estimator = getattr(model, "estimator", None)
        is_tree, is_linear, est_name = _is_shap_supported_estimator(sklearn_estimator)
        if sklearn_estimator is None or (not is_tree and not is_linear and not allow_kernel_shap):
            return None

        import shap

        rng = np.random.RandomState(random_state)
        if len(X_train) > max_samples:
            idx = np.sort(rng.choice(len(X_train), max_samples, replace=False))
            X_bg = X_train[idx]
        else:
            X_bg = X_train

        if len(X_test) > max_samples:
            idx = np.sort(rng.choice(len(X_test), max_samples, replace=False))
            X_exp = X_test[idx]
        else:
            X_exp = X_test

        if is_tree:
            exp_rows = X_exp[:25] if ("randomforest" in est_name or "extratrees" in est_name) else X_exp[:100]
            explainer = shap.TreeExplainer(sklearn_estimator, feature_perturbation="tree_path_dependent")
            shap_values = explainer.shap_values(exp_rows, check_additivity=False)
        elif is_linear:
            explainer = shap.LinearExplainer(sklearn_estimator, X_bg[:100])
            shap_values = explainer.shap_values(X_exp[:100])
        else:
            explainer = shap.KernelExplainer(
                sklearn_estimator.predict if task_type in ("regression", "time_series")
                else sklearn_estimator.predict_proba,
                shap.sample(X_bg, min(25, len(X_bg))),
            )
            shap_values = explainer.shap_values(X_exp[:25])

        if isinstance(shap_values, list):
            sv = np.mean([np.abs(s) for s in shap_values], axis=0)
        else:
            sv = np.abs(np.asarray(shap_values))

        # SHAP 0.54 returns (n_samples, n_features, n_classes) for multiclass/binary proba
        if sv.ndim == 3:
            sv = sv.mean(axis=(0, 2))
        elif sv.ndim == 2:
            sv = sv.mean(axis=0)

        result = []
        for i, fname in enumerate(feature_names):
            if i < len(sv):
                result.append({"feature": fname, "importance": round(float(sv[i]), 6), "method": "SHAP"})

        result.sort(key=lambda x: x["importance"], reverse=True)
        return result

    except Exception:
        return None  # Will trigger fallback


def compute_model_importances(
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    task_type: str,
    allow_slow_shap: bool = True,
    n_repeats: int = 3,
    max_samples: int = 500,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Compute global feature importances using best fast method without unnecessary fallback duplication.
    Returns importances dict with method used, sampling metadata, and interpretation.
    """
    result: Dict[str, Any] = {
        "method": None,
        "importances": [],
        "fallback_used": False,
        "samples_used": 0,
        "n_repeats": None,
        "feature_count": len(feature_names),
        "interpretation": "",
    }

    # 1. Inspect estimator capabilities
    built_in = None
    sklearn_estimator = getattr(model, "estimator", None)
    if sklearn_estimator is not None and hasattr(sklearn_estimator, "feature_importances_"):
        imp = sklearn_estimator.feature_importances_
        built_in = [
            {
                "feature": feature_names[i] if i < len(feature_names) else f"feature_{i}",
                "importance": round(float(imp[i]), 6),
                "method": "model_built_in",
            }
            for i in range(len(imp))
        ]
        built_in.sort(key=lambda x: x["importance"], reverse=True)

    is_tree, is_linear, est_name = _is_shap_supported_estimator(sklearn_estimator)
    is_slow_ensemble = (
        sklearn_estimator is not None
        and built_in is not None
        and hasattr(sklearn_estimator, "estimators_")
        and "xgb" not in est_name
    )
    if not allow_slow_shap and is_slow_ensemble:
        top_built_in = built_in[:30]
        result.update({
            "method": "model_built_in",
            "importances": top_built_in,
            "samples_used": int(len(X_test)),
            "interpretation": build_importance_interpretation(
                top_built_in, "model_built_in", samples_used=int(len(X_test))
            ),
        })
        return result

    # 2. Try fast SHAP ONLY when estimator natively supports TreeExplainer or LinearExplainer
    shap_result = None
    if is_tree or is_linear:
        shap_cap = 25 if ("randomforest" in est_name or "extratrees" in est_name) else min(100, max_samples)
        shap_result = compute_shap_importance(
            model,
            X_train,
            X_test,
            feature_names,
            task_type,
            max_samples=min(200, max_samples),
            random_state=random_state,
            allow_kernel_shap=False,
        )
        if shap_result:
            samples_used = min(int(len(X_test)), shap_cap)
            top_shap = shap_result[:30]
            result.update({
                "method": "SHAP",
                "importances": top_shap,
                "samples_used": samples_used,
                "interpretation": build_importance_interpretation(
                    top_shap, "SHAP", samples_used=samples_used
                ),
            })
            return result

    if built_in:
        top_built_in = built_in[:30]
        result.update({
            "method": "model_built_in",
            "importances": top_built_in,
            "fallback_used": bool(is_tree or is_linear),
            "samples_used": int(len(X_test)),
            "interpretation": build_importance_interpretation(
                top_built_in, "model_built_in", samples_used=int(len(X_test))
            ),
        })
        return result

    # 3. Direct efficient permutation importance (KNN, PyTorch MLP, FT-Transformer, etc.)
    samples_used = min(int(len(X_test)), max_samples) if max_samples > 0 else int(len(X_test))
    perm = compute_permutation_importance(
        model.predict,
        X_test,
        y_test,
        feature_names,
        task_type,
        n_repeats=n_repeats,
        max_samples=max_samples,
        random_state=random_state,
    )
    top_perm = perm[:30]
    result.update({
        "fallback_used": True,
        "method": "permutation",
        "importances": top_perm,
        "samples_used": samples_used,
        "n_repeats": max(1, int(n_repeats)),
        "interpretation": build_importance_interpretation(
            top_perm, "permutation", samples_used=samples_used, n_repeats=max(1, int(n_repeats))
        ),
    })
    return result


def compute_local_explanation(
    model,
    X_instance: np.ndarray,
    X_train: np.ndarray,
    feature_names: List[str],
    task_type: str,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Local explanation for a single instance using SHAP or gradient-based fallback.
    """
    try:
        import shap
        sklearn_estimator = getattr(model, "estimator", None)
        if sklearn_estimator is not None:
            try:
                explainer = shap.TreeExplainer(sklearn_estimator)
                sv = explainer.shap_values(X_instance.reshape(1, -1))
            except Exception:
                bg = shap.sample(X_train, min(50, len(X_train)))
                explainer = shap.KernelExplainer(
                    sklearn_estimator.predict if task_type in ("regression", "time_series")
                    else sklearn_estimator.predict_proba,
                    bg,
                )
                sv = explainer.shap_values(X_instance.reshape(1, -1))

            if isinstance(sv, list):
                sv = sv[1] if len(sv) > 1 else sv[0]  # binary: class 1
            sv = sv.flatten()

            contributions = [
                {"feature": feature_names[i] if i < len(feature_names) else f"f_{i}",
                 "value": round(float(X_instance[i]), 4),
                 "contribution": round(float(sv[i]), 6)}
                for i in range(min(len(sv), len(feature_names)))
            ]
            contributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
            return {"method": "SHAP", "contributions": contributions[:20]}
    except Exception:
        pass

    # Fallback: linear approximation using coefficients if available
    return {"method": "unavailable", "contributions": []}
