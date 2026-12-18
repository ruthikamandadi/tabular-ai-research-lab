import io
import time
from contextlib import contextmanager

import pandas as pd
import pytest


def make_csv(rows):
    buffer = io.StringIO()
    pd.DataFrame(rows).to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def upload_dataset(client, filename, rows):
    response = client.post(
        "/api/datasets/upload",
        files={"file": (filename, make_csv(rows), "text/csv")},
    )
    assert response.status_code == 200, response.text
    return response.json()


def classification_rows(count=60):
    return [
        {
            "feature_a": index / count,
            "feature_b": (index % 7) * 0.5,
            "target": int(index % 2 == 0),
        }
        for index in range(count)
    ]


def test_health(client):
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.parametrize(
    ("model_id", "model_config"),
    [
        ("logistic_regression", {"max_iter": 200}),
        ("random_forest", {"n_estimators": 10, "max_depth": 4}),
    ],
)
def test_text_and_date_pipeline_models_save_reload_and_predict(
    model_id, model_config, tmp_path
):
    import joblib
    import numpy as np
    import pandas as pd

    from app.models.model_factory import build_model, load_model_wrapper
    from app.preprocessing.pipeline import (
        build_preprocessing_pipeline,
        detect_column_types,
    )

    row_count = 80
    target = np.arange(row_count) % 2
    frame = pd.DataFrame(
        {
            "description": [
                f"Customer feedback with detailed service experience number {index % 8}"
                for index in range(row_count)
            ],
            "signup_date": pd.date_range("2025-01-01", periods=row_count).astype(str),
            "numeric_feature": np.arange(row_count, dtype=float),
            "target": target,
        }
    )
    prepared = build_preprocessing_pipeline(
        frame,
        "target",
        "binary_classification",
        {"test_size": 0.2, "random_seed": 7},
    )
    detected = detect_column_types(frame)
    assert detected["description"] == "text"
    assert detected["signup_date"] == "date"
    transformer_names = {name for name, _, _ in prepared["preprocessor"].transformers_}
    assert {"text", "date"} <= transformer_names

    model = build_model(model_id, "binary_classification", model_config)
    model.fit(prepared["X_train"], prepared["y_train"])

    model_path = tmp_path / f"{model_id}.pkl"
    preprocessor_path = tmp_path / f"{model_id}-preprocessor.pkl"
    model.save(str(model_path))
    joblib.dump(prepared["preprocessor"], preprocessor_path)

    reloaded_model = load_model_wrapper(str(model_path), "sklearn")
    reloaded_preprocessor = joblib.load(preprocessor_path)
    input_features = frame[prepared["input_feature_cols"]]
    predictions = reloaded_model.predict(reloaded_preprocessor.transform(input_features))

    assert len(predictions) == row_count
    assert set(np.unique(predictions)) <= {0, 1}


def test_settings_capabilities(client):
    response = client.get("/api/settings/capabilities")

    assert response.status_code == 200
    capabilities = response.json()
    assert len(capabilities) == 6
    assert all(
        {"key", "label", "available", "note", "install"} <= capability.keys()
        for capability in capabilities
    )
    shap = next(capability for capability in capabilities if capability["key"] == "shap")
    assert "200" in shap["note"]
    synthetic = next(capability for capability in capabilities if capability["key"] == "synthetic_data")
    assert synthetic["available"] is True
    assert "Bootstrap generation is available" in synthetic["note"]


def test_dataset_upload(client):
    dataset = upload_dataset(client, "small.csv", classification_rows())

    assert dataset["row_count"] == 60
    assert dataset["col_count"] == 3
    assert dataset["status"] == "ready"


def test_bootstrap_synthesis(client):
    dataset = upload_dataset(client, "synthetic-source.csv", classification_rows())
    response = client.post(
        f"/api/datasets/{dataset['id']}/synthesize",
        json={"method": "bootstrap", "num_rows": 30},
    )
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = client.get(f"/api/datasets/synthesis/{job_id}/status")
        assert status.status_code == 200, status.text
        if status.json()["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    result = status.json()
    assert result["status"] == "completed", result
    assert result["dataset"]["is_synthetic"] is True
    assert result["dataset"]["row_count"] == 30
    assert "mean_absolute_correlation_difference" in result["quality_report"]


def test_kaggle_credentials_are_masked(client, tmp_path, monkeypatch):
    from app.core import config

    credentials_path = tmp_path / "storage" / "kaggle.json"
    monkeypatch.setattr(config, "KAGGLE_CREDENTIALS_PATH", credentials_path)
    response = client.post(
        "/api/settings/kaggle",
        json={"username": "test-user", "key": "secret-api-key"},
    )

    assert response.status_code == 200, response.text
    assert "secret-api-key" not in response.text
    assert response.json()["masked_key"].startswith("se")
    assert credentials_path.exists()


def test_kaggle_search_reports_missing_credentials(client, tmp_path, monkeypatch):
    from app.api import kaggle

    monkeypatch.setattr(kaggle, "KAGGLE_CREDENTIALS_PATH", tmp_path / "missing.json")
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    response = client.get("/api/kaggle/search", params={"q": "test dataset"})

    assert response.status_code == 400
    assert "credentials are missing" in response.json()["detail"]


def test_kaggle_connection_test_uses_saved_credentials_and_mock_client(client, tmp_path, monkeypatch):
    import builtins
    import os
    from types import SimpleNamespace

    from app.api import kaggle

    credentials_path = tmp_path / "kaggle.json"
    credentials_path.write_text(
        '{"username": "saved-user", "key": "saved-secret-key"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(kaggle, "KAGGLE_CREDENTIALS_PATH", credentials_path)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    calls = {}

    class MockKaggleClient:
        def authenticate(self):
            calls["auth_environment"] = (
                os.environ.get("KAGGLE_USERNAME"),
                os.environ.get("KAGGLE_KEY"),
            )

        def dataset_list(self, page):
            calls["page"] = page
            return []

    original_import = builtins.__import__

    def mock_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "kaggle.api.kaggle_api_extended":
            return SimpleNamespace(KaggleApi=MockKaggleClient)
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    response = client.post("/api/settings/kaggle/test")

    assert response.status_code == 200
    assert response.json() == {
        "ok": True,
        "message": "Kaggle connection successful. Credentials were verified.",
    }
    assert calls == {
        "auth_environment": ("saved-user", "saved-secret-key"),
        "page": 1,
    }
    assert "KAGGLE_USERNAME" not in os.environ
    assert "KAGGLE_KEY" not in os.environ
    assert "saved-secret-key" not in response.text


def test_kaggle_connection_test_reports_missing_credentials(client, tmp_path, monkeypatch):
    from app.api import kaggle

    monkeypatch.setattr(kaggle, "KAGGLE_CREDENTIALS_PATH", tmp_path / "missing.json")
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    response = client.post("/api/settings/kaggle/test")

    assert response.status_code == 400
    assert response.json()["ok"] is False
    assert "No Kaggle credentials saved" in response.json()["message"]


@pytest.mark.parametrize(
    ("status_code", "failure", "expected_message"),
    [
        (401, "unauthorized", "Kaggle credentials are invalid"),
        (403, "forbidden", "Kaggle denied access"),
        (None, "network", "network error"),
    ],
)
def test_kaggle_connection_test_returns_clear_errors(
    client, tmp_path, monkeypatch, caplog, status_code, failure, expected_message
):
    from app.api import kaggle

    credentials_path = tmp_path / "kaggle.json"
    credentials_path.write_text(
        '{"username": "saved-user", "key": "saved-secret-key"}',
        encoding="utf-8",
    )
    monkeypatch.setattr(kaggle, "KAGGLE_CREDENTIALS_PATH", credentials_path)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    class KaggleApiError(Exception):
        def __init__(self, status, message):
            self.status_code = status
            super().__init__(message)

    class MockKaggleClient:
        def dataset_list(self, page):
            if failure == "network":
                raise ConnectionError("network unavailable; key=saved-secret-key")
            raise KaggleApiError(status_code, "request failed; key=saved-secret-key")

    @contextmanager
    def mock_kaggle_api(credentials):
        yield MockKaggleClient()

    monkeypatch.setattr(kaggle, "_kaggle_api", mock_kaggle_api)
    response = client.post("/api/settings/kaggle/test")

    assert response.status_code == (502 if status_code is None else status_code)
    assert response.json()["ok"] is False
    assert expected_message.lower() in response.json()["message"].lower()
    assert "saved-secret-key" not in response.text
    assert "saved-secret-key" not in caplog.text


def test_target_validation_errors(client):
    rows = [
        {"row_id": index, "feature": index % 3, "target": index % 2}
        for index in range(40)
    ]
    dataset = upload_dataset(client, "identifiers.csv", rows)

    missing = client.post(
        f"/api/datasets/{dataset['id']}/suggest-task",
        json={"target_column": "missing"},
    )
    assert missing.status_code == 400
    assert "not found" in missing.json()["detail"]

    identifier = client.post(
        f"/api/datasets/{dataset['id']}/suggest-task",
        json={"target_column": "row_id"},
    )
    assert identifier.status_code == 400
    assert "identifier" in identifier.json()["detail"]


@pytest.fixture(scope="module")
def trained_experiment(client):
    dataset = upload_dataset(client, "training.csv", classification_rows())
    response = client.post(
        "/api/experiments",
        json={
            "dataset_id": dataset["id"],
            "target_column": "target",
            "task_type": "binary_classification",
            "model_id": "logistic_regression",
            "model_config": {"max_iter": 100},
            "preprocessing_config": {"test_size": 0.2, "numeric_scaler": "standard"},
            "random_seed": 17,
        },
    )
    assert response.status_code == 200, response.text
    experiment_id = response.json()["experiment_id"]

    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        status = client.get(f"/api/experiments/{experiment_id}/status")
        assert status.status_code == 200, status.text
        if status.json()["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert status.json()["status"] == "completed", status.json()
    return experiment_id


def test_train_small_model(client, trained_experiment):
    response = client.get(f"/api/experiments/{trained_experiment}")

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["metrics"]["accuracy"] >= 0


def test_batch_prediction(client, trained_experiment):
    test_csv = make_csv([
        {"feature_a": 0.2, "feature_b": 1.0},
        {"feature_a": 0.8, "feature_b": 2.0},
    ])
    response = client.post(
        f"/api/models/{trained_experiment}/predict-csv",
        files={"file": ("prediction.csv", test_csv, "text/csv")},
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/csv")
    assert "prediction" in response.text.splitlines()[0]


def test_complete_churn_workflow(client):
    rows = []
    for index in range(120):
        rows.append({
            "tenure_months": (index * 7) % 72 + 1,
            "monthly_charges": round(25 + (index * 13) % 950 / 10, 2),
            "support_calls": index % 6,
            "contract_type": ("month-to-month", "one-year", "two-year")[index % 3],
            "churn": "Yes" if (index + index // 5) % 2 else "No",
        })

    upload = client.post(
        "/api/datasets/upload",
        files={"file": ("churn_workflow.csv", make_csv(rows), "text/csv")},
    )
    assert upload.status_code == 200, upload.text
    dataset = upload.json()
    dataset_id = dataset["id"]

    profile = client.get(f"/api/datasets/{dataset_id}/profile")
    assert profile.status_code == 200, profile.text
    assert profile.json()["n_rows"] == 120

    target = client.post(
        f"/api/datasets/{dataset_id}/suggest-task",
        json={"target_column": "churn"},
    )
    assert target.status_code == 200, target.text
    assert target.json()["suggestion"] == "binary_classification"

    confirmed = client.get(
        f"/api/datasets/{dataset_id}/target-distribution",
        params={"target_column": "churn", "task_type": "binary_classification"},
    )
    assert confirmed.status_code == 200, confirmed.text

    from app.api.datasets import _load_csv_safe
    from app.core.config import UPLOADS_DIR
    from app.preprocessing.pipeline import build_preprocessing_pipeline

    preprocessing = build_preprocessing_pipeline(
        _load_csv_safe(str(next(UPLOADS_DIR.glob(f"{dataset_id}_*")))),
        "churn",
        "binary_classification",
        {"test_size": 0.2, "numeric_scaler": "standard"},
    )
    assert preprocessing["n_train"] + preprocessing["n_test"] == 120
    assert preprocessing["n_features"] > 0

    experiment_ids = []
    for model_id, model_config in (
        ("logistic_regression", {"max_iter": 200}),
        ("random_forest", {"n_estimators": 20, "max_depth": 5}),
    ):
        created = client.post(
            "/api/experiments",
            json={
                "dataset_id": dataset_id,
                "target_column": "churn",
                "task_type": "binary_classification",
                "model_id": model_id,
                "model_config": model_config,
                "preprocessing_config": {"test_size": 0.2, "numeric_scaler": "standard"},
                "random_seed": 7,
            },
        )
        assert created.status_code == 200, created.text
        experiment_id = created.json()["experiment_id"]
        experiment_ids.append(experiment_id)

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            status = client.get(f"/api/experiments/{experiment_id}/status")
            assert status.status_code == 200, status.text
            if status.json()["status"] in {"completed", "failed"}:
                break
            time.sleep(0.1)
        assert status.json()["status"] == "completed", status.json()

        metrics = client.get(f"/api/experiments/{experiment_id}/results")
        assert metrics.status_code == 200, metrics.text
        assert metrics.json()["metrics"]["accuracy"] >= 0

        explanations = client.get(f"/api/experiments/{experiment_id}/explanations")
        assert explanations.status_code == 200, explanations.text
        assert explanations.json()["importances"]

        single_prediction = client.post(
            f"/api/models/{experiment_id}/predict-single",
            json={"features": {
                "tenure_months": 12,
                "monthly_charges": 75.0,
                "support_calls": 2,
                "contract_type": "one-year",
            }},
        )
        assert single_prediction.status_code == 200, single_prediction.text
        assert single_prediction.json()["prediction"] in {"Yes", "No"}

        batch_prediction = client.post(
            f"/api/models/{experiment_id}/predict-csv",
            files={
                "file": (
                    "batch.csv",
                    make_csv([
                        {"tenure_months": 12, "monthly_charges": 75.0, "support_calls": 2, "contract_type": "one-year"},
                        {"tenure_months": 30, "monthly_charges": 45.5, "support_calls": 0, "contract_type": "two-year"},
                    ]),
                    "text/csv",
                )
            },
        )
        assert batch_prediction.status_code == 200, batch_prediction.text
        assert batch_prediction.headers["content-type"].startswith("text/csv")
        assert "prediction" in batch_prediction.text.splitlines()[0]

        html_report = client.get(f"/api/reports/{experiment_id}/html")
        assert html_report.status_code == 200, html_report.text
        assert "<html" in html_report.text.lower()

        json_report = client.get(f"/api/reports/{experiment_id}/json")
        assert json_report.status_code == 200, json_report.text
        assert json_report.json()["id"] == experiment_id

    experiments = client.get("/api/experiments")
    assert experiments.status_code == 200, experiments.text
    assert set(experiment_ids).issubset({experiment["id"] for experiment in experiments.json()})

    comparison = client.get(
        "/api/reports/compare/csv",
        params={"ids": ",".join(experiment_ids)},
    )
    assert comparison.status_code == 200, comparison.text
    assert comparison.headers["content-type"].startswith("text/csv")
    assert all(experiment_id in comparison.text for experiment_id in experiment_ids)

    synthesis = client.post(
        f"/api/datasets/{dataset_id}/synthesize",
        json={"method": "bootstrap", "num_rows": 60},
    )
    assert synthesis.status_code == 200, synthesis.text
    job_id = synthesis.json()["job_id"]
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        synthesis_status = client.get(f"/api/datasets/synthesis/{job_id}/status")
        assert synthesis_status.status_code == 200, synthesis_status.text
        if synthesis_status.json()["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)
    assert synthesis_status.json()["status"] == "completed", synthesis_status.json()
    assert synthesis_status.json()["dataset"]["is_synthetic"] is True
    assert synthesis_status.json()["quality_report"]["numeric_columns"]

    deleted = client.delete(f"/api/datasets/{dataset_id}")
    assert deleted.status_code == 200, deleted.text
    missing_after_delete = client.get(f"/api/datasets/{dataset_id}/profile")
    assert missing_after_delete.status_code == 404


# =====================================================================
# Authentication & Multi-user Security Tests
# =====================================================================

def test_unauthenticated_access_is_blocked(unauthenticated_client):
    endpoints = [
        ("GET", "/api/datasets"),
        ("GET", "/api/experiments"),
        ("GET", "/api/auth/me"),
        ("POST", "/api/auth/logout"),
    ]
    for method, path in endpoints:
        if method == "GET":
            response = unauthenticated_client.get(path)
        else:
            response = unauthenticated_client.post(path)
        assert response.status_code == 401, f"{path} should return 401"
        assert "Authentication required" in response.json()["detail"]


def test_registration_validation(unauthenticated_client):
    # Passwords do not match
    res = unauthenticated_client.post(
        "/api/auth/register",
        json={
            "name": "Validation User",
            "email": "val1@example.com",
            "password": "Password12345!",
            "confirm_password": "DifferentPassword12345!",
        },
    )
    assert res.status_code == 422
    assert "Passwords do not match" in res.text

    # Password too short (< 12)
    res = unauthenticated_client.post(
        "/api/auth/register",
        json={
            "name": "Validation User",
            "email": "val2@example.com",
            "password": "Short1!",
            "confirm_password": "Short1!",
        },
    )
    assert res.status_code == 422

    # Invalid email
    res = unauthenticated_client.post(
        "/api/auth/register",
        json={
            "name": "Validation User",
            "email": "not-an-email",
            "password": "Password12345!",
            "confirm_password": "Password12345!",
        },
    )
    assert res.status_code == 422


def test_auth_lifecycle(unauthenticated_client):
    email = "lifecycle@example.com"
    password = "SecureLifecyclePassword123!"

    # 1. Register
    reg_res = unauthenticated_client.post(
        "/api/auth/register",
        json={
            "name": "Lifecycle Tester",
            "email": email,
            "password": password,
            "confirm_password": password,
        },
    )
    assert reg_res.status_code == 201
    assert reg_res.json()["user"]["email"] == email
    assert "tabular_session" in unauthenticated_client.cookies

    # 2. Get current user
    me_res = unauthenticated_client.get("/api/auth/me")
    assert me_res.status_code == 200
    assert me_res.json()["user"]["email"] == email

    # 3. Duplicate registration is rejected
    dup_res = unauthenticated_client.post(
        "/api/auth/register",
        json={
            "name": "Lifecycle Tester 2",
            "email": email,
            "password": password,
            "confirm_password": password,
        },
    )
    assert dup_res.status_code == 409

    # 4. Logout
    logout_res = unauthenticated_client.post("/api/auth/logout")
    assert logout_res.status_code == 200

    # 5. Me after logout returns 401
    me_after = unauthenticated_client.get("/api/auth/me")
    assert me_after.status_code == 401

    # 6. Login with wrong password fails
    bad_login = unauthenticated_client.post(
        "/api/auth/login",
        json={"email": email, "password": "WrongPassword123!"},
    )
    assert bad_login.status_code == 401

    # 7. Login with correct password succeeds
    login_res = unauthenticated_client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )
    assert login_res.status_code == 200
    assert login_res.json()["user"]["email"] == email

    # Session persisted
    me_again = unauthenticated_client.get("/api/auth/me")
    assert me_again.status_code == 200
    assert me_again.json()["user"]["email"] == email


def test_multi_user_isolation(client, create_authenticated_client):
    user_b_client = create_authenticated_client(
        email="user_isolation_b@example.com",
        password="SecureIsolationPassword123!",
        name="User B",
    )

    # User A uploads a dataset
    ds_a = upload_dataset(client, "user_a_secret.csv", classification_rows())
    ds_a_id = ds_a["id"]

    # User A sees it
    user_a_datasets = client.get("/api/datasets").json()
    assert any(d["id"] == ds_a_id for d in user_a_datasets)

    # User B lists datasets: must NOT see User A's dataset
    user_b_datasets = user_b_client.get("/api/datasets").json()
    assert not any(d["id"] == ds_a_id for d in user_b_datasets)

    # User B cannot preview User A's dataset (404)
    preview_b = user_b_client.get(f"/api/datasets/{ds_a_id}/preview")
    assert preview_b.status_code == 404

    # User B cannot profile User A's dataset (404)
    profile_b = user_b_client.get(f"/api/datasets/{ds_a_id}/profile")
    assert profile_b.status_code == 404

    # User B cannot delete User A's dataset (404)
    delete_b = user_b_client.delete(f"/api/datasets/{ds_a_id}")
    assert delete_b.status_code == 404

    # User B cannot trigger experiment on User A's dataset (404)
    exp_b = user_b_client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_a_id,
            "target_column": "target",
            "task_type": "binary_classification",
            "model_id": "logistic_regression",
        },
    )
    assert exp_b.status_code == 404

    # User A creates an experiment
    exp_a_res = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds_a_id,
            "target_column": "target",
            "task_type": "binary_classification",
            "model_id": "logistic_regression",
            "model_config": {"max_iter": 50},
            "preprocessing_config": {"test_size": 0.2},
            "random_seed": 42,
        },
    )
    assert exp_a_res.status_code == 200, exp_a_res.text
    exp_a_id = exp_a_res.json()["experiment_id"]

    # User B cannot view User A's experiment status or details
    assert user_b_client.get(f"/api/experiments/{exp_a_id}").status_code == 404
    assert user_b_client.get(f"/api/experiments/{exp_a_id}/status").status_code == 404
    assert user_b_client.get(f"/api/reports/{exp_a_id}/json").status_code == 404
    assert user_b_client.get(f"/api/reports/{exp_a_id}/html").status_code == 404
    assert user_b_client.get(f"/api/models/{exp_a_id}/schema").status_code == 404

    # User B cannot download or rename User A's dataset
    assert user_b_client.get(f"/api/datasets/{ds_a_id}/download").status_code == 404
    assert user_b_client.patch(f"/api/datasets/{ds_a_id}", json={"name": "stolen.csv"}).status_code == 404

    # User A can download and rename their own dataset
    dl_res = client.get(f"/api/datasets/{ds_a_id}/download")
    assert dl_res.status_code == 200
    assert "text/csv" in dl_res.headers.get("content-type", "")

    rename_res = client.patch(f"/api/datasets/{ds_a_id}", json={"name": "user_a_renamed.csv"})
    assert rename_res.status_code == 200
    assert rename_res.json()["name"] == "user_a_renamed.csv"

    # Search filter finds renamed dataset
    search_res = client.get("/api/datasets?q=renamed")
    assert search_res.status_code == 200
    assert any(d["id"] == ds_a_id for d in search_res.json())


def test_experiment_training_status_serialization_and_db_fallback(client):
    import torch
    import numpy as np
    from app.experiments.runner import _jobs, _jobs_lock

    ds = upload_dataset(client, "status_test.csv", classification_rows(count=60))
    res = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds["id"],
            "target_column": "target",
            "task_type": "binary_classification",
            "model_id": "logistic_regression",
            "model_config": {"max_iter": 50},
            "preprocessing_config": {"test_size": 0.2},
            "random_seed": 42,
        },
    )
    assert res.status_code == 200
    exp_id = res.json()["experiment_id"]

    # Wait for the background worker to finish so it doesn't race with our test injection
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        poll = client.get(f"/api/experiments/{exp_id}/status")
        if poll.status_code == 200 and poll.json()["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    # 1. Test in-memory job containing torch.device and numpy values
    with _jobs_lock:
        _jobs[exp_id] = {
            "experiment_id": exp_id,
            "status": "running",
            "progress": 45,
            "started_at": time.time() - 2.5,
            "message": "Epoch 5/10",
            "device": torch.device("cpu"),
            "metrics": {"loss": np.float32(0.354)},
            "training_history": [{"epoch": 1, "train_loss": np.float64(0.5)}],
            "error": None,
            "warning": None,
        }

    status_res = client.get(f"/api/experiments/{exp_id}/status")
    assert status_res.status_code == 200, status_res.text
    data = status_res.json()
    assert data["experiment_id"] == exp_id
    assert data["status"] == "running"
    assert data["progress"] == 45
    assert data["device"] == "cpu"
    assert isinstance(data["elapsed_seconds"], (int, float))
    assert data["elapsed_seconds"] >= 2.0
    assert abs(data["metrics"]["loss"] - 0.354) < 1e-3

    # 2. Test DB fallback when job is evicted from in-memory runner or server restarted
    with _jobs_lock:
        _jobs.pop(exp_id, None)

    fallback_res = client.get(f"/api/experiments/{exp_id}/status")
    assert fallback_res.status_code == 200, fallback_res.text
    fb_data = fallback_res.json()
    assert fb_data["experiment_id"] == exp_id
    assert fb_data["status"] == "completed"
    assert fb_data["progress"] == 100

    # 3. Test non-existent experiment returns 404
    missing_res = client.get("/api/experiments/non-existent-id/status")
    assert missing_res.status_code == 404


def test_pytorch_mlp_training_status_poll(client):
    ds = upload_dataset(client, "pytorch_status.csv", classification_rows(count=80))
    res = client.post(
        "/api/experiments",
        json={
            "dataset_id": ds["id"],
            "target_column": "target",
            "task_type": "binary_classification",
            "model_id": "pytorch_mlp",
            "model_config": {"epochs": 3, "batch_size": 16},
            "preprocessing_config": {"test_size": 0.2},
            "random_seed": 42,
        },
    )
    assert res.status_code == 200
    exp_id = res.json()["experiment_id"]

    deadline = time.monotonic() + 30
    terminal = False
    while time.monotonic() < deadline:
        poll_res = client.get(f"/api/experiments/{exp_id}/status")
        assert poll_res.status_code == 200, f"Poll returned HTTP {poll_res.status_code}: {poll_res.text}"
        poll_data = poll_res.json()
        assert poll_data["device"] in ("cpu", "cuda", None)
        if poll_data["status"] in ("completed", "failed"):
            terminal = True
            assert poll_data["status"] == "completed", f"MLP training failed: {poll_data.get('error')}"
            assert poll_data["progress"] == 100
            assert poll_data["metrics"] is not None
            assert "accuracy" in poll_data["metrics"]
            break
        time.sleep(0.2)

    assert terminal, "PyTorch MLP training timed out"


def make_demo_churn_csv():
    rows = []
    for index in range(120):
        tenure = (index * 11) % 72 + 1
        monthly_charges = 35 + ((index * 7) % 20) * 5
        contract = (
            "month-to-month"
            if index % 5 < 3
            else ("one-year" if index % 5 == 3 else "two-year")
        )
        support_calls = (index * 7) % 8
        internet = ["fiber", "dsl", "no"][index % 3]
        churn = (
            "Yes"
            if (contract == "month-to-month" and support_calls >= 3)
            or (tenure < 10 and monthly_charges > 80)
            else "No"
        )
        rows.append(
            {
                "tenure_months": tenure,
                "monthly_charges": float(f"{monthly_charges:.2f}"),
                "total_charges": float(f"{(tenure * monthly_charges):.2f}"),
                "contract_type": contract,
                "internet_service": internet,
                "payment_method": ["electronic", "credit_card", "bank_transfer"][
                    index % 3
                ],
                "num_support_calls": support_calls,
                "tech_support": "yes" if index % 2 == 0 else "no",
                "senior_citizen": 1 if index % 4 == 0 else 0,
                "churn": churn,
            }
        )
    buffer = io.StringIO()
    pd.DataFrame(rows).to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8")


def test_e2e_demo_churn_full_workflow(unauthenticated_client, monkeypatch, tmp_path):
    import builtins
    from types import SimpleNamespace
    from app.api import kaggle

    # 1. Register
    reg_res = unauthenticated_client.post(
        "/api/auth/register",
        json={
            "name": "E2E Churn Tester",
            "email": "churn_e2e_user@example.com",
            "password": "SecurePassword123!",
            "confirm_password": "SecurePassword123!",
        },
    )
    assert reg_res.status_code == 201, reg_res.text

    # 2. Login
    login_res = unauthenticated_client.post(
        "/api/auth/login",
        json={
            "email": "churn_e2e_user@example.com",
            "password": "SecurePassword123!",
        },
    )
    assert login_res.status_code == 200, login_res.text

    # 3. Upload 120-row demo churn dataset
    churn_bytes = make_demo_churn_csv()
    upload_res = unauthenticated_client.post(
        "/api/datasets/upload",
        files={"file": ("demo_churn_120.csv", churn_bytes, "text/csv")},
    )
    assert upload_res.status_code == 200, upload_res.text
    dataset = upload_res.json()
    dataset_id = dataset["id"]
    assert dataset["row_count"] == 120

    # 4. Data profile
    profile_res = unauthenticated_client.get(f"/api/datasets/{dataset_id}/profile")
    assert profile_res.status_code == 200, profile_res.text
    profile = profile_res.json()
    assert profile["n_rows"] == 120
    assert "columns" in profile

    # 5. Confirm target (churn, classification)
    suggest_res = unauthenticated_client.post(
        f"/api/datasets/{dataset_id}/suggest-task",
        json={"target_column": "churn"},
    )
    assert suggest_res.status_code == 200, suggest_res.text
    assert suggest_res.json()["suggestion"] == "binary_classification"

    dist_res = unauthenticated_client.get(
        f"/api/datasets/{dataset_id}/target-distribution?target_column=churn&task_type=binary_classification"
    )
    assert dist_res.status_code == 200, dist_res.text
    dist = dist_res.json()
    assert dist["type"] == "categorical"
    assert "counts" in dist

    # 6. Preprocessing config
    prep_cfg = {
        "test_size": 0.2,
        "random_seed": 42,
        "numeric_imputer": "median",
        "numeric_scaler": "standard",
        "categorical_imputer": "most_frequent",
        "categorical_encoding": "onehot",
        "drop_identifiers": True,
    }

    # 7. Train Logistic Regression and Random Forest
    lr_res = unauthenticated_client.post(
        "/api/experiments",
        json={
            "dataset_id": dataset_id,
            "target_column": "churn",
            "task_type": "binary_classification",
            "model_id": "logistic_regression",
            "model_config": {"max_iter": 300},
            "preprocessing_config": prep_cfg,
            "random_seed": 42,
        },
    )
    assert lr_res.status_code == 200, lr_res.text
    lr_exp_id = lr_res.json()["experiment_id"]

    rf_res = unauthenticated_client.post(
        "/api/experiments",
        json={
            "dataset_id": dataset_id,
            "target_column": "churn",
            "task_type": "binary_classification",
            "model_id": "random_forest",
            "model_config": {"n_estimators": 40, "max_depth": 6},
            "preprocessing_config": prep_cfg,
            "random_seed": 42,
        },
    )
    assert rf_res.status_code == 200, rf_res.text
    rf_exp_id = rf_res.json()["experiment_id"]

    # Poll status for both models
    for exp_id in (lr_exp_id, rf_exp_id):
        deadline = time.monotonic() + 30
        finished = False
        while time.monotonic() < deadline:
            st = unauthenticated_client.get(f"/api/experiments/{exp_id}/status")
            assert st.status_code == 200, st.text
            status_data = st.json()
            if status_data["status"] in ("completed", "failed"):
                assert status_data["status"] == "completed", status_data
                finished = True
                break
            time.sleep(0.1)
        assert finished, f"Experiment {exp_id} did not finish in time"

    # 8. List experiments
    list_res = unauthenticated_client.get("/api/experiments")
    assert list_res.status_code == 200, list_res.text
    exp_ids = {e["id"] for e in list_res.json()}
    assert {lr_exp_id, rf_exp_id} <= exp_ids

    # 9. Metrics (accuracy, F1, ROC-AUC)
    lr_exp = unauthenticated_client.get(f"/api/experiments/{lr_exp_id}").json()
    assert lr_exp["metrics"] is not None
    assert "accuracy" in lr_exp["metrics"]
    assert "f1" in lr_exp["metrics"]
    assert "roc_auc" in lr_exp["metrics"]

    rf_exp = unauthenticated_client.get(f"/api/experiments/{rf_exp_id}").json()
    assert rf_exp["metrics"] is not None
    assert "accuracy" in rf_exp["metrics"]
    assert "f1" in rf_exp["metrics"]
    assert "roc_auc" in rf_exp["metrics"]

    # 10. Feature importance and SHAP
    shap_res = unauthenticated_client.get(f"/api/experiments/{lr_exp_id}/explanations")
    assert shap_res.status_code == 200, shap_res.text
    shap_data = shap_res.json()
    assert "importances" in shap_data
    assert len(shap_data["importances"]) > 0
    assert "method" in shap_data

    # 11. Single prediction
    single_res = unauthenticated_client.post(
        f"/api/models/{lr_exp_id}/predict-single",
        json={
            "features": {
                "tenure_months": 12,
                "monthly_charges": 65.0,
                "total_charges": 780.0,
                "contract_type": "month-to-month",
                "internet_service": "fiber",
                "payment_method": "electronic",
                "num_support_calls": 4,
                "tech_support": "no",
                "senior_citizen": 0,
            }
        },
    )
    assert single_res.status_code == 200, single_res.text
    single_data = single_res.json()
    assert "prediction" in single_data

    # 12. Batch CSV prediction (file picker, FormData field "file", blob download)
    batch_rows = [
        {
            "tenure_months": 24,
            "monthly_charges": 45.0,
            "total_charges": 1080.0,
            "contract_type": "one-year",
            "internet_service": "dsl",
            "payment_method": "credit_card",
            "num_support_calls": 1,
            "tech_support": "yes",
            "senior_citizen": 0,
        },
        {
            "tenure_months": 2,
            "monthly_charges": 95.0,
            "total_charges": 190.0,
            "contract_type": "month-to-month",
            "internet_service": "fiber",
            "payment_method": "electronic",
            "num_support_calls": 5,
            "tech_support": "no",
            "senior_citizen": 0,
        },
    ]
    batch_bytes = make_csv(batch_rows)
    batch_res = unauthenticated_client.post(
        f"/api/models/{lr_exp_id}/predict-csv",
        files={"file": ("batch_input.csv", batch_bytes, "text/csv")},
    )
    assert batch_res.status_code == 200, batch_res.text
    assert "text/csv" in batch_res.headers.get("content-type", "")
    assert "prediction" in batch_res.text

    # 13. HTML and JSON report
    html_res = unauthenticated_client.get(f"/api/reports/{lr_exp_id}/html")
    assert html_res.status_code == 200, html_res.text
    assert "text/html" in html_res.headers.get("content-type", "")
    assert "<html" in html_res.text.lower()

    json_res = unauthenticated_client.get(f"/api/reports/{lr_exp_id}/json")
    assert json_res.status_code == 200, json_res.text
    report_json = json_res.json()
    assert report_json["id"] == lr_exp_id
    assert "metrics" in report_json

    # 14. Compare two experiments
    comp_res = unauthenticated_client.get(
        f"/api/reports/compare/csv?ids={lr_exp_id},{rf_exp_id}"
    )
    assert comp_res.status_code == 200, comp_res.text
    assert "text/csv" in comp_res.headers.get("content-type", "")
    assert lr_exp_id in comp_res.text
    assert rf_exp_id in comp_res.text

    # 15. Bootstrap synthetic data
    synth_res = unauthenticated_client.post(
        f"/api/datasets/{dataset_id}/synthesize",
        json={"method": "bootstrap", "num_rows": 40},
    )
    assert synth_res.status_code == 200, synth_res.text
    job_id = synth_res.json()["job_id"]

    deadline = time.monotonic() + 15
    synth_done = False
    while time.monotonic() < deadline:
        s_poll = unauthenticated_client.get(f"/api/datasets/synthesis/{job_id}/status")
        assert s_poll.status_code == 200, s_poll.text
        s_data = s_poll.json()
        if s_data["status"] in ("completed", "failed"):
            assert s_data["status"] == "completed", s_data
            synth_done = True
            break
        time.sleep(0.1)
    assert synth_done

    # 16. Kaggle credentials save and test (mocked)
    from app.core import config

    creds_path = tmp_path / "storage" / "kaggle.json"
    monkeypatch.setattr(config, "KAGGLE_CREDENTIALS_PATH", creds_path)
    monkeypatch.setattr(kaggle, "KAGGLE_CREDENTIALS_PATH", creds_path)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    save_kaggle_res = unauthenticated_client.post(
        "/api/settings/kaggle",
        json={"username": "churn_researcher", "key": "kaggle_secret_key_123"},
    )
    assert save_kaggle_res.status_code == 200, save_kaggle_res.text
    assert save_kaggle_res.json()["masked_key"].startswith("ka")

    class MockKaggleClient:
        def authenticate(self):
            pass

        def dataset_list(self, page):
            return []

    original_import = builtins.__import__

    def mock_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "kaggle.api.kaggle_api_extended":
            return SimpleNamespace(KaggleApi=MockKaggleClient)
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    test_kaggle_res = unauthenticated_client.post("/api/settings/kaggle/test")
    assert test_kaggle_res.status_code == 200, test_kaggle_res.text
    assert test_kaggle_res.json()["ok"] is True

    # 17. Delete dataset
    del_res = unauthenticated_client.delete(f"/api/datasets/{dataset_id}")
    assert del_res.status_code == 200, del_res.text
    assert del_res.json()["ok"] is True

    # 18. Logout
    logout_res = unauthenticated_client.post("/api/auth/logout")
    assert logout_res.status_code == 200, logout_res.text
    assert logout_res.json()["message"] in ("Signed out.", "Logged out")




def test_time_series_split_is_chronological():
    import numpy as np
    import pandas as pd
    from app.preprocessing.pipeline import build_preprocessing_pipeline

    n = 60
    dates = pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    df = pd.DataFrame({
        "date": dates,
        "sales": np.arange(n, dtype=float) * 1.5 + 10.0,
        "feature": np.sin(np.arange(n)),
    })
    prep = build_preprocessing_pipeline(
        df,
        "sales",
        "time_series",
        {"time_series_date_column": "date", "test_size": 0.2, "time_series_lags": [1, 7], "time_series_rolling_windows": [3]},
    )
    assert prep["is_time_series"] is True
    assert prep["test_dates"] is not None
    test_dates = pd.to_datetime(prep["test_dates"], format="%Y-%m-%d")
    assert test_dates.is_monotonic_increasing
    assert len(test_dates) == prep["n_test"]
    assert prep["n_train"] > prep["n_test"]


def test_time_series_lags_use_only_past_values():
    import numpy as np
    import pandas as pd
    from app.preprocessing.pipeline import build_preprocessing_pipeline

    n = 40
    dates = pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    sales = np.arange(n, dtype=float) * 10
    df = pd.DataFrame({
        "date": dates,
        "sales": sales,
    })
    lags = [1, 7, 14]
    windows = [3, 7]
    prep = build_preprocessing_pipeline(
        df,
        "sales",
        "time_series",
        {
            "time_series_date_column": "date",
            "time_series_lags": lags,
            "time_series_rolling_windows": windows,
            "numeric_scaler": "none",
        },
    )
    expected_rows = n - 14
    assert prep["n_train"] + prep["n_test"] == expected_rows
    feat_names = prep["feature_names"]
    assert any("month" in name for name in feat_names)
    assert any("weekday" in name for name in feat_names)
    assert any("is_weekend" in name for name in feat_names)
    for lag in lags:
        assert any(f"sales_lag_{lag}" in name for name in feat_names)


def test_time_series_experiment_trains_and_returns_mae_and_rmse(client):
    import pandas as pd

    n = 60
    dates = pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d")
    rows = [
        {
            "date": dates[i],
            "sales": float(50.0 + i * 2.0 + (i % 7) * 3.0),
            "promotions": int(i % 5 == 0),
        }
        for i in range(n)
    ]
    uploaded = upload_dataset(client, "test_ts_sales.csv", rows)
    dataset_id = uploaded["id"]

    created = client.post(
        "/api/experiments",
        json={
            "dataset_id": dataset_id,
            "target_column": "sales",
            "task_type": "time_series",
            "model_id": "linear_regression",
            "model_config": {"fit_intercept": True},
            "preprocessing_config": {
                "time_series_date_column": "date",
                "time_series_lags": [1, 7],
                "time_series_rolling_windows": [3],
                "test_size": 0.2,
            },
            "random_seed": 42,
        },
    )
    assert created.status_code == 200, created.text
    experiment_id = created.json()["experiment_id"]

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status_res = client.get(f"/api/experiments/{experiment_id}/status")
        assert status_res.status_code == 200, status_res.text
        status_data = status_res.json()
        if status_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert status_data["status"] == "completed", status_data
    results_res = client.get(f"/api/experiments/{experiment_id}/results")
    assert results_res.status_code == 200, results_res.text
    metrics = results_res.json()["metrics"]
    assert "mae" in metrics
    assert "rmse" in metrics
    assert "mape" in metrics
    assert "r2" in metrics
    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0

    forecast_data = results_res.json().get("forecast_data")
    assert forecast_data is not None and len(forecast_data) > 0
    assert "date" in forecast_data[0]
    assert "actual" in forecast_data[0]
    assert "forecast" in forecast_data[0]


def test_image_path_skipped_gracefully_when_torchvision_missing(monkeypatch):
    import numpy as np
    import pandas as pd
    import app.preprocessing.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "_image_dependencies_available", lambda: False)

    n = 30
    df = pd.DataFrame({
        "image_url": [f"https://example.com/images/sample_{i}.png" for i in range(n)],
        "target": np.arange(n, dtype=float) * 2.0,
        "feature_x": (np.arange(n) % 4).astype(float),
    })

    prep = pipeline_mod.build_preprocessing_pipeline(
        df,
        "target",
        "regression",
        {"numeric_scaler": "standard", "column_types": {"feature_x": "numeric"}},
    )
    assert prep is not None
    assert prep["n_train"] > 0
    assert "image_url" in prep["skipped_image_columns"]
    assert any("image_url" in w for w in prep["warnings"])


def test_image_embeddings_extracted_and_cached(tmp_path, monkeypatch):
    from PIL import Image
    import numpy as np
    import pandas as pd
    from app.preprocessing.pipeline import build_preprocessing_pipeline
    from app.core.config import STORAGE_DIR
    import torchvision.models

    orig_resnet18 = torchvision.models.resnet18
    monkeypatch.setattr(torchvision.models, "resnet18", lambda weights=None: orig_resnet18(weights=None))

    img_dir = tmp_path / "test_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_file = img_dir / "sample_img.png"
    img = Image.new("RGB", (32, 32), color=(200, 50, 50))
    img.save(img_file)

    n = 25
    df = pd.DataFrame({
        "img_path": [str(img_file)] * n,
        "target": np.arange(n, dtype=float),
    })

    prep = build_preprocessing_pipeline(
        df,
        "target",
        "regression",
        {"column_types": {"img_path": "image_path"}, "handle_constant": False},
    )
    assert prep is not None
    assert prep["n_features"] == 512
    cache_dir = STORAGE_DIR / "image_cache"
    assert cache_dir.exists()
    cached_files = list(cache_dir.glob("*.npy"))
    assert len(cached_files) > 0


def test_capabilities_reports_real_availability(client):
    res = client.get("/api/settings/capabilities")
    assert res.status_code == 200, res.text
    caps = res.json()
    item = next((c for c in caps if c["key"] == "text_images_timeseries"), None)
    assert item is not None
    assert item["available"] is True
    assert "Time-series forecasting is available." in item["note"]
    assert "ResNet-18 image embeddings are available." in item["note"]
    assert "is not accepted by the experiment API" not in item["note"]


def test_bearer_token_authentication_lifecycle(unauthenticated_client):
    from fastapi.testclient import TestClient
    from app.main import app

    email = "bearer_user@example.com"
    password = "StrongBearerPassword123!"

    # 1. Register returns a session token in the JSON body
    reg_res = unauthenticated_client.post(
        "/api/auth/register",
        json={
            "name": "Bearer Test User",
            "email": email,
            "password": password,
            "confirm_password": password,
        },
    )
    assert reg_res.status_code == 201, reg_res.text
    reg_data = reg_res.json()
    assert "token" in reg_data
    assert isinstance(reg_data["token"], str) and len(reg_data["token"]) > 20
    assert reg_data["user"]["email"] == email

    # 2. Login returns a session token in the JSON body
    login_res = unauthenticated_client.post(
        "/api/auth/login",
        json={"email": email, "password": password},
    )
    assert login_res.status_code == 200, login_res.text
    login_data = login_res.json()
    assert "token" in login_data
    token = login_data["token"]
    assert isinstance(token, str) and len(token) > 20

    # 3. Create a fresh client with NO cookies to simulate cross-site request
    with TestClient(app, cookies={}) as cross_site_client:
        # Request WITHOUT Bearer header returns 401
        no_header_res = cross_site_client.get("/api/auth/me")
        assert no_header_res.status_code == 401
        assert "Authentication required" in no_header_res.text

        # Request WITH Bearer header returns 200
        bearer_res = cross_site_client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert bearer_res.status_code == 200, bearer_res.text
        assert bearer_res.json()["user"]["email"] == email

        # Another protected endpoint with Bearer header returns 200
        datasets_res = cross_site_client.get(
            "/api/datasets",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert datasets_res.status_code == 200, datasets_res.text

        # 4. Logout invalidates the token
        logout_res = cross_site_client.post(
            "/api/auth/logout",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert logout_res.status_code == 200

        # Subsequent request with the logged-out token returns 401
        post_logout_res = cross_site_client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert post_logout_res.status_code == 401


def test_repeated_registration_returns_clear_message(unauthenticated_client):
    email = "repeat_user@example.com"
    password = "RepeatPassword123!"

    # First registration succeeds
    reg_1 = unauthenticated_client.post(
        "/api/auth/register",
        json={
            "name": "Repeat User",
            "email": email,
            "password": password,
            "confirm_password": password,
        },
    )
    assert reg_1.status_code == 201

    # Repeated registration returns clear message
    reg_2 = unauthenticated_client.post(
        "/api/auth/register",
        json={
            "name": "Repeat User",
            "email": email,
            "password": password,
            "confirm_password": password,
        },
    )
    assert reg_2.status_code == 409
    assert reg_2.json()["detail"] == "This email is already registered. Please sign in."


def test_dataset_reconstituted_from_database_when_file_deleted(client):
    from pathlib import Path
    from app.core.database import SessionLocal, DatasetRecord

    dataset = upload_dataset(client, "db_backed_data.csv", classification_rows(40))
    ds_id = dataset["id"]

    db = SessionLocal()
    record = db.query(DatasetRecord).filter(DatasetRecord.id == ds_id).first()
    assert record.file_content is not None
    assert len(record.file_content) > 0
    filepath = Path(record.filepath)
    db.close()

    # Simulate container restart wiping ephemeral disk
    if filepath.exists():
        filepath.unlink()
    assert not filepath.exists()

    # Preview should restore the file from DB and succeed
    preview_res = client.get(f"/api/datasets/{ds_id}/preview")
    assert preview_res.status_code == 200
    assert len(preview_res.json()["rows"]) == 40

    # Download should serve the CSV directly
    dl_res = client.get(f"/api/datasets/{ds_id}/download")
    assert dl_res.status_code == 200
    assert b"feature_a" in dl_res.content


def test_model_artifact_reconstituted_from_database_when_dir_deleted(client):
    from pathlib import Path
    import shutil
    from app.core.database import SessionLocal, ExperimentRecord

    dataset = upload_dataset(client, "db_model_data.csv", classification_rows(50))
    exp_res = client.post(
        "/api/experiments",
        json={
            "dataset_id": dataset["id"],
            "target_column": "target",
            "task_type": "binary_classification",
            "model_id": "logistic_regression",
            "model_config": {"max_iter": 100},
            "preprocessing_config": {"test_size": 0.2},
            "random_seed": 42,
        },
    )
    assert exp_res.status_code == 200
    exp_id = exp_res.json()["experiment_id"]

    # Wait for completion
    st = None
    for _ in range(50):
        st = client.get(f"/api/experiments/{exp_id}/status").json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)

    assert st["status"] == "completed"

    db = SessionLocal()
    exp_rec = db.query(ExperimentRecord).filter(ExperimentRecord.id == exp_id).first()
    assert exp_rec.artifact_data is not None
    assert len(exp_rec.artifact_data) > 0
    assert exp_rec.report_html is not None
    assert exp_rec.report_json is not None
    artifact_path = Path(exp_rec.artifact_path)
    db.close()

    # Simulate container restart wiping ephemeral disk
    if artifact_path.exists():
        shutil.rmtree(artifact_path, ignore_errors=True)
    assert not artifact_path.exists()

    # Single-row prediction reconstitutes artifacts from DB and succeeds
    pred_res = client.post(
        f"/api/models/{exp_id}/predict-single",
        json={"features": {"feature_a": 0.5, "feature_b": 1.0}},
    )
    assert pred_res.status_code == 200
    assert "prediction" in pred_res.json()

    # Reports work and download properly
    html_res = client.get(f"/api/reports/{exp_id}/html")
    assert html_res.status_code == 200
    assert "Experiment Report" in html_res.text


def test_startup_marks_running_jobs_as_interrupted():
    from app.core.database import SessionLocal, ExperimentRecord
    from app.main import _mark_interrupted_experiments_on_startup

    db = SessionLocal()
    orphaned_exp = ExperimentRecord(
        id="orphaned-test-run-123",
        owner_id="primary-user",
        dataset_id="ds-1",
        dataset_name="Test DS",
        target_column="target",
        task_type="binary_classification",
        model_name="Random Forest",
        status="running",
    )
    db.add(orphaned_exp)
    db.commit()
    db.close()

    # Trigger startup hook
    _mark_interrupted_experiments_on_startup()

    db = SessionLocal()
    updated = db.query(ExperimentRecord).filter(ExperimentRecord.id == "orphaned-test-run-123").first()
    assert updated.status == "failed: server restarted"
    assert "interrupted" in updated.error_message.lower()
    db.delete(updated)
    db.commit()
    db.close()


def test_storage_summary_endpoint(client):
    res = client.get("/api/settings/storage")
    assert res.status_code == 200
    data = res.json()
    assert "used_mb" in data
    assert "limit_mb" in data
    assert data["limit_mb"] == 300
    assert "backend" in data
    assert "datasets_count" in data
    assert "experiments_count" in data


def test_light_mode_disabled_models(monkeypatch, client):
    import app.core.config as config

    monkeypatch.setattr(config, "LIGHT_MODE", True)

    models = client.get("/api/experiments/models/available").json()
    torch_models = [m for m in models if m["id"] in ("pytorch_mlp", "tabnet", "ft_transformer")]
    for tm in torch_models:
        assert tm["disabled"] is True
        assert "Not available in light mode" in tm["disabled_reason"]

    # In light mode, attempting to train a torch model is rejected
    dataset = upload_dataset(client, "light_mode_ds.csv", classification_rows(30))
    res = client.post(
        "/api/experiments",
        json={
            "dataset_id": dataset["id"],
            "target_column": "target",
            "task_type": "binary_classification",
            "model_id": "pytorch_mlp",
            "model_config": {},
            "preprocessing_config": {"test_size": 0.2},
            "random_seed": 42,
        },
    )
    assert res.status_code == 400
    assert "not available in light mode" in res.json()["detail"].lower()


def test_column_detection_and_profiler_distinguish_ids_floats_and_categories():
    import numpy as np
    import pandas as pd
    from app.preprocessing.pipeline import detect_column_types
    from app.services.profiler import profile_dataset

    rows = 60
    df = pd.DataFrame({
        "customer_id": [f"CUST{i:04d}" for i in range(rows)],
        "monthly_charges": np.round(np.linspace(20.05, 119.95, rows), 2),
        "contract_type": ["month-to-month", "one-year", "two-year"] * (rows // 3),
        "feedback": [f"Customer described detailed onboarding experience number {i}" for i in range(rows)],
        "signup_date": pd.date_range("2025-01-01", periods=rows).astype(str),
        "churn": ["Yes" if i % 2 == 0 else "No" for i in range(rows)],
    })
    detected = detect_column_types(df)
    assert detected["customer_id"] == "identifier"
    assert detected["monthly_charges"] == "numeric"
    assert detected["contract_type"] == "categorical"
    assert detected["feedback"] == "text"
    assert detected["signup_date"] == "date"

    profile = profile_dataset(df)
    by_name = {c["name"]: c for c in profile["columns"]}
    assert by_name["contract_type"]["inferred_type"] == "categorical"
    assert by_name["signup_date"]["inferred_type"] == "datetime"
    assert by_name["monthly_charges"]["inferred_type"] == "numeric"


def test_xgboost_schema_single_batch_prediction_validation_and_history(client):
    import numpy as np

    rows = [
        {
            "customer_id": f"CUST{i:04d}",
            "tenure_months": (i % 48) + 1,
            "monthly_charges": round(30.0 + (i * 1.13), 2),
            "contract_type": ["month-to-month", "one-year", "two-year"][i % 3],
            "internet_service": ["fiber", "DSL", "no"][i % 3],
            "support_calls": i % 5,
            "churn": "Yes" if (i % 3 == 0 and (i % 5) >= 2) else "No",
        }
        for i in range(80)
    ]
    dataset = upload_dataset(client, "churn_debug_test.csv", rows)

    exp_res = client.post(
        "/api/experiments",
        json={
            "dataset_id": dataset["id"],
            "target_column": "churn",
            "task_type": "binary_classification",
            "model_id": "xgboost",
            "model_config": {"n_estimators": 20, "max_depth": 3},
            "preprocessing_config": {
                "test_size": 0.2,
                "categorical_imputer": "constant",
                "categorical_encoding": "onehot",
                "drop_identifiers": True,
            },
            "random_seed": 42,
        },
    )
    assert exp_res.status_code == 200, exp_res.text
    exp_id = exp_res.json()["experiment_id"]

    status = None
    for _ in range(80):
        status = client.get(f"/api/experiments/{exp_id}/status").json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert status["status"] == "completed", status

    # Schema should drop customer_id, retain monthly_charges, and expose dropdown options
    schema_res = client.get(f"/api/models/{exp_id}/schema")
    assert schema_res.status_code == 200, schema_res.text
    schema_data = schema_res.json()
    cols = {f["column"]: f for f in schema_data["input_schema"]}
    assert "customer_id" not in cols
    assert "monthly_charges" in cols
    assert cols["monthly_charges"]["input_type"] == "number"
    assert cols["contract_type"]["input_type"] == "select"
    assert set(cols["contract_type"]["options"]) == {"month-to-month", "one-year", "two-year"}

    # Single prediction with valid payload succeeds
    valid_pred = client.post(
        f"/api/models/{exp_id}/predict-single",
        json={
            "features": {
                "tenure_months": 12,
                "monthly_charges": 79.5,
                "contract_type": "month-to-month",
                "internet_service": "fiber",
                "support_calls": 3,
            }
        },
    )
    assert valid_pred.status_code == 200, valid_pred.text
    pred_body = valid_pred.json()
    assert pred_body["prediction"] in ("No", "Yes")
    assert set(pred_body["class_probabilities"].keys()) == {"No", "Yes"}

    # Invalid numeric input like "int64" returns clear HTTP 400 (never HTTP 500)
    bad_pred = client.post(
        f"/api/models/{exp_id}/predict-single",
        json={"features": {"tenure_months": "int64", "contract_type": "month-to-month"}},
    )
    assert bad_pred.status_code == 400
    assert "tenure_months" in bad_pred.json()["detail"]

    # Optional/empty inputs are cleanly imputed
    empty_pred = client.post(
        f"/api/models/{exp_id}/predict-single",
        json={"features": {"tenure_months": ""}},
    )
    assert empty_pred.status_code == 200, empty_pred.text
    assert len(empty_pred.json()["warnings"]) == 1

    # Batch CSV with extra column + target column works and preserves extra column
    batch_rows = [
        {
            "extra_note": "vip",
            "tenure_months": 10,
            "monthly_charges": 65.0,
            "contract_type": "two-year",
            "internet_service": "DSL",
            "support_calls": 0,
            "churn": "No",
        },
        {
            "extra_note": "new",
            "tenure_months": 2,
            "monthly_charges": 95.0,
            "contract_type": "month-to-month",
            "internet_service": "fiber",
            "support_calls": 4,
            "churn": "Yes",
        },
    ]
    batch_res = client.post(
        f"/api/models/{exp_id}/predict-csv",
        files={"file": ("batch.csv", make_csv(batch_rows), "text/csv")},
    )
    assert batch_res.status_code == 200, batch_res.text
    parsed_out = pd.read_csv(io.BytesIO(batch_res.content))
    assert list(parsed_out["extra_note"]) == ["vip", "new"]
    assert "churn" not in parsed_out.columns
    assert "prediction" in parsed_out.columns
    assert len(parsed_out) == 2

    # Batch CSV with missing required column returns HTTP 400
    missing_col_res = client.post(
        f"/api/models/{exp_id}/predict-csv",
        files={"file": ("bad.csv", make_csv([{"tenure_months": 5}]), "text/csv")},
    )
    assert missing_col_res.status_code == 400

    # Batch CSV with invalid numeric returns HTTP 400 (not 500)
    bad_num_rows = [dict(batch_rows[0], tenure_months="not_a_number")]
    bad_num_res = client.post(
        f"/api/models/{exp_id}/predict-csv",
        files={"file": ("badnum.csv", make_csv(bad_num_rows), "text/csv")},
    )
    assert bad_num_res.status_code == 400

    # Prediction history records both single and batch predictions
    hist_res = client.get(f"/api/models/{exp_id}/history")
    assert hist_res.status_code == 200, hist_res.text
    hist = hist_res.json()
    assert len(hist) >= 3
    modes = {item["mode"] for item in hist}
    assert {"single", "batch"} <= modes


def test_regression_metrics_includes_mse():
    import numpy as np
    from app.evaluation.metrics import compute_metrics

    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.0, 3.0, 3.0, 5.0])
    metrics = compute_metrics(y_true, y_pred, None, "regression")
    assert set(["mae", "mse", "rmse", "r2"]) <= metrics.keys()
    assert metrics["mse"] == pytest.approx(0.5, abs=1e-6)


def test_deep_models_available_save_reload_and_predict(tmp_path):
    import numpy as np
    import app.models.model_factory as mf

    if not (mf.is_torch_available() and mf.is_tabnet_available() and mf.is_ft_transformer_available()):
        pytest.skip("PyTorch / TabNet / FT-Transformer unavailable in this Python environment")

    rng = np.random.RandomState(42)
    X_tr = rng.randn(48, 5).astype(np.float32)
    X_val = rng.randn(16, 5).astype(np.float32)
    X_te = rng.randn(8, 5).astype(np.float32)
    y_bin_tr = (X_tr[:, 0] > 0).astype(int)
    y_bin_val = (X_val[:, 0] > 0).astype(int)
    y_ts_tr = (X_tr[:, 0] * 3.5 + 10.0).astype(np.float32)
    y_ts_val = (X_val[:, 0] * 3.5 + 10.0).astype(np.float32)

    for model_id, task, yt, yv in [
        ("tabnet", "binary_classification", y_bin_tr, y_bin_val),
        ("ft_transformer", "binary_classification", y_bin_tr, y_bin_val),
        ("ft_transformer", "time_series", y_ts_tr, y_ts_val),
        ("pytorch_mlp", "binary_classification", y_bin_tr, y_bin_val),
    ]:
        model = mf.build_model(model_id, task, {"max_epochs": 2, "epochs": 2, "batch_size": 16, "patience": 2})
        model.fit(X_tr, yt, X_val, y_val=yv)
        preds = model.predict(X_te)
        ext = "pt" if model_id == "pytorch_mlp" else "pkl"
        save_path = str(tmp_path / f"{model_id}_{task}.{ext}")
        model.save(save_path)

        # Simulate fresh process where module-level torch hasn't been cached yet
        mf.torch = None
        reloaded = mf.load_model_wrapper(save_path, model_id)
        reloaded_preds = reloaded.predict(X_te)
        assert np.allclose(preds, reloaded_preds)
        if task == "time_series":
            # Verify continuous regression predictions (not argmax integers)
            assert np.std(reloaded_preds) > 0.01


def test_boolean_and_numeric_categorical_prediction_parity(client):
    rows = [
        {
            "tenure": 5 + i,
            "is_vip": bool(i % 2 == 0),
            "tier_code": (i % 3) + 1,
            "plan": ["basic", "pro", "enterprise"][i % 3],
            "churn": "Yes" if (i % 2 == 0 and (i % 3) == 0) else "No",
        }
        for i in range(60)
    ]
    dataset = upload_dataset(client, "bool_intcat_test.csv", rows)

    exp_res = client.post(
        "/api/experiments",
        json={
            "dataset_id": dataset["id"],
            "target_column": "churn",
            "task_type": "binary_classification",
            "model_id": "random_forest",
            "model_config": {"n_estimators": 15, "max_depth": 4},
            "preprocessing_config": {
                "test_size": 0.2,
                "categorical_encoding": "onehot",
                "column_types": {"tier_code": "categorical"},
            },
            "random_seed": 42,
        },
    )
    assert exp_res.status_code == 200, exp_res.text
    exp_id = exp_res.json()["experiment_id"]

    status = None
    for _ in range(60):
        status = client.get(f"/api/experiments/{exp_id}/status").json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert status["status"] == "completed", status

    schema = client.get(f"/api/models/{exp_id}/schema").json()
    cols = {f["column"]: f for f in schema["input_schema"]}
    assert cols["is_vip"]["input_type"] == "select"
    assert set(cols["is_vip"]["options"]) == {"true", "false"}
    assert cols["tier_code"]["input_type"] == "select"
    assert set(cols["tier_code"]["options"]) == {"1", "2", "3"}

    # Predict using string values from dropdowns (including "true" for bool and "2" for int category)
    pred_res = client.post(
        f"/api/models/{exp_id}/predict-single",
        json={"features": {"tenure": 18, "is_vip": "true", "tier_code": "2", "plan": "pro"}},
    )
    assert pred_res.status_code == 200, pred_res.text
    assert pred_res.json()["prediction"] in ("No", "Yes")

    # Verify schema still works even after deleting the source dataset
    del_res = client.delete(f"/api/datasets/{dataset['id']}")
    assert del_res.status_code == 200
    schema_after = client.get(f"/api/models/{exp_id}/schema")
    assert schema_after.status_code == 200


def test_tabnet_and_ft_transformer_end_to_end_api(client):
    import app.models.model_factory as mf

    if not (mf.is_torch_available() and mf.is_tabnet_available() and mf.is_ft_transformer_available()):
        pytest.skip("PyTorch / TabNet / FT-Transformer unavailable in this Python environment")

    rows = [
        {
            "f1": float(i % 10),
            "f2": float((i * 3) % 7),
            "cat": ["red", "blue", "green"][i % 3],
            "target": int((i % 10) > 4),
        }
        for i in range(60)
    ]
    dataset = upload_dataset(client, "deep_models_e2e.csv", rows)

    for model_id in ("tabnet", "ft_transformer"):
        exp_res = client.post(
            "/api/experiments",
            json={
                "dataset_id": dataset["id"],
                "target_column": "target",
                "task_type": "binary_classification",
                "model_id": model_id,
                "model_config": {"max_epochs": 2, "batch_size": 16, "patience": 2},
                "preprocessing_config": {"test_size": 0.2},
                "random_seed": 42,
            },
        )
        assert exp_res.status_code == 200, exp_res.text
        exp_id = exp_res.json()["experiment_id"]

        status = None
        for _ in range(120):
            status = client.get(f"/api/experiments/{exp_id}/status").json()
            if status["status"] in ("completed", "failed"):
                break
            time.sleep(0.25)
        assert status["status"] == "completed", f"{model_id} failed: {status}"
        assert "accuracy" in status["metrics"]

        pred_res = client.post(
            f"/api/models/{exp_id}/predict-single",
            json={"features": {"f1": 7, "f2": 3, "cat": "red"}},
        )
        assert pred_res.status_code == 200, pred_res.text
        assert pred_res.json()["prediction"] in ("0", "1")
        assert "class_probabilities" in pred_res.json()

        batch_res = client.post(
            f"/api/models/{exp_id}/predict-csv",
            files={"file": ("deep_batch.csv", make_csv(rows[:3]), "text/csv")},
        )
        assert batch_res.status_code == 200, batch_res.text

        expl_res = client.get(f"/api/experiments/{exp_id}/explanations")
        assert expl_res.status_code == 200, expl_res.text

        html_res = client.get(f"/api/reports/{exp_id}/html")
        assert html_res.status_code == 200, html_res.text


def test_constant_categorical_imputer_handles_integer_categories_and_nulls(client):
    rows = [
        {
            "num": 10.0 + i,
            "tier_code": (i % 3) + 1,
            "target": "Yes" if i % 2 == 0 else "No",
        }
        for i in range(40)
    ]
    dataset = upload_dataset(client, "const_intcat.csv", rows)

    exp_res = client.post(
        "/api/experiments",
        json={
            "dataset_id": dataset["id"],
            "target_column": "target",
            "task_type": "binary_classification",
            "model_id": "logistic_regression",
            "model_config": {"max_iter": 100},
            "preprocessing_config": {
                "test_size": 0.2,
                "categorical_imputer": "constant",
                "categorical_encoding": "onehot",
                "column_types": {"tier_code": "categorical"},
            },
            "random_seed": 42,
        },
    )
    assert exp_res.status_code == 200, exp_res.text
    exp_id = exp_res.json()["experiment_id"]

    status = None
    for _ in range(60):
        status = client.get(f"/api/experiments/{exp_id}/status").json()
        if status["status"] in ("completed", "failed"):
            break
        time.sleep(0.1)
    assert status["status"] == "completed", status

    # Predicting with missing tier_code (imputed to 'missing') should succeed without ColumnTransformer error
    pred_res = client.post(
        f"/api/models/{exp_id}/predict-single",
        json={"features": {"num": 15.0}},
    )
    assert pred_res.status_code == 200, pred_res.text
    assert pred_res.json()["prediction"] in ("No", "Yes")

    batch_res = client.post(
        f"/api/models/{exp_id}/predict-csv",
        files={
            "file": (
                "const_batch.csv",
                make_csv([{"num": 15.0, "tier_code": None}, {"num": 22.0, "tier_code": 2}]),
                "text/csv",
            )
        },
    )
    assert batch_res.status_code == 200, batch_res.text
    out_df = pd.read_csv(io.BytesIO(batch_res.content))
    assert len(out_df) == 2
    assert "prediction" in out_df.columns


def test_predictions_module_binary_multiclass_regression_and_history_e2e(client):
    def _wait_complete(exp_id):
        for _ in range(80):
            st = client.get(f"/api/experiments/{exp_id}/status").json()
            if st["status"] in ("completed", "failed"):
                return st
            time.sleep(0.1)
        raise AssertionError(f"Experiment {exp_id} timed out")

    # 1. Binary classification (churn: Yes/No)
    bin_rows = [
        {
            "tenure": 1 + (i % 48),
            "plan": ["basic", "pro"][i % 2],
            "churn": "Yes" if (i % 48) < 15 else "No",
        }
        for i in range(50)
    ]
    bin_ds = upload_dataset(client, "e2e_bin_churn.csv", bin_rows)
    assert client.post(f"/api/datasets/{bin_ds['id']}/suggest-task", json={"target_column": "churn"}).json()["suggestion"] == "binary_classification"
    bin_exp = client.post("/api/experiments", json={
        "dataset_id": bin_ds["id"],
        "target_column": "churn",
        "task_type": "binary_classification",
        "model_id": "logistic_regression",
        "model_config": {"max_iter": 200},
        "preprocessing_config": {"test_size": 0.2},
        "random_seed": 42,
    }).json()["experiment_id"]
    assert _wait_complete(bin_exp)["status"] == "completed"

    bin_schema = client.get(f"/api/models/{bin_exp}/schema").json()
    assert bin_schema["target_is_categorical"] is True
    assert bin_schema["model_name"] == "Logistic Regression"

    # Target column sent accidentally is excluded; missing 'plan' is imputed and listed
    bin_single = client.post(f"/api/models/{bin_exp}/predict-single", json={
        "features": {"tenure": 5, "churn": "Yes"}
    })
    assert bin_single.status_code == 200, bin_single.text
    bs = bin_single.json()
    assert bs["output_type"] == "class"
    assert bs["prediction"] in ("Yes", "No")
    assert set(bs["class_probabilities"].keys()) == {"No", "Yes"}
    assert "plan" in bs["imputed_fields"]
    assert any("churn" in w for w in bs["warnings"])

    # Invalid numeric value returns 400
    assert client.post(f"/api/models/{bin_exp}/predict-single", json={"features": {"tenure": "bad_num"}}).status_code == 400

    # 2. Multiclass classification (3 classes)
    mc_rows = [
        {
            "petal": float((i % 3) * 3 + (i % 5) * 0.1),
            "sepal": float((i % 3) * 2 + 1.0),
            "species": ["setosa", "versicolor", "virginica"][i % 3],
        }
        for i in range(60)
    ]
    mc_ds = upload_dataset(client, "e2e_multiclass.csv", mc_rows)
    assert client.post(f"/api/datasets/{mc_ds['id']}/suggest-task", json={"target_column": "species"}).json()["suggestion"] == "multiclass_classification"
    mc_exp = client.post("/api/experiments", json={
        "dataset_id": mc_ds["id"],
        "target_column": "species",
        "task_type": "multiclass_classification",
        "model_id": "random_forest",
        "model_config": {"n_estimators": 15, "max_depth": 4},
        "preprocessing_config": {"test_size": 0.2},
        "random_seed": 42,
    }).json()["experiment_id"]
    assert _wait_complete(mc_exp)["status"] == "completed"

    mc_single = client.post(f"/api/models/{mc_exp}/predict-single", json={"features": {"petal": 6.2, "sepal": 5.0}})
    assert mc_single.status_code == 200, mc_single.text
    mcs = mc_single.json()
    assert mcs["output_type"] == "class"
    assert mcs["task_type"] == "multiclass_classification"
    assert mcs["prediction"] in {"setosa", "versicolor", "virginica"}
    assert set(mcs["class_probabilities"].keys()) == {"setosa", "versicolor", "virginica"}

    mc_batch = client.post(
        f"/api/models/{mc_exp}/predict-csv",
        files={"file": ("mc.csv", make_csv([
            {"note": "row1", "petal": 0.2, "sepal": 1.0, "species": "setosa"},
            {"note": "row2", "petal": 6.2, "sepal": 5.0, "species": "virginica"},
        ]), "text/csv")},
    )
    assert mc_batch.status_code == 200, mc_batch.text
    mc_df = pd.read_csv(io.BytesIO(mc_batch.content))
    assert list(mc_df["note"]) == ["row1", "row2"]
    assert "species" not in mc_df.columns
    assert {"prediction", "prob_setosa", "prob_versicolor", "prob_virginica"} <= set(mc_df.columns)

    # 3. Regression (numerical target)
    reg_rows = [
        {
            "sqft": float(800 + i * 25),
            "bedrooms": (i % 4) + 1,
            "price": float(100000 + i * 3500 + (i % 4) * 5000),
        }
        for i in range(60)
    ]
    reg_ds = upload_dataset(client, "e2e_regression.csv", reg_rows)
    assert client.post(f"/api/datasets/{reg_ds['id']}/suggest-task", json={"target_column": "price"}).json()["suggestion"] == "regression"
    reg_exp = client.post("/api/experiments", json={
        "dataset_id": reg_ds["id"],
        "target_column": "price",
        "task_type": "regression",
        "model_id": "linear_regression",
        "model_config": {},
        "preprocessing_config": {"test_size": 0.2},
        "random_seed": 42,
    }).json()["experiment_id"]
    assert _wait_complete(reg_exp)["status"] == "completed"

    reg_schema = client.get(f"/api/models/{reg_exp}/schema").json()
    assert reg_schema["target_is_categorical"] is False

    reg_single = client.post(f"/api/models/{reg_exp}/predict-single", json={"features": {"sqft": 1500, "bedrooms": 3}})
    assert reg_single.status_code == 200, reg_single.text
    rs = reg_single.json()
    assert rs["output_type"] == "numeric"
    assert rs["task_type"] == "regression"
    assert isinstance(rs["prediction"], (int, float))
    assert "class_probabilities" not in rs

    reg_batch = client.post(
        f"/api/models/{reg_exp}/predict-csv",
        files={"file": ("reg.csv", make_csv([
            {"listing_id": "L1", "sqft": 1000, "bedrooms": 2, "price": 120000},
            {"listing_id": "L2", "sqft": 2000, "bedrooms": 4, "price": 250000},
        ]), "text/csv")},
    )
    assert reg_batch.status_code == 200, reg_batch.text
    reg_df = pd.read_csv(io.BytesIO(reg_batch.content))
    assert list(reg_df["listing_id"]) == ["L1", "L2"]
    assert "price" not in reg_df.columns
    assert pd.api.types.is_numeric_dtype(reg_df["prediction"])

    # 4. Cross-experiment prediction history includes model, dataset, type, and timestamp
    all_hist = client.get("/api/models/history/all")
    assert all_hist.status_code == 200, all_hist.text
    entries = all_hist.json()
    exp_ids_seen = {item["experiment_id"] for item in entries}
    assert {bin_exp, mc_exp, reg_exp} <= exp_ids_seen
    for item in entries:
        assert item["model_name"]
        assert item["dataset_name"]
        assert item["task_type"]
        assert item["created_at"]


def test_health_docs_db_check_and_vercel_cors(client, unauthenticated_client, monkeypatch):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert res.json()["database"] == "ok"

    docs_res = client.get("/api/docs")
    assert docs_res.status_code == 200

    import app.main as main_mod
    monkeypatch.setattr(main_mod, "check_db_health", lambda: (False, "connection refused"))
    unhealthy = client.get("/api/health")
    assert unhealthy.status_code == 503
    assert unhealthy.json()["status"] == "error"
    assert unhealthy.json()["database"] == "unavailable"

    cors_res = unauthenticated_client.options(
        "/api/auth/login",
        headers={
            "Origin": "https://tabular-ai-research-lab.vercel.app",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type,Authorization",
        },
    )
    assert cors_res.status_code == 200
    assert cors_res.headers.get("access-control-allow-origin") == "https://tabular-ai-research-lab.vercel.app"


