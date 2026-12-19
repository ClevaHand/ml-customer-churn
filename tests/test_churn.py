import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn.data import generate_data, prepare_data
from churn.modeling import train, predict, save_bundle, load_or_train
from churn.schemas import Customer
from churn.api import app, get_bundle

CUSTOMER = {"contract_type": "Month-to-month", "monthly_charges": 85.0,
            "tenure_months": 6, "support_tickets": 3, "internet_service": "Fiber optic",
            "payment_method": "Electronic check", "auto_pay": "No", "late_payments": 2}


@pytest.fixture(scope="module")
def bundle():
    return train(generate_data(600))


def test_data_reproducible_and_validated():
    pd.testing.assert_frame_equal(generate_data(100), generate_data(100))
    X, y = prepare_data(generate_data(100))
    assert len(X) == len(y) == 100
    with pytest.raises(ValueError, match="Missing columns"):
        prepare_data(X)


def test_models_and_persistence(bundle, tmp_path):
    assert set(bundle["models"]) == {"Logistic Regression", "Random Forest"}
    for result in bundle["models"].values():
        assert set(result["metrics"]) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
        assert all(0 <= x <= 1 for x in result["metrics"].values())
    path = tmp_path / "models.joblib"
    save_bundle(bundle, path)
    assert path.with_suffix(".json").exists()
    loaded = load_or_train(path)
    assert predict(loaded, CUSTOMER) == predict(bundle, CUSTOMER)


def test_api(bundle):
    app.dependency_overrides.clear()
    get_bundle.cache_clear()
    # Replace the cached loader for this test without training the default dataset.
    from unittest.mock import patch
    with patch("churn.api.get_bundle", return_value=bundle):
        client = TestClient(app)
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 200
        response = client.post("/predict", json={"customer": CUSTOMER})
        assert response.status_code == 200
        assert 0 <= response.json()["churn_probability"] <= 1
        assert client.post("/predict", json={"customer": {**CUSTOMER, "tenure_months": -1}}).status_code == 422


def test_schema_rejects_invalid_category():
    with pytest.raises(ValueError):
        Customer(**{**CUSTOMER, "contract_type": "unknown"})
