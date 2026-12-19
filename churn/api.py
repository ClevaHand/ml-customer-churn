from functools import lru_cache

from fastapi import FastAPI

from churn.modeling import load_or_train, predict
from churn.schemas import PredictionRequest, PredictionResponse

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")


@lru_cache(maxsize=1)
def get_bundle():
    return load_or_train()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    bundle = get_bundle()
    return {"best_model": bundle["best_model"], "train_rows": bundle["train_rows"],
            "test_rows": bundle["test_rows"],
            "models": {name: result["metrics"] for name, result in bundle["models"].items()}}


@app.post("/predict", response_model=PredictionResponse)
def predict_customer(request: PredictionRequest):
    return predict(get_bundle(), request.customer.model_dump(), request.model)
