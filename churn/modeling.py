"""Training, evaluation and prediction with leakage-safe pipelines."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import FEATURES, CATEGORICAL, NUMERIC, generate_data, prepare_data

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "artifacts" / "models.joblib"
MODEL_NAMES = ("Logistic Regression", "Random Forest")


def make_pipeline(model):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                            ("encode", OneHotEncoder(handle_unknown="ignore"))])
    transform = ColumnTransformer([("numeric", numeric, NUMERIC),
                                   ("categorical", categorical, CATEGORICAL)])
    return Pipeline([("preprocess", transform), ("model", model)])


def feature_importance(pipeline) -> dict[str, float]:
    prep = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    weights = (np.abs(model.coef_[0]) if hasattr(model, "coef_")
               else model.feature_importances_)
    names = list(NUMERIC)
    encoder = prep.named_transformers_["categorical"].named_steps["encode"]
    for col, values in zip(CATEGORICAL, encoder.categories_):
        names.extend([col] * len(values))
    grouped = dict.fromkeys(FEATURES, 0.0)
    for name, weight in zip(names, weights):
        grouped[name] += float(weight)
    total = sum(grouped.values()) or 1
    return {k: v / total for k, v in sorted(grouped.items(), key=lambda x: -x[1])}


def train(frame: pd.DataFrame | None = None) -> dict:
    X, y = prepare_data(generate_data() if frame is None else frame)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.25, random_state=42, stratify=y)
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=.2, random_state=42, stratify=y_train)
    estimators = [LogisticRegression(max_iter=1000, random_state=42),
                  RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                         random_state=42, n_jobs=1)]
    results = {}
    for name, estimator in zip(MODEL_NAMES, estimators):
        pipeline = make_pipeline(estimator)
        pipeline.fit(X_fit, y_fit)
        validation_auc = roc_auc_score(y_val, pipeline.predict_proba(X_val)[:, 1])
        pipeline.fit(X_train, y_train)
        prob = pipeline.predict_proba(X_test)[:, 1]
        pred = (prob >= .5).astype(int)
        fpr, tpr, _ = roc_curve(y_test, prob)
        metrics = {"accuracy": accuracy_score(y_test, pred),
                   "precision": precision_score(y_test, pred, zero_division=0),
                   "recall": recall_score(y_test, pred, zero_division=0),
                   "f1": f1_score(y_test, pred, zero_division=0),
                   "roc_auc": roc_auc_score(y_test, prob)}
        results[name] = {"pipeline": pipeline, "metrics": metrics, "validation_auc": validation_auc,
                         "importance": feature_importance(pipeline),
                         "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()}}
    best = max(results, key=lambda name: results[name]["validation_auc"])
    data = X.copy()
    data["churn"] = y
    return {"models": results, "best_model": best, "train_rows": len(X_train),
            "test_rows": len(X_test), "data": data}


def save_bundle(bundle: dict, path: Path = ARTIFACT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    report = {"best_model": bundle["best_model"], "train_rows": bundle["train_rows"],
              "test_rows": bundle["test_rows"],
              "metrics": {k: v["metrics"] for k, v in bundle["models"].items()}}
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


def load_or_train(path: Path = ARTIFACT) -> dict:
    # Only load artifacts generated locally by this project.
    return joblib.load(path) if path.exists() else train()


def predict(bundle: dict, customer: dict, model_name: str | None = None) -> dict:
    name = model_name or bundle["best_model"]
    if name not in bundle["models"]:
        raise ValueError("Unknown model")
    row = pd.DataFrame([{key: customer[key] for key in FEATURES}])
    probability = float(bundle["models"][name]["pipeline"].predict_proba(row)[0, 1])
    risk = "High" if probability >= .7 else "Medium" if probability >= .4 else "Low"
    action = {"High": "Retention offer and customer support follow-up",
              "Medium": "Proactive check-in and service review",
              "Low": "Continue routine customer engagement"}[risk]
    return {"model": name, "churn_probability": probability, "risk": risk,
            "recommended_action": action}
