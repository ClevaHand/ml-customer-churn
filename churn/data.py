"""Reproducible synthetic telecom data and input validation."""
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = ["contract_type", "monthly_charges", "tenure_months", "support_tickets",
            "internet_service", "payment_method", "auto_pay", "late_payments"]
CATEGORICAL = ["contract_type", "internet_service", "payment_method", "auto_pay"]
NUMERIC = ["monthly_charges", "tenure_months", "support_tickets", "late_payments"]
TARGET = "churn"
CATEGORIES = {
    "contract_type": ["Month-to-month", "One year", "Two year"],
    "internet_service": ["DSL", "Fiber optic", "None"],
    "payment_method": ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
    "auto_pay": ["Yes", "No"],
}


def generate_data(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    contract = rng.choice(CATEGORIES["contract_type"], n, p=[.55, .25, .20])
    internet = rng.choice(CATEGORIES["internet_service"], n, p=[.35, .50, .15])
    payment = rng.choice(CATEGORIES["payment_method"], n)
    auto = rng.choice(CATEGORIES["auto_pay"], n)
    tenure = rng.integers(0, 73, n)
    charges = np.round(np.clip(35 + (internet == "Fiber optic") * 35
                               - (internet == "None") * 15 + rng.normal(0, 12, n), 15, 150), 2)
    tickets = rng.poisson(1.1 + (internet == "Fiber optic") * .5)
    late = rng.binomial(6, .17, n)
    log_odds = (-1.55 + (contract == "Month-to-month") * 1.15
                - (contract == "Two year") * .7 + (charges - 65) * .018
                - tenure * .025 + tickets * .25 + late * .27
                + (payment == "Electronic check") * .35 - (auto == "Yes") * .3)
    probability = 1 / (1 + np.exp(-log_odds))
    return pd.DataFrame({"customer_id": [f"C{i:06d}" for i in range(1, n + 1)],
                         "contract_type": contract, "monthly_charges": charges,
                         "tenure_months": tenure, "support_tickets": tickets,
                         "internet_service": internet, "payment_method": payment,
                         "auto_pay": auto, "late_payments": late,
                         "churn": rng.binomial(1, probability)})


def prepare_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate target and columns. Missing feature values are imputed in the pipeline."""
    missing = set(FEATURES + [TARGET]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    frame = frame.drop_duplicates().copy()
    if frame.empty or frame[TARGET].isna().any() or not frame[TARGET].isin([0, 1]).all():
        raise ValueError("Churn must contain only 0 and 1, with no missing values")
    for col in NUMERIC:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        if (frame[col].dropna() < 0).any():
            raise ValueError(f"{col} cannot be negative")
    for col, values in CATEGORIES.items():
        if not frame[col].dropna().isin(values).all():
            raise ValueError(f"Unexpected value in {col}")
    return frame[FEATURES], frame[TARGET].astype(int)


def write_sample(path: Path, n: int = 3000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_data(n).to_csv(path, index=False)
