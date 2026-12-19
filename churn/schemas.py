from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    monthly_charges: float = Field(ge=0, le=10000, allow_inf_nan=False)
    tenure_months: int = Field(ge=0, le=1200)
    support_tickets: int = Field(ge=0, le=10000)
    internet_service: Literal["DSL", "Fiber optic", "None"]
    payment_method: Literal["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
    auto_pay: Literal["Yes", "No"]
    late_payments: int = Field(ge=0, le=10000)


class PredictionRequest(BaseModel):
    customer: Customer
    model: Literal["Logistic Regression", "Random Forest"] | None = None


class PredictionResponse(BaseModel):
    model: str
    churn_probability: float
    risk: Literal["High", "Medium", "Low"]
    recommended_action: str
