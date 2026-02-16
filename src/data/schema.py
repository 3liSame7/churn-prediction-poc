from pydantic import BaseModel, Field
from typing import Literal
from enum import Enum


class InternetType(str, Enum):
    DSL = "DSL"
    FIBER = "Fiber optic"
    NONE = "No"


class ContractType(str, Enum):
    MONTHLY = "Month-to-month"
    ONE_YEAR = "One year"
    TWO_YEAR = "Two year"


class PaymentType(str, Enum):
    E_CHECK = "Electronic check"
    MAIL_CHECK = "Mailed check"
    BANK_TRANSFER = "Bank transfer (automatic)"
    CREDIT_CARD = "Credit card (automatic)"


class CustomerFeatures(BaseModel):
    """Input features for churn prediction."""

    gender: Literal["Male", "Female"] = "Male"
    senior_citizen: int = Field(default=0, ge=0, le=1)
    is_married: Literal["Yes", "No"] = "No"
    dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(default=12, ge=0, le=72)
    phone_service: Literal["Yes", "No"] = "Yes"
    dual: Literal["Yes", "No", "No phone service"] = "No"
    internet_service: InternetType = InternetType.DSL
    online_security: Literal["Yes", "No", "No internet service"] = "No"
    online_backup: Literal["Yes", "No", "No internet service"] = "No"
    device_protection: Literal["Yes", "No", "No internet service"] = "No"
    tech_support: Literal["Yes", "No", "No internet service"] = "No"
    streaming_tv: Literal["Yes", "No", "No internet service"] = "No"
    streaming_movies: Literal["Yes", "No", "No internet service"] = "No"
    contract: ContractType = ContractType.MONTHLY
    paperless_billing: Literal["Yes", "No"] = "Yes"
    payment_method: PaymentType = PaymentType.E_CHECK
    monthly_charges: float = Field(default=50.0, ge=0)
    total_charges: float = Field(default=0.0, ge=0)


class PredictionResult(BaseModel):
    churn: Literal["Yes", "No"]
    probability: float = Field(ge=0.0, le=1.0)
    risk_level: Literal["Low", "Medium", "High"]
    top_factors: list[str] = []
