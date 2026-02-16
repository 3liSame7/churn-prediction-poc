import pandas as pd
import numpy as np


SERVICE_COLS = [
    "Online_Security", "Online_Backup", "Device_Protection",
    "Tech_Support", "Streaming_TV", "Streaming_Movies"
]


def add_engineered_features(df):
    """Create derived features from raw customer data."""
    out = df.copy()

    for col in SERVICE_COLS:
        out[col] = out[col].replace("No internet service", "No")
    out["Dual"] = out["Dual"].replace("No phone service", "No")

    bins = [0, 12, 24, 48, 72]
    labels = ["0-12m", "13-24m", "25-48m", "49-72m"]
    out["tenure_group"] = pd.cut(out["tenure"], bins=bins, labels=labels, include_lowest=True)

    out["total_services"] = (
        out[SERVICE_COLS].apply(lambda row: (row == "Yes").sum(), axis=1)
    )

    out["has_security_bundle"] = (
        (out["Online_Security"] == "Yes") & (out["Online_Backup"] == "Yes")
    ).astype(int)

    out["avg_monthly_charge"] = out["Total_Charges"] / out["tenure"].clip(lower=1)

    out["is_new_customer"] = (out["tenure"] <= 6).astype(int)

    out["has_streaming"] = (
        (out["Streaming_TV"] == "Yes") | (out["Streaming_Movies"] == "Yes")
    ).astype(int)

    out["charge_per_service"] = out["Monthly_Charges"] / (out["total_services"] + 1)
    out["tenure_x_monthly"] = out["tenure"] * out["Monthly_Charges"]

    return out


def get_feature_columns():
    """Column type lists for the preprocessor."""

    numeric = [
        "tenure", "Monthly_Charges", "Total_Charges",
        "total_services", "avg_monthly_charge",
        "charge_per_service", "tenure_x_monthly"
    ]

    binary_passthrough = [
        "Senior_Citizen", "has_security_bundle",
        "is_new_customer", "has_streaming"
    ]

    categorical = [
        "gender", "Is_Married", "Dependents", "Phone_Service",
        "Dual", "Internet_Service", "Online_Security", "Online_Backup",
        "Device_Protection", "Tech_Support", "Streaming_TV",
        "Streaming_Movies", "Contract", "Paperless_Billing",
        "Payment_Method", "tenure_group"
    ]

    drop = ["customerID"]

    return numeric, binary_passthrough, categorical, drop
