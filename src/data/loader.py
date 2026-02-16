import pandas as pd
from src.config import RAW_CSV


def load_telco_data(path=None):
    path = path or RAW_CSV
    df = pd.read_csv(path)

    df.columns = df.columns.str.strip()

    df["Total_Charges"] = pd.to_numeric(df["Total_Charges"], errors="coerce")
    df["Total_Charges"] = df["Total_Charges"].fillna(0.0)

    return df
