"""Clean the raw credit-score dataset before feature engineering."""

import re
from pathlib import Path

import numpy as np
import pandas as pd


NUMERIC_COLUMNS = [
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Outstanding_Debt",
    "Num_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Num_Credit_Inquiries",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    "Monthly_Balance",
    "Credit_History_Age",
    "Age",
]


class DataPreprocessor:
    """Apply deterministic cleaning; learned imputation happens during training."""

    def __init__(self, data_path=None):
        self.data_path = Path(data_path) if data_path else Path(__file__).parent.parent / "data"

    def load_data(self, filename="train.csv"):
        filepath = self.data_path / filename
        df = pd.read_csv(filepath)
        print(f"Loaded {filepath} with shape {df.shape}")
        return df

    @staticmethod
    def clean_age(df):
        df = df.copy()
        df["Age"] = pd.to_numeric(df["Age"], errors="coerce").abs()
        df.loc[(df["Age"] < 18) | (df["Age"] > 100), "Age"] = np.nan
        return df

    @staticmethod
    def clean_credit_history_age(df):
        def parse_history(value):
            if pd.isna(value) or value == "NA":
                return np.nan

            years = re.search(r"(\d+)\s*Year", str(value))
            months = re.search(r"(\d+)\s*Month", str(value))
            year_value = int(years.group(1)) if years else 0
            month_value = int(months.group(1)) if months else 0
            return year_value + month_value / 12

        df = df.copy()
        df["Credit_History_Age"] = df["Credit_History_Age"].apply(parse_history)
        return df

    @staticmethod
    def clean_amount_columns(df):
        df = df.copy()
        for column in ["Amount_invested_monthly", "Monthly_Inhand_Salary"]:
            if column in df:
                cleaned = df[column].astype(str).str.replace("_", "", regex=False).str.replace(" ", "", regex=False)
                df[column] = pd.to_numeric(cleaned, errors="coerce")
        return df

    @staticmethod
    def clean_payment_of_min_amount(df):
        df = df.copy()
        df["Payment_of_Min_Amount"] = df["Payment_of_Min_Amount"].map(
            {"Yes": 1, "No": 0, "NM": np.nan}
        )
        return df

    @staticmethod
    def clean_payment_behaviour(df):
        df = df.copy()
        valid = ~df["Payment_Behaviour"].astype(str).str.contains(r"[!@#$%^&*]", na=False)
        return df.loc[valid].copy()

    @staticmethod
    def convert_numeric_columns(df):
        df = df.copy()
        for column in NUMERIC_COLUMNS:
            if column in df:
                df[column] = pd.to_numeric(df[column], errors="coerce")
        return df

    def preprocess(self, df):
        """Clean raw values without calculating statistics from the full dataset."""
        df = self.clean_age(df)
        df = self.clean_credit_history_age(df)
        df = self.clean_amount_columns(df)
        df = self.clean_payment_of_min_amount(df)
        df = self.clean_payment_behaviour(df)
        return self.convert_numeric_columns(df)

    def save_data(self, df, filename="train_cleaned.csv"):
        filepath = self.data_path / filename
        df.to_csv(filepath, index=False)
        print(f"Saved cleaned data to {filepath}")


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    cleaned = preprocessor.preprocess(preprocessor.load_data("train.csv"))
    preprocessor.save_data(cleaned, "train_cleaned.csv")
    print(cleaned.info())
