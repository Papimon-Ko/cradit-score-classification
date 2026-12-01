"""Create domain features and build the train-only preprocessing pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler


class IQRClipper(BaseEstimator, TransformerMixin):
    """Clip numeric values using IQR bounds learned from the training data."""

    def __init__(self, multiplier=3.0):
        self.multiplier = multiplier

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        self.lower_bounds_ = []
        self.upper_bounds_ = []

        for index in range(values.shape[1]):
            column = values[:, index]
            column = column[~np.isnan(column)]
            if column.size == 0:
                self.lower_bounds_.append(-np.inf)
                self.upper_bounds_.append(np.inf)
                continue

            q1, q3 = np.percentile(column, [25, 75])
            iqr = q3 - q1
            self.lower_bounds_.append(q1 - self.multiplier * iqr)
            self.upper_bounds_.append(q3 + self.multiplier * iqr)

        self.lower_bounds_ = np.asarray(self.lower_bounds_)
        self.upper_bounds_ = np.asarray(self.upper_bounds_)
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float).copy()
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"feature_{i}" for i in range(len(self.lower_bounds_))]
        return np.asarray(input_features, dtype=object)


class FeatureEngineer:
    """Create deterministic features and split data for model training."""

    def __init__(self, data_path="data"):
        self.data_path = Path(data_path)
        self.label_encoders = {}

    def load_cleaned_data(self, filename="train_cleaned.csv"):
        filepath = self.data_path / filename
        df = pd.read_csv(filepath)
        print(f"Loaded {filepath} with shape {df.shape}")
        return df

    @staticmethod
    def create_financial_features(df):
        df = df.copy()
        df["Debt_to_Income_Ratio"] = df["Outstanding_Debt"] / (df["Annual_Income"] + 1)
        df["Credit_Utilization"] = df["Outstanding_Debt"] / (df["Changed_Credit_Limit"] + 1)
        df["Monthly_Savings"] = df["Monthly_Inhand_Salary"] - df["Total_EMI_per_month"]
        df["Savings_Rate"] = df["Monthly_Savings"] / (df["Monthly_Inhand_Salary"] + 1)
        df["Investment_to_Income"] = df["Amount_invested_monthly"] / (df["Monthly_Inhand_Salary"] + 1)
        df["Avg_Account_Balance"] = df["Monthly_Balance"] / (df["Num_Bank_Accounts"] + 1)
        df["Credit_per_Card"] = df["Outstanding_Debt"] / (df["Num_Credit_Card"] + 1)
        df["Loan_to_Account"] = df["Num_of_Loan"] / (df["Num_Bank_Accounts"] + 1)
        return df

    @staticmethod
    def create_behavioral_features(df):
        df = df.copy()
        df["Delay_Rate"] = df["Num_of_Delayed_Payment"] / (
            df["Num_of_Loan"] + df["Num_Credit_Card"] + 1
        )
        df["Avg_Delay_Days"] = df["Delay_from_due_date"] / (df["Num_of_Delayed_Payment"] + 1)
        df["Inquiry_Rate"] = df["Num_Credit_Inquiries"] / (df["Credit_History_Age"] + 1)
        df["EMI_to_Salary"] = df["Total_EMI_per_month"] / (df["Monthly_Inhand_Salary"] + 1)
        return df

    @staticmethod
    def encode_payment_behaviour(df):
        df = df.copy()
        if "Payment_Behaviour" in df:
            parts = df["Payment_Behaviour"].astype("string").str.split("_")
            df["Spending_Pattern"] = parts.str[0]
            df["Payment_Size"] = parts.str[2]
        return df

    @staticmethod
    def select_features(df):
        columns_to_drop = ["ID", "Customer_ID", "Name", "SSN", "Month", "Type_of_Loan"]
        return df.drop(columns=columns_to_drop, errors="ignore")

    @staticmethod
    def create_preprocessing_pipeline(X_train):
        numeric_columns = X_train.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

        transformers = []
        if numeric_columns:
            numeric_pipeline = Pipeline(
                [
                    ("outlier_clipper", IQRClipper()),
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("numeric", numeric_pipeline, numeric_columns))

        if categorical_columns:
            categorical_pipeline = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "encoder",
                        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                    ),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("categorical", categorical_pipeline, categorical_columns))

        return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)

    def prepare_data(
        self,
        df,
        test_size=0.2,
        random_state=42,
        fit_target_encoder=True,
        target_encoder=None,
    ):
        X = df.drop(columns="Credit_Score")
        y = df["Credit_Score"]
        X_train, X_test, y_train_raw, y_test_raw = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        if fit_target_encoder:
            target_encoder = LabelEncoder().fit(y_train_raw)
            self.label_encoders["Credit_Score"] = target_encoder
        elif target_encoder is None:
            target_encoder = self.label_encoders["Credit_Score"]

        return X_train, X_test, target_encoder.transform(y_train_raw), target_encoder.transform(y_test_raw)

    def engineer_features(self, df):
        df = self.create_financial_features(df)
        df = self.create_behavioral_features(df)
        df = self.encode_payment_behaviour(df)
        df = self.select_features(df)
        return df.replace([np.inf, -np.inf], np.nan)


if __name__ == "__main__":
    engineer = FeatureEngineer()
    data = engineer.engineer_features(engineer.load_cleaned_data())
    X_train, X_test, y_train, y_test = engineer.prepare_data(data)
    print(f"Prepared train/test data: {X_train.shape} / {X_test.shape}")
