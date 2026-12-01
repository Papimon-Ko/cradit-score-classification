import tempfile
import unittest

import numpy as np
import pandas as pd

from src.feature_engineering import FeatureEngineer


class CreditPipelineTests(unittest.TestCase):
    def test_payment_size_extracts_small_medium_and_large_values(self):
        df = pd.DataFrame(
            {
                "Payment_Behaviour": [
                    "High_spent_Small_value_payments",
                    "Low_spent_Medium_value_payments",
                    "High_spent_Large_value_payments",
                ]
            }
        )

        result = FeatureEngineer().encode_payment_behaviour(df)

        self.assertEqual(result["Payment_Size"].tolist(), ["Small", "Medium", "Large"])


    def test_feature_engineering_does_not_impute_before_the_train_test_split(self):
        df = pd.DataFrame(
            {
                "Annual_Income": [10000.0, np.nan],
                "Outstanding_Debt": [1000.0, 500.0],
                "Changed_Credit_Limit": [100.0, 50.0],
                "Monthly_Inhand_Salary": [2000.0, 1500.0],
                "Total_EMI_per_month": [100.0, 50.0],
                "Amount_invested_monthly": [200.0, 100.0],
                "Monthly_Balance": [500.0, 300.0],
                "Num_Bank_Accounts": [2, 1],
                "Num_Credit_Card": [2, 1],
                "Num_of_Loan": [1, 1],
                "Num_of_Delayed_Payment": [1, 0],
                "Delay_from_due_date": [2, 0],
                "Num_Credit_Inquiries": [1, 1],
                "Credit_History_Age": [5.0, 4.0],
                "Payment_Behaviour": ["High_spent_Small_value_payments", "Low_spent_Large_value_payments"],
                "Occupation": ["Engineer", "Teacher"],
                "Credit_Mix": ["Good", "Bad"],
                "Credit_Score": ["Good", "Poor"],
            }
        )

        result = FeatureEngineer().engineer_features(df)

        self.assertTrue(result["Annual_Income"].isna().any())


    def test_preprocessing_pipeline_fits_imputer_and_scaler_on_training_data_only(self):
        train = pd.DataFrame(
            {
                "income": [1.0, 3.0, np.nan],
                "occupation": ["Engineer", "Teacher", "Engineer"],
            }
        )
        test = pd.DataFrame(
            {
                "income": [1000.0],
                "occupation": ["Unseen occupation"],
            }
        )

        engineer = FeatureEngineer()
        pipeline = engineer.create_preprocessing_pipeline(train)
        pipeline.fit(train)
        transformed = pipeline.transform(test)

        numeric_pipeline = pipeline.transformers_[0][1]
        imputer = numeric_pipeline.named_steps["imputer"]

        self.assertEqual(imputer.statistics_[0], 2.0)
        self.assertEqual(transformed.shape, (1, 2))
        self.assertTrue(np.isfinite(transformed).all())


    def test_saved_model_bundle_contains_pipeline_and_target_encoder(self):
        from sklearn.linear_model import LogisticRegression
        from src.model_training import ModelTrainer

        with tempfile.TemporaryDirectory() as temp_dir:
            trainer = ModelTrainer(
                target_encoder={"Good": 0, "Poor": 1},
                feature_engineer=FeatureEngineer(),
                models_path=temp_dir,
            )
            trainer.use_smote = False
            X_train = pd.DataFrame(
                {
                    "income": [1.0, 2.0, 3.0, 4.0],
                    "occupation": ["Engineer", "Teacher", "Engineer", "Teacher"],
                }
            )
            model = trainer._build_pipeline(LogisticRegression(), X_train)
            model.fit(X_train, [0, 1, 0, 1])
            trainer.models["LogisticRegression"] = model
            trainer.best_model = trainer.models["LogisticRegression"]
            trainer.save_models()

            bundle = trainer.load_model_bundle(f"{temp_dir}/best_model.joblib")

        self.assertIn("model", bundle)
        self.assertIn("preprocessing_pipeline", bundle)
        self.assertIn("target_encoder", bundle)
        self.assertIsNotNone(bundle["preprocessing_pipeline"])
