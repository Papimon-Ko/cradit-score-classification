"""Train, compare, and save credit-score classification models."""

from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_score

try:
    from .feature_engineering import FeatureEngineer
except ImportError:
    from feature_engineering import FeatureEngineer

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None


class ModelTrainer:
    def __init__(self, target_encoder=None, feature_engineer=None, models_path="models", results_path="results"):
        self.models = {}
        self.best_model = None
        self.target_encoder = target_encoder
        self.feature_engineer = feature_engineer
        self.models_path = Path(models_path)
        self.results_path = Path(results_path)
        self.models_path.mkdir(parents=True, exist_ok=True)
        self.results_path.mkdir(parents=True, exist_ok=True)
        self.use_smote = True

    @staticmethod
    def _require_dependency(model_class, package_name):
        if model_class is None:
            raise ImportError(
                f"{package_name} is not installed. Run: pip install -r requirements.txt"
            )

    def _build_pipeline(self, estimator, X_train):
        steps = [("preprocessing", FeatureEngineer.create_preprocessing_pipeline(X_train))]
        if self.use_smote:
            steps.append(("sampling", SMOTEENN(random_state=42)))
        steps.append(("model", estimator))
        return ImbPipeline(steps)

    def _train(self, name, estimator, X_train, y_train):
        print(f"Training {name}...")
        pipeline = self._build_pipeline(estimator, X_train)
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=5, scoring="f1_weighted", n_jobs=-1
        )
        pipeline.fit(X_train, y_train)
        print(f"{name} CV weighted F1: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        self.models[name] = pipeline
        return pipeline

    def train_logistic_regression(self, X_train, y_train):
        estimator = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
        return self._train("LogisticRegression", estimator, X_train, y_train)

    def train_random_forest(self, X_train, y_train):
        estimator = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )
        return self._train("RandomForest", estimator, X_train, y_train)

    def train_xgboost(self, X_train, y_train):
        self._require_dependency(XGBClassifier, "xgboost")
        estimator = XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            tree_method="hist",
            n_jobs=-1,
        )
        return self._train("XGBoost", estimator, X_train, y_train)

    def train_lightgbm(self, X_train, y_train):
        self._require_dependency(LGBMClassifier, "lightgbm")
        estimator = LGBMClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            num_leaves=31,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
            verbose=-1,
        )
        return self._train("LightGBM", estimator, X_train, y_train)

    def train_stacking_ensemble(self, X_train, y_train):
        self._require_dependency(XGBClassifier, "xgboost")
        self._require_dependency(LGBMClassifier, "lightgbm")
        estimators = [
            ("rf", RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)),
            ("xgb", XGBClassifier(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)),
            ("lgbm", LGBMClassifier(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1, verbose=-1)),
        ]
        estimator = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000),
            cv=5,
            n_jobs=-1,
        )
        return self._train("StackingEnsemble", estimator, X_train, y_train)

    def evaluate_models(self, X_test, y_test):
        rows = []
        for name, model in self.models.items():
            predictions = model.predict(X_test)
            rows.append(
                {
                    "Model": name,
                    "Accuracy": accuracy_score(y_test, predictions),
                    "F1_Score": f1_score(y_test, predictions, average="weighted"),
                }
            )

        results = pd.DataFrame(rows).sort_values("F1_Score", ascending=False)
        self.best_model = self.models[results.iloc[0]["Model"]]
        return results

    def save_models(self):
        """Save only the selected model and everything needed to use it later."""
        if self.best_model is None:
            raise RuntimeError("Call evaluate_models before saving the best model.")

        preprocessing = self.best_model.named_steps["preprocessing"]
        bundle = {
            "model": self.best_model,
            "preprocessing_pipeline": preprocessing,
            "target_encoder": self.target_encoder,
            "feature_engineer": self.feature_engineer,
        }
        path = self.models_path / "best_model.joblib"
        joblib.dump(bundle, path)
        print(f"Saved best model to {path}")

    @staticmethod
    def load_model_bundle(filename="models/best_model.joblib"):
        return joblib.load(filename)

    def train_all(self, X_train, y_train, X_test, y_test, use_smote=False):
        self.use_smote = use_smote
        self.train_logistic_regression(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_xgboost(X_train, y_train)
        self.train_lightgbm(X_train, y_train)
        self.train_stacking_ensemble(X_train, y_train)

        results = self.evaluate_models(X_test, y_test)
        results.to_csv(self.results_path / "model_comparison.csv", index=False)
        self.save_models()
        return results


if __name__ == "__main__":
    engineer = FeatureEngineer()
    data = engineer.engineer_features(engineer.load_cleaned_data())
    X_train, X_test, y_train, y_test = engineer.prepare_data(data)
    trainer = ModelTrainer(
        target_encoder=engineer.label_encoders["Credit_Score"],
        feature_engineer=engineer,
    )
    results = trainer.train_all(X_train, y_train, X_test, y_test, use_smote=False)
    print(results.to_string(index=False))
