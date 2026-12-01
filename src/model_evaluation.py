"""Evaluate a saved model and create readable reports and plots."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

try:
    from .feature_engineering import FeatureEngineer
except ImportError:
    from feature_engineering import FeatureEngineer


class ModelEvaluator:
    def __init__(self, models_path="models", results_path="results"):
        self.models_path = Path(models_path)
        self.results_path = Path(results_path)
        self.results_path.mkdir(parents=True, exist_ok=True)
        plt.style.use("seaborn-v0_8-darkgrid")
        sns.set_palette("husl")

    def load_model_bundle(self, filename="best_model.joblib"):
        path = self.models_path / filename
        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or "model" not in bundle:
            raise ValueError("The saved file is not a model bundle.")
        return bundle

    def load_model(self, filename="best_model.joblib"):
        return self.load_model_bundle(filename)["model"]

    @staticmethod
    def get_feature_names(model):
        try:
            return model.named_steps["preprocessing"].get_feature_names_out().tolist()
        except (AttributeError, KeyError):
            return None

    def plot_confusion_matrix(self, y_true, y_pred, classes):
        matrix = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(self.results_path / "confusion_matrix.png", dpi=300)
        plt.close()

    def plot_classification_report(self, y_true, y_pred, classes):
        report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
        scores = pd.DataFrame(report).transpose().iloc[:-3, :-1]
        scores.plot(kind="bar", figsize=(8, 5))
        plt.title("Classification Report by Class")
        plt.xlabel("Class")
        plt.ylabel("Score")
        plt.ylim(0, 1.1)
        plt.tight_layout()
        plt.savefig(self.results_path / "classification_report.png", dpi=300)
        plt.close()

    def plot_roc_curves(self, model, X_test, y_test, classes):
        if not hasattr(model, "predict_proba"):
            return

        y_test_binary = label_binarize(y_test, classes=range(len(classes)))
        probabilities = model.predict_proba(X_test)
        plt.figure(figsize=(8, 6))

        for index, class_name in enumerate(classes):
            false_positive_rate, true_positive_rate, _ = roc_curve(
                y_test_binary[:, index], probabilities[:, index]
            )
            auc = roc_auc_score(y_test_binary[:, index], probabilities[:, index])
            plt.plot(false_positive_rate, true_positive_rate, label=f"{class_name} (AUC={auc:.3f})")

        plt.plot([0, 1], [0, 1], "k--", label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curves")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(self.results_path / "roc_curves.png", dpi=300)
        plt.close()

    def plot_feature_importance(self, model, feature_names, top_n=20):
        estimator = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
        if hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
        elif hasattr(estimator, "coef_"):
            importances = np.abs(estimator.coef_).mean(axis=0)
        else:
            return

        importance = (
            pd.DataFrame({"feature": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(top_n)
        )
        sns.barplot(data=importance, x="importance", y="feature")
        plt.title(f"Top {top_n} Feature Importances")
        plt.tight_layout()
        plt.savefig(self.results_path / "feature_importance.png", dpi=300)
        plt.close()

    def save_detailed_report(self, y_true, y_pred, classes):
        report = classification_report(y_true, y_pred, target_names=classes, digits=4)
        matrix = confusion_matrix(y_true, y_pred)
        matrix_df = pd.DataFrame(
            matrix,
            index=[f"True_{name}" for name in classes],
            columns=[f"Pred_{name}" for name in classes],
        )

        with open(self.results_path / "detailed_classification_report.txt", "w", encoding="utf-8") as file:
            file.write("CREDIT SCORE CLASSIFICATION - DETAILED REPORT\n\n")
            file.write(report)
            file.write("\n\nConfusion Matrix:\n")
            file.write(matrix_df.to_string())

    def evaluate(self, model, X_test, y_test, classes):
        predictions = model.predict(X_test)
        feature_names = self.get_feature_names(model) or X_test.columns.tolist()
        self.plot_confusion_matrix(y_test, predictions, classes)
        self.plot_classification_report(y_test, predictions, classes)
        self.plot_roc_curves(model, X_test, y_test, classes)
        self.plot_feature_importance(model, feature_names)
        self.save_detailed_report(y_test, predictions, classes)


if __name__ == "__main__":
    engineer = FeatureEngineer()
    data = engineer.engineer_features(engineer.load_cleaned_data())
    evaluator = ModelEvaluator()
    bundle = evaluator.load_model_bundle()
    target_encoder = bundle["target_encoder"]
    _, X_test, _, y_test = engineer.prepare_data(
        data, fit_target_encoder=False, target_encoder=target_encoder
    )
    evaluator.evaluate(bundle["model"], X_test, y_test, target_encoder.classes_)
