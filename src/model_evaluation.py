"""
Model Evaluation Module
ประเมินผลและสร้าง visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_curve, 
    roc_auc_score,
    precision_recall_curve
)
from sklearn.preprocessing import label_binarize

from feature_engineering import FeatureEngineer


class ModelEvaluator:
    def __init__(self):
        self.models_path = Path("models")
        self.results_path = Path("results")
        self.results_path.mkdir(exist_ok=True)
        
        # ตั้งค่า style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    
    def load_model(self, filename="best_model.joblib"):
        """โหลดโมเดล"""
        filepath = self.models_path / filename
        print(f"Loading model from {filepath}...")
        model = joblib.load(filepath)
        print("✓ Model loaded")
        return model
    
    def plot_confusion_matrix(self, y_true, y_pred, classes, title='Confusion Matrix'):
        """
        วาด Confusion Matrix
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classes, yticklabels=classes)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.ylabel('Actual', fontsize=12)
        plt.xlabel('Predicted', fontsize=12)
        plt.tight_layout()
        
        filename = self.results_path / f"{title.replace(' ', '_').lower()}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Saved confusion matrix to {filename}")
        plt.close()
    
    def plot_classification_report(self, y_true, y_pred, classes):
        """
        แสดง Classification Report แบบกราฟ
        """
        report = classification_report(y_true, y_pred, 
                                      target_names=classes, 
                                      output_dict=True)
        
        # แปลงเป็น DataFrame
        df_report = pd.DataFrame(report).transpose()
        df_report = df_report.iloc[:-3, :-1]  # ลบ accuracy, macro avg, weighted avg
        
        # วาดกราฟ
        fig, ax = plt.subplots(figsize=(10, 6))
        df_report.plot(kind='bar', ax=ax)
        
        plt.title('Classification Report by Class', fontsize=16, fontweight='bold')
        plt.xlabel('Class', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.legend(loc='lower right')
        plt.xticks(rotation=0)
        plt.ylim([0, 1.1])
        plt.tight_layout()
        
        filename = self.results_path / "classification_report.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Saved classification report to {filename}")
        plt.close()
        
        return df_report
    
    def plot_roc_curves(self, model, X_test, y_test, classes):
        """
        วาด ROC Curves สำหรับแต่ละ class
        """
        # Binarize labels
        y_test_bin = label_binarize(y_test, classes=range(len(classes)))
        n_classes = y_test_bin.shape[1]
        
        # ทำนาย probabilities
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)
        else:
            print("Model doesn't support predict_proba, skipping ROC curves")
            return
        
        # วาดกราฟ
        plt.figure(figsize=(10, 8))
        
        # ROC curve สำหรับแต่ละ class
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc = roc_auc_score(y_test_bin[:, i], y_score[:, i])
            
            plt.plot(fpr, tpr, lw=2, 
                    label=f'{classes[i]} (AUC = {roc_auc:.3f})')
        
        # เส้นทแยงมุม
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Multi-class', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        filename = self.results_path / "roc_curves.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Saved ROC curves to {filename}")
        plt.close()
    
    def plot_feature_importance(self, model, feature_names, top_n=20):
        """
        วาดกราฟ Feature Importance
        """
        # ดึง feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            # สำหรับ Logistic Regression
            importances = np.abs(model.coef_).mean(axis=0)
        else:
            print("Model doesn't support feature importance")
            return
        
        # สร้าง DataFrame
        feature_imp = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).head(top_n)
        
        # วาดกราฟ
        plt.figure(figsize=(10, 8))
        sns.barplot(data=feature_imp, x='importance', y='feature')
        plt.title(f'Top {top_n} Feature Importances', fontsize=16, fontweight='bold')
        plt.xlabel('Importance', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.tight_layout()
        
        filename = self.results_path / "feature_importance.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✓ Saved feature importance to {filename}")
        plt.close()
        
        return feature_imp
    
    def generate_detailed_report(self, y_true, y_pred, classes):
        """
        สร้างรายงานแบบละเอียด
        """
        report = classification_report(y_true, y_pred, 
                                      target_names=classes,
                                      digits=4)
        
        report_file = self.results_path / "detailed_classification_report.txt"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("CREDIT SCORE CLASSIFICATION - DETAILED REPORT\n")
            f.write("="*60 + "\n\n")
            f.write(report)
            f.write("\n\n")
            
            # เพิ่มข้อมูล confusion matrix
            cm = confusion_matrix(y_true, y_pred)
            f.write("Confusion Matrix:\n")
            f.write("-"*60 + "\n")
            f.write(pd.DataFrame(cm, 
                               index=[f"True_{c}" for c in classes],
                               columns=[f"Pred_{c}" for c in classes]).to_string())
            f.write("\n\n")
            
            # Per-class metrics
            f.write("Per-Class Analysis:\n")
            f.write("-"*60 + "\n")
            for i, cls in enumerate(classes):
                true_positives = cm[i, i]
                false_positives = cm[:, i].sum() - true_positives
                false_negatives = cm[i, :].sum() - true_positives
                
                f.write(f"\n{cls}:\n")
                f.write(f"  True Positives: {true_positives}\n")
                f.write(f"  False Positives: {false_positives}\n")
                f.write(f"  False Negatives: {false_negatives}\n")
        
        print(f"✓ Saved detailed report to {report_file}")
    
    def evaluate_model(self, model, X_test, y_test, feature_names, classes):
        """
        รันการประเมินผลทั้งหมด
        """
        print("\n" + "="*50)
        print("Starting Model Evaluation...")
        print("="*50 + "\n")
        
        # ทำนาย
        y_pred = model.predict(X_test)
        
        # สร้าง visualizations
        self.plot_confusion_matrix(y_test, y_pred, classes)
        self.plot_classification_report(y_test, y_pred, classes)
        self.plot_roc_curves(model, X_test, y_test, classes)
        self.plot_feature_importance(model, feature_names, top_n=20)
        
        # สร้างรายงาน
        self.generate_detailed_report(y_test, y_pred, classes)
        
        print("\n" + "="*50)
        print("Evaluation Completed!")
        print("="*50)
        print(f"\nResults saved to: {self.results_path}/")


if __name__ == "__main__":
    # โหลดข้อมูล
    engineer = FeatureEngineer()
    df = engineer.load_cleaned_data("train_cleaned.csv")
    df_engineered = engineer.engineer_features(df)
    X_train, X_test, y_train, y_test = engineer.prepare_data(df_engineered)
    
    # โหลดโมเดล
    evaluator = ModelEvaluator()
    model = evaluator.load_model("best_model.joblib")
    
    # ประเมินผล
    classes = engineer.label_encoders['Credit_Score'].classes_
    feature_names = X_test.columns.tolist()
    
    evaluator.evaluate_model(model, X_test, y_test, feature_names, classes)
    
    print("\n✓ Check 'results/' folder for all visualizations and reports!")
