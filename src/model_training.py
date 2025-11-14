"""
Model Training Module
Train และ optimize machine learning models
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.combine import SMOTEENN

from feature_engineering import FeatureEngineer


class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.models_path = Path("models")
        self.results_path = Path("results")
        
        # สร้างโฟลเดอร์ถ้ายังไม่มี
        self.models_path.mkdir(exist_ok=True)
        self.results_path.mkdir(exist_ok=True)
    
    def handle_imbalance(self, X_train, y_train):
        """
        จัดการ imbalanced data ด้วย SMOTE-ENN
        """
        print("\nHandling imbalanced data with SMOTE-ENN...")
        print(f"Before: {pd.Series(y_train).value_counts().to_dict()}")
        
        smote_enn = SMOTEENN(random_state=42)
        X_resampled, y_resampled = smote_enn.fit_resample(X_train, y_train)
        
        print(f"After: {pd.Series(y_resampled).value_counts().to_dict()}")
        print(f"✓ Resampling completed")
        
        return X_resampled, y_resampled
    
    def train_logistic_regression(self, X_train, y_train):
        """
        Train Logistic Regression (Baseline)
        """
        print("\n" + "-"*50)
        print("Training Logistic Regression...")
        print("-"*50)
        
        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                   scoring='f1_weighted', n_jobs=-1)
        
        print(f"✓ CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        self.models['LogisticRegression'] = model
        return model
    
    def train_random_forest(self, X_train, y_train):
        """
        Train Random Forest
        """
        print("\n" + "-"*50)
        print("Training Random Forest...")
        print("-"*50)
        
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        cv_scores = cross_val_score(model, X_train, y_train, cv=5,
                                   scoring='f1_weighted', n_jobs=-1)
        
        print(f"✓ CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        self.models['RandomForest'] = model
        return model
    
    def train_xgboost(self, X_train, y_train):
        """
        Train XGBoost
        """
        print("\n" + "-"*50)
        print("Training XGBoost...")
        print("-"*50)
        
        # คำนวณ scale_pos_weight สำหรับแต่ละ class
        class_counts = pd.Series(y_train).value_counts()
        
        model = XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            tree_method='hist',
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        cv_scores = cross_val_score(model, X_train, y_train, cv=5,
                                   scoring='f1_weighted', n_jobs=-1)
        
        print(f"✓ CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        self.models['XGBoost'] = model
        return model
    
    def train_lightgbm(self, X_train, y_train):
        """
        Train LightGBM
        """
        print("\n" + "-"*50)
        print("Training LightGBM...")
        print("-"*50)
        
        model = LGBMClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            num_leaves=31,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1,
            verbose=-1
        )
        
        model.fit(X_train, y_train)
        
        cv_scores = cross_val_score(model, X_train, y_train, cv=5,
                                   scoring='f1_weighted', n_jobs=-1)
        
        print(f"✓ CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        self.models['LightGBM'] = model
        return model
    
    def train_stacking_ensemble(self, X_train, y_train):
        """
        Train Stacking Ensemble
        รวมโมเดลทั้งหมดเข้าด้วยกัน
        """
        print("\n" + "-"*50)
        print("Training Stacking Ensemble...")
        print("-"*50)
        
        # Base learners
        estimators = [
            ('rf', RandomForestClassifier(n_estimators=100, max_depth=15, 
                                        random_state=42, n_jobs=-1)),
            ('xgb', XGBClassifier(n_estimators=100, max_depth=6, 
                                random_state=42, n_jobs=-1)),
            ('lgbm', LGBMClassifier(n_estimators=100, max_depth=6,
                                  random_state=42, n_jobs=-1, verbose=-1))
        ]
        
        # Meta learner
        model = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000),
            cv=5,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        cv_scores = cross_val_score(model, X_train, y_train, cv=5,
                                   scoring='f1_weighted', n_jobs=-1)
        
        print(f"✓ CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        self.models['StackingEnsemble'] = model
        return model
    
    def evaluate_all_models(self, X_test, y_test):
        """
        ประเมินผลโมเดลทั้งหมด
        """
        print("\n" + "="*50)
        print("Evaluating All Models...")
        print("="*50 + "\n")
        
        results = []
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            results.append({
                'Model': name,
                'Accuracy': accuracy,
                'F1_Score': f1
            })
            
            print(f"{name}:")
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  F1 Score: {f1:.4f}")
            print()
        
        results_df = pd.DataFrame(results).sort_values('F1_Score', ascending=False)
        
        # เลือก best model
        best_model_name = results_df.iloc[0]['Model']
        self.best_model = self.models[best_model_name]
        
        print(f"✓ Best Model: {best_model_name}")
        print(f"  F1 Score: {results_df.iloc[0]['F1_Score']:.4f}")
        
        return results_df
    
    def save_models(self):
        """
        บันทึกโมเดลทั้งหมด
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        for name, model in self.models.items():
            filename = f"{name}_{timestamp}.joblib"
            filepath = self.models_path / filename
            joblib.dump(model, filepath)
            print(f"✓ Saved {name} to {filepath}")
        
        # บันทึก best model แยก
        best_model_path = self.models_path / "best_model.joblib"
        joblib.dump(self.best_model, best_model_path)
        print(f"\n✓ Saved best model to {best_model_path}")
    
    def train_all(self, X_train, y_train, X_test, y_test, use_smote=True):
        """
        Train โมเดลทั้งหมด
        """
        print("\n" + "="*50)
        print("Starting Model Training...")
        print("="*50)
        
        # จัดการ imbalanced data
        if use_smote:
            X_train, y_train = self.handle_imbalance(X_train, y_train)
        
        # Train แต่ละโมเดล
        self.train_logistic_regression(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_xgboost(X_train, y_train)
        self.train_lightgbm(X_train, y_train)
        self.train_stacking_ensemble(X_train, y_train)
        
        # ประเมินผล
        results = self.evaluate_all_models(X_test, y_test)
        
        # บันทึกโมเดล
        self.save_models()
        
        # บันทึกผลลัพธ์
        results_file = self.results_path / "model_comparison.csv"
        results.to_csv(results_file, index=False)
        print(f"\n✓ Saved results to {results_file}")
        
        return results


if __name__ == "__main__":
    # โหลดข้อมูล
    engineer = FeatureEngineer()
    df = engineer.load_cleaned_data("train_cleaned.csv")
    df_engineered = engineer.engineer_features(df)
    X_train, X_test, y_train, y_test = engineer.prepare_data(df_engineered)
    
    # Train models
    trainer = ModelTrainer()
    results = trainer.train_all(X_train, y_train, X_test, y_test, use_smote=True)
    
    print("\n" + "="*50)
    print("Training Completed!")
    print("="*50)
    print("\nModel Comparison:")
    print(results.to_string(index=False))
