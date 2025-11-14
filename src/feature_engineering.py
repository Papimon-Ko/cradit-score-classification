"""
Feature Engineering Module
สร้าง features ใหม่และเตรียมข้อมูลสำหรับ modeling
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

class FeatureEngineer:
    def __init__(self):
        self.data_path = Path("data")
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_cleaned_data(self, filename="train_cleaned.csv"):
        """โหลดข้อมูลที่ทำความสะอาดแล้ว"""
        filepath = self.data_path / filename
        print(f"Loading cleaned data from {filepath}...")
        df = pd.read_csv(filepath)
        print(f"Data shape: {df.shape}")
        return df
    
    def create_financial_features(self, df):
        """
        สร้าง features ทางการเงิน
        """
        df = df.copy()
        
        # 1. Debt to Income Ratio
        df['Debt_to_Income_Ratio'] = df['Outstanding_Debt'] / (df['Annual_Income'] + 1)
        
        # 2. Credit Utilization Rate
        df['Credit_Utilization'] = df['Outstanding_Debt'] / (df['Changed_Credit_Limit'] + 1)
        
        # 3. Monthly Savings
        df['Monthly_Savings'] = df['Monthly_Inhand_Salary'] - df['Total_EMI_per_month']
        
        # 4. Savings Rate
        df['Savings_Rate'] = df['Monthly_Savings'] / (df['Monthly_Inhand_Salary'] + 1)
        
        # 5. Investment to Income Ratio
        df['Investment_to_Income'] = df['Amount_invested_monthly'] / (df['Monthly_Inhand_Salary'] + 1)
        
        # 6. Average Account Balance
        df['Avg_Account_Balance'] = df['Monthly_Balance'] / (df['Num_Bank_Accounts'] + 1)
        
        # 7. Credit per Card
        df['Credit_per_Card'] = df['Outstanding_Debt'] / (df['Num_Credit_Card'] + 1)
        
        # 8. Loan to Account Ratio
        df['Loan_to_Account'] = df['Num_of_Loan'] / (df['Num_Bank_Accounts'] + 1)
        
        print(f"✓ Created 8 financial features")
        return df
    
    def create_behavioral_features(self, df):
        """
        สร้าง features เกี่ยวกับพฤติกรรม
        """
        df = df.copy()
        
        # 1. Payment Delay Rate
        df['Delay_Rate'] = df['Num_of_Delayed_Payment'] / (df['Num_of_Loan'] + df['Num_Credit_Card'] + 1)
        
        # 2. Average Delay Days
        df['Avg_Delay_Days'] = df['Delay_from_due_date'] / (df['Num_of_Delayed_Payment'] + 1)
        
        # 3. Credit Inquiry Rate
        df['Inquiry_Rate'] = df['Num_Credit_Inquiries'] / (df['Credit_History_Age'] + 1)
        
        # 4. EMI to Salary Ratio
        df['EMI_to_Salary'] = df['Total_EMI_per_month'] / (df['Monthly_Inhand_Salary'] + 1)
        
        print(f"✓ Created 4 behavioral features")
        return df
    
    def encode_payment_behaviour(self, df):
        """
        แปลง Payment_Behaviour เป็น features
        แยก spending pattern และ payment value
        """
        df = df.copy()
        
        if 'Payment_Behaviour' in df.columns:
            # แยก pattern (High_spent, Low_spent, etc.)
            df['Spending_Pattern'] = df['Payment_Behaviour'].str.split('_').str[0]
            
            # แยก payment size (Small, Medium, Large)
            df['Payment_Size'] = df['Payment_Behaviour'].str.split('_').str[-2]
            
            print(f"✓ Encoded Payment_Behaviour into 2 new features")
        
        return df
    
    def encode_categorical_features(self, df):
        """
        แปลง categorical features เป็นตัวเลข
        """
        df = df.copy()
        
        categorical_cols = ['Occupation', 'Credit_Mix', 'Payment_Behaviour',
                          'Spending_Pattern', 'Payment_Size']
        
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        print(f"✓ Encoded {len(categorical_cols)} categorical features")
        return df
    
    def select_features(self, df):
        """
        เลือก features ที่จะใช้ในการ modeling
        """
        # ลบคอลัมน์ที่ไม่ต้องการ
        drop_cols = ['ID', 'Customer_ID', 'Name', 'SSN', 'Month', 
                    'Type_of_Loan']  # Type_of_Loan มี format ซับซ้อน
        
        features_to_drop = [col for col in drop_cols if col in df.columns]
        df = df.drop(columns=features_to_drop, errors='ignore')
        
        print(f"✓ Dropped {len(features_to_drop)} unnecessary columns")
        return df
    
    def scale_features(self, X_train, X_test=None):
        """
        Scale features ให้อยู่ใน range เดียวกัน
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_scaled = pd.DataFrame(X_train_scaled, 
                                     columns=X_train.columns,
                                     index=X_train.index)
        
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            X_test_scaled = pd.DataFrame(X_test_scaled,
                                        columns=X_test.columns,
                                        index=X_test.index)
            print(f"✓ Scaled features")
            return X_train_scaled, X_test_scaled
        
        print(f"✓ Scaled features")
        return X_train_scaled
    
    def prepare_data(self, df, test_size=0.2, random_state=42):
        """
        เตรียมข้อมูลสำหรับ modeling
        แบ่งเป็น train/test และ scale
        """
        # แยก features และ target
        X = df.drop('Credit_Score', axis=1)
        y = df['Credit_Score']
        
        # Encode target
        le_target = LabelEncoder()
        y = le_target.fit_transform(y)
        self.label_encoders['Credit_Score'] = le_target
        
        # แบ่งข้อมูล
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        print(f"\n✓ Data prepared for modeling:")
        print(f"  - Train set: {X_train_scaled.shape}")
        print(f"  - Test set: {X_test_scaled.shape}")
        print(f"  - Classes: {le_target.classes_}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def engineer_features(self, df):
        """
        รันทุกขั้นตอนของ feature engineering
        """
        print("\n" + "="*50)
        print("Starting Feature Engineering...")
        print("="*50 + "\n")
        
        df = self.create_financial_features(df)
        df = self.create_behavioral_features(df)
        df = self.encode_payment_behaviour(df)
        df = self.encode_categorical_features(df)
        df = self.select_features(df)
        
        # แทนที่ inf และ -inf ด้วย NaN แล้ว fill
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(df.median(numeric_only=True))
        
        print("\n" + "="*50)
        print("Feature Engineering Completed!")
        print(f"Final features: {df.shape[1]}")
        print("="*50 + "\n")
        
        return df
    
    def save_processed_data(self, df, filename="train_processed.csv"):
        """บันทึกข้อมูลที่ engineer แล้ว"""
        filepath = self.data_path / filename
        df.to_csv(filepath, index=False)
        print(f"✓ Saved processed data to {filepath}")


if __name__ == "__main__":
    # ใช้งาน
    engineer = FeatureEngineer()
    
    # โหลดข้อมูลที่ clean แล้ว
    df = engineer.load_cleaned_data("train_cleaned.csv")
    
    # Feature engineering
    df_engineered = engineer.engineer_features(df)
    
    # บันทึก
    engineer.save_processed_data(df_engineered, "train_processed.csv")
    
    # เตรียมข้อมูลสำหรับ modeling
    X_train, X_test, y_train, y_test = engineer.prepare_data(df_engineered)
    
    print("\n✓ Ready for modeling!")
    print(f"Feature names: {list(X_train.columns)[:10]}...")  # แสดง 10 features แรก
