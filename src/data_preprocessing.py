"""
Data Preprocessing Module
ทำความสะอาดข้อมูลและจัดการ missing values
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path

# *** แก้ไข: ใช้ Path(__file__) เพื่อหาตำแหน่งของไฟล์ .py นี้เอง ***
from pathlib import Path

class DataPreprocessor:
    def __init__(self):
        self.data_path = Path(__file__).parent.parent / "data" 
        
        
    def load_data(self, filename="train.csv"):
        """โหลดข้อมูลจาก CSV"""
        filepath = self.data_path / filename
        df = pd.read_csv(str(filepath)) 
        print(f"Loading data from {filepath}...")
        print(f"Data shape: {df.shape}")
        return df
    
    def clean_age(self, df):
        """แก้ไขค่า Age ที่ผิดปกติ"""
        df = df.copy()
        # ***แก้ไข: ต้องแปลงเป็นตัวเลขก่อนการคำนวณ***
        df['Age'] = pd.to_numeric(df['Age'], errors='coerce') 
        
        # แก้ไขค่าติดลบ
        df.loc[df['Age'] < 0, 'Age'] = df.loc[df['Age'] < 0, 'Age'].abs()
        
        # แก้ไขค่าที่มากเกินไป
        median_age = df[(df['Age'] > 18) & (df['Age'] < 80)]['Age'].median()
        df.loc[df['Age'] > 100, 'Age'] = median_age
        
        print(f"✓ Cleaned Age column")
        return df
    
    def clean_credit_history_age(self, df):
        """แก้ไข Credit_History_Age"""
        df = df.copy()
        
        def parse_history(x):
            if pd.isna(x) or x == 'NA':
                return np.nan
            try:
                # ต้องมั่นใจว่า input เป็น string ก่อนใช้ re.search
                years = re.search(r'(\d+)\s*Year', str(x))
                months = re.search(r'(\d+)\s*Month', str(x))
                
                y = int(years.group(1)) if years else 0
                m = int(months.group(1)) if months else 0
                
                return y + (m / 12)
            except:
                return np.nan
        
        df['Credit_History_Age'] = df['Credit_History_Age'].apply(parse_history)
        print(f"✓ Cleaned Credit_History_Age column")
        return df
    
    def clean_amount_columns(self, df):
        """แก้ไขคอลัมน์ที่เป็นตัวเลขแต่มี underscore"""
        df = df.copy()
        amount_cols = ['Amount_invested_monthly', 'Monthly_Inhand_Salary']
        
        for col in amount_cols:
            if col in df.columns:
                # ลบ underscore และแปลงเป็นตัวเลข
                df[col] = df[col].astype(str).str.replace('_', '').str.replace(' ', '')
                # ***แก้ไข: ใช้ pd.to_numeric เพื่อแปลงให้ถูกต้อง***
                df[col] = pd.to_numeric(df[col], errors='coerce') 
                print(f"✓ Cleaned {col} column")
        
        return df
    
    def clean_payment_of_min_amount(self, df):
        """แปลง Payment_of_Min_Amount เป็น binary"""
        df = df.copy()
        
        mapping = {
            'Yes': 1,
            'No': 0,
            'NM': np.nan
        }
        
        df['Payment_of_Min_Amount'] = df['Payment_of_Min_Amount'].map(mapping)
        print(f"✓ Cleaned Payment_of_Min_Amount column")
        return df
    
    # *** ฟังก์ชันใหม่: แปลงคอลัมน์ตัวเลขทั้งหมด (เพื่อป้องกัน TypeError ใน remove_outliers) ***
    def convert_to_numeric_all(self, df, columns):
        """แปลงคอลัมน์ทั้งหมดในรายการให้เป็นตัวเลข และจัดการค่าผิดพลาดเป็น NaN"""
        df = df.copy()
        print(f"Starting comprehensive numeric conversion...")
        for col in columns:
            if col in df.columns:
                # ***แก้ไข: ใช้ pd.to_numeric เพื่อแปลงคอลัมน์ทั้งหมดที่เหลือ***
                df[col] = pd.to_numeric(df[col], errors='coerce')
        print(f"✓ Completed comprehensive numeric conversion")
        return df

    def remove_outliers(self, df, columns, threshold=3):
        """ลบ outliers โดยใช้ IQR method"""
        df = df.copy()
        
        for col in columns:
            # ***แก้ไข: ตรวจสอบว่าเป็นตัวเลขก่อนทำคณิตศาสตร์***
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                # ***โค้ดจะรันได้เพราะ Q3 และ Q1 เป็นตัวเลข (float) แล้ว***
                IQR = Q3 - Q1 
                
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                # แทนที่ outliers ด้วย boundary values
                df.loc[df[col] < lower_bound, col] = lower_bound
                df.loc[df[col] > upper_bound, col] = upper_bound
        
        print(f"✓ Removed outliers from {len(columns)} columns")
        return df
    
    def handle_missing_values(self, df):
        """จัดการ missing values"""
        df = df.copy()
        
        # แก้ไข: ใช้ select_dtypes(include=np.number) เพื่อให้เลือกคอลัมน์ที่เป็นตัวเลขจริง ๆ ที่ถูกแปลงแล้ว
        numeric_cols = df.select_dtypes(include=[np.number]).columns 
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        # Fill numeric columns with median
        for col in numeric_cols:
            if df[col].isna().sum() > 0:
                df[col].fillna(df[col].median(), inplace=True)
        
        # Fill categorical columns with mode
        for col in categorical_cols:
            if df[col].isna().sum() > 0:
                df[col].fillna(df[col].mode()[0], inplace=True) 
        
        print(f"✓ Handled missing values")
        return df
    
    def clean_payment_behaviour(self, df):
        """ทำความสะอาด Payment_Behaviour column"""
        df = df.copy()
        
        # ลบแถวที่มี special characters แปลกๆ
        # ***แก้ไข: ต้องแปลงเป็น string ก่อนใช้ str.contains***
        df = df[~df['Payment_Behaviour'].astype(str).str.contains('[!@#$%^&*]', na=False)] 
        
        print(f"✓ Cleaned Payment_Behaviour column")
        return df
    
    def preprocess(self, df):
        """รันทุกขั้นตอนการ preprocess"""
        print("\n" + "="*50)
        print("Starting Data Preprocessing...")
        print("="*50 + "\n")
        
        df = self.clean_age(df)
        df = self.clean_credit_history_age(df)
        df = self.clean_amount_columns(df)
        df = self.clean_payment_of_min_amount(df)
        df = self.clean_payment_behaviour(df)
        
        # 1. รายการคอลัมน์ตัวเลขทั้งหมด
        numeric_cols = ['Annual_Income', 'Monthly_Inhand_Salary', 
                        'Num_Bank_Accounts', 'Num_Credit_Card',
                        'Outstanding_Debt', 'Num_of_Loan', 'Delay_from_due_date',
                        'Num_of_Delayed_Payment', 'Changed_Credit_Limit',
                        'Num_Credit_Inquiries', 'Total_EMI_per_month',
                        'Amount_invested_monthly', 'Monthly_Balance', 
                        'Credit_History_Age', 'Age']
        
        # *** 2. แก้ไข: แปลงคอลัมน์ตัวเลขทั้งหมดให้เป็น Numeric ก่อน remove_outliers ***
        # นี่คือขั้นตอนสุดท้ายที่ทำให้มั่นใจว่าไม่มี String ในคอลัมน์เหล่านี้
        df = self.convert_to_numeric_all(df, numeric_cols) 

        # 3. ลบ outliers จากคอลัมน์ที่เป็นตัวเลข
        df = self.remove_outliers(df, numeric_cols)
        
        # 4. จัดการ Missing Values ที่เหลือ
        df = self.handle_missing_values(df)
        
        print("\n" + "="*50)
        print("Preprocessing Completed!")
        print(f"Final shape: {df.shape}")
        print("="*50 + "\n")
        
        return df
    
    def save_data(self, df, filename="train_cleaned.csv"):
        """บันทึกข้อมูลที่ทำความสะอาดแล้ว"""
        filepath = self.data_path / filename
        df.to_csv(filepath, index=False)
        print(f"✓ Saved cleaned data to {filepath}")


if __name__ == "__main__":
    # ใช้งาน
    preprocessor = DataPreprocessor()
    
    # โหลดข้อมูล
    # โค้ดนี้จะใช้พาธ '../data/train.csv'
    df = preprocessor.load_data("train.csv") 
    
    # ทำความสะอาด
    df_cleaned = preprocessor.preprocess(df)
    
    # บันทึก
    preprocessor.save_data(df_cleaned, "train_cleaned.csv")
    
    # แสดงข้อมูลสรุป
    print("\nData Summary:")
    print(df_cleaned.info())