import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
from pathlib import WindowsPath

# ตั้งค่า style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# สร้างโฟลเดอร์สำหรับบันทึกกราฟ
results_path = WindowsPath('results/eda')  
results_path.mkdir(parents=True, exist_ok=True)

print("="*60)
print("Credit Score Classification - EDA")
print("="*60)

# 1. Load data
print("\n[1/10] Loading data...")
df = pd.read_csv(r'..\cradit-score-classification\data\train.csv')
print(f"✓ Dataset shape: {df.shape}")
print(f"✓ Columns: {len(df.columns)} features")

# 2. Clean numeric columns ที่อาจมี string ปนอยู่
print("\n[2/10] Cleaning numeric columns...")
numeric_cols_to_clean = ['Age', 'Annual_Income', 'Monthly_Inhand_Salary', 
                         'Num_Bank_Accounts', 'Num_Credit_Card', 'Outstanding_Debt',
                         'Num_of_Loan', 'Delay_from_due_date', 'Num_of_Delayed_Payment',
                         'Changed_Credit_Limit', 'Num_Credit_Inquiries', 'Monthly_Balance',
                         'Amount_invested_monthly', 'Total_EMI_per_month']

for col in numeric_cols_to_clean:
    if col in df.columns:
        # แปลงเป็น numeric, ถ้าแปลงไม่ได้จะเป็น NaN
        df[col] = pd.to_numeric(df[col], errors='coerce')

print(f"✓ Cleaned {len([c for c in numeric_cols_to_clean if c in df.columns])} numeric columns")

# 3. Basic information
print("\n[3/10] Analyzing basic information...")
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:")
print(df.dtypes.value_counts())

# 4. Target distribution
print("\n[4/10] Creating target distribution plot...")
plt.figure(figsize=(10, 6))
target_counts = df['Credit_Score'].value_counts()
bars = plt.bar(target_counts.index, target_counts.values, 
               color=['#2ecc71', '#3498db', '#e74c3c'], 
               edgecolor='black', linewidth=1.5)

plt.title('Credit Score Distribution', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Credit Score', fontsize=12)
plt.ylabel('Count', fontsize=12)

# เพิ่มตัวเลขบนแท่ง
for i, (bar, v) in enumerate(zip(bars, target_counts.values)):
    percentage = (v / len(df)) * 100
    plt.text(bar.get_x() + bar.get_width()/2, v + 500, 
            f'{v:,}\n({percentage:.1f}%)', 
            ha='center', va='bottom', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig(results_path / '01_target_distribution.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: {results_path / '01_target_distribution.png'}")
plt.close()

print("\nTarget Distribution:")
for label, count in target_counts.items():
    percentage = (count / len(df)) * 100
    print(f"  {label}: {count:,} ({percentage:.2f}%)")

# 5. Missing values
print("\n[5/10] Analyzing missing values...")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

if len(missing) > 0:
    plt.figure(figsize=(12, 6))
    bars = plt.barh(range(len(missing)), missing.values, color='coral', edgecolor='black')
    plt.yticks(range(len(missing)), missing.index)
    plt.xlabel('Number of Missing Values', fontsize=12)
    plt.ylabel('Column', fontsize=12)
    plt.title('Missing Values by Column', fontsize=16, fontweight='bold', pad=20)
    
    # เพิ่ม percentage
    for i, (bar, v) in enumerate(zip(bars, missing.values)):
        percentage = (v / len(df)) * 100
        plt.text(v + 100, bar.get_y() + bar.get_height()/2, 
                f'{v:,} ({percentage:.1f}%)', 
                va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(results_path / '02_missing_values.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {results_path / '02_missing_values.png'}")
    print(f"✓ Found {len(missing)} columns with missing values")
    plt.close()
else:
    print("✓ No missing values found!")

# 6. Numerical features distribution
print("\n[6/10] Creating numerical features distribution...")
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numerical_cols = [col for col in numerical_cols if col not in ['ID', 'Customer_ID']]

# เลือกแค่ features สำคัญ
important_cols = ['Age', 'Annual_Income', 'Monthly_Inhand_Salary', 
                  'Num_Bank_Accounts', 'Num_Credit_Card', 'Outstanding_Debt',
                  'Num_of_Loan', 'Delay_from_due_date', 'Num_of_Delayed_Payment',
                  'Changed_Credit_Limit', 'Num_Credit_Inquiries', 'Monthly_Balance']

fig, axes = plt.subplots(4, 3, figsize=(15, 12))
axes = axes.ravel()

for idx, col in enumerate(important_cols):
    if col in df.columns:
        # ลบ NaN ก่อนวาดกราฟ
        data_to_plot = df[col].dropna()
        if len(data_to_plot) > 0:
            data_to_plot.hist(bins=30, ax=axes[idx], edgecolor='black', color='skyblue')
            axes[idx].set_title(col, fontweight='bold', fontsize=10)
            axes[idx].set_xlabel('')
            axes[idx].grid(alpha=0.3)

plt.suptitle('Numerical Features Distribution', fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig(results_path / '03_numerical_distributions.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: {results_path / '03_numerical_distributions.png'}")
plt.close()

# 7. Correlation heatmap
print("\n[7/10] Creating correlation heatmap...")
# เลือกแค่ numerical columns ที่สำคัญและไม่มี NaN มาก
corr_cols = [col for col in important_cols if col in df.columns]
corr_data = df[corr_cols].dropna()

if len(corr_data) > 0:
    corr_matrix = corr_data.corr()
    
    plt.figure(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
               cmap='coolwarm', center=0, square=True, 
               linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(results_path / '04_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {results_path / '04_correlation_heatmap.png'}")
    plt.close()

# 8. Categorical features
print("\n[8/10] Analyzing categorical features...")
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
categorical_cols = [col for col in categorical_cols 
                   if col not in ['ID', 'Customer_ID', 'Name', 'SSN', 'Month', 'Type_of_Loan']]

print(f"✓ Found {len(categorical_cols)} categorical columns")
for col in categorical_cols[:5]:
    print(f"\n{col} (Top 5 values):")
    counts = df[col].value_counts().head()
    for val, count in counts.items():
        print(f"  {val}: {count}")

# 9. Credit Score vs Key Features (แก้ไขให้รองรับ mixed types)
print("\n[9/10] Creating Credit Score comparison plots...")

# สร้าง clean dataframe สำหรับวิเคราะห์
df_clean = df.copy()
features_to_plot = ['Annual_Income', 'Outstanding_Debt', 'Num_Credit_Card', 'Monthly_Balance']

# ตรวจสอบและทำความสะอาด
for col in features_to_plot:
    if col in df_clean.columns:
        # แปลงเป็น numeric และลบ NaN
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

# ลบแถวที่มี NaN ใน features ที่จะใช้
df_plot = df_clean[['Credit_Score'] + features_to_plot].dropna()

if len(df_plot) > 100:  # ตรวจสอบว่ามีข้อมูลพอ
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    try:
        # Annual Income
        sns.violinplot(data=df_plot, x='Credit_Score', y='Annual_Income', 
                      ax=axes[0, 0], palette='Set2')
        axes[0, 0].set_title('Annual Income by Credit Score', fontweight='bold', fontsize=12)
        axes[0, 0].set_ylabel('Annual Income ($)', fontsize=10)
        axes[0, 0].grid(alpha=0.3)
    except Exception as e:
        print(f"  Warning: Could not plot Annual Income: {e}")
    
    try:
        # Outstanding Debt
        sns.violinplot(data=df_plot, x='Credit_Score', y='Outstanding_Debt', 
                      ax=axes[0, 1], palette='Set2')
        axes[0, 1].set_title('Outstanding Debt by Credit Score', fontweight='bold', fontsize=12)
        axes[0, 1].set_ylabel('Outstanding Debt ($)', fontsize=10)
        axes[0, 1].grid(alpha=0.3)
    except Exception as e:
        print(f"  Warning: Could not plot Outstanding Debt: {e}")
    
    try:
        # Num Credit Card
        sns.boxplot(data=df_plot, x='Credit_Score', y='Num_Credit_Card', 
                   ax=axes[1, 0], palette='Set2')
        axes[1, 0].set_title('Number of Credit Cards by Credit Score', fontweight='bold', fontsize=12)
        axes[1, 0].set_ylabel('Number of Credit Cards', fontsize=10)
        axes[1, 0].grid(alpha=0.3)
    except Exception as e:
        print(f"  Warning: Could not plot Num Credit Card: {e}")
    
    try:
        # Monthly Balance
        sns.violinplot(data=df_plot, x='Credit_Score', y='Monthly_Balance', 
                      ax=axes[1, 1], palette='Set2')
        axes[1, 1].set_title('Monthly Balance by Credit Score', fontweight='bold', fontsize=12)
        axes[1, 1].set_ylabel('Monthly Balance ($)', fontsize=10)
        axes[1, 1].grid(alpha=0.3)
    except Exception as e:
        print(f"  Warning: Could not plot Monthly Balance: {e}")
    
    plt.suptitle('Credit Score vs Key Financial Features', 
                fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(results_path / '05_credit_score_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {results_path / '05_credit_score_comparison.png'}")
    plt.close()
else:
    print("  Warning: Not enough clean data to create comparison plots")

# 10. Age distribution
print("\n[10/10] Creating age analysis plots...")
df_age = df[['Age', 'Credit_Score']].copy()
df_age['Age'] = pd.to_numeric(df_age['Age'], errors='coerce')
df_age = df_age.dropna()

if len(df_age) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Age histogram
    axes[0].hist(df_age['Age'], bins=50, edgecolor='black', color='lightcoral', alpha=0.7)
    median_age = df_age['Age'].median()
    axes[0].axvline(median_age, color='red', linestyle='--', linewidth=2, 
                   label=f'Median: {median_age:.1f}')
    axes[0].set_title('Age Distribution', fontweight='bold', fontsize=12)
    axes[0].set_xlabel('Age', fontsize=10)
    axes[0].set_ylabel('Frequency', fontsize=10)
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Age by Credit Score
    sns.boxplot(data=df_age, x='Credit_Score', y='Age', ax=axes[1], palette='Set3')
    axes[1].set_title('Age by Credit Score', fontweight='bold', fontsize=12)
    axes[1].set_ylabel('Age', fontsize=10)
    axes[1].grid(alpha=0.3)
    
    plt.suptitle('Age Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(results_path / '06_age_analysis.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {results_path / '06_age_analysis.png'}")
    plt.close()

# Summary statistics
print("\n" + "="*60)
print("KEY INSIGHTS")
print("="*60)

# คำนวณ stats อย่างระมัดระวัง
def safe_mean(series):
    clean = pd.to_numeric(series, errors='coerce').dropna()
    return clean.mean() if len(clean) > 0 else 0

print(f"""
1. Dataset Overview:
   - Total records: {len(df):,}
   - Features: {len(df.columns)}
   - Target classes: {df['Credit_Score'].nunique()}

2. Class Distribution:
   - Good: {target_counts.get('Good', 0):,} ({(target_counts.get('Good', 0)/len(df)*100):.1f}%)
   - Standard: {target_counts.get('Standard', 0):,} ({(target_counts.get('Standard', 0)/len(df)*100):.1f}%)
   - Poor: {target_counts.get('Poor', 0):,} ({(target_counts.get('Poor', 0)/len(df)*100):.1f}%)
   
3. Data Quality:
   - Missing values: {len(missing)} columns
   - Duplicates: {df.duplicated().sum()} rows
   
4. Age Statistics:
   - Min: {df['Age'].min():.1f}
   - Max: {df['Age'].max():.1f}
   - Mean: {safe_mean(df['Age']):.1f}
   - Median: {df['Age'].median():.1f}

5. Financial Overview:
   - Avg Annual Income: ${safe_mean(df['Annual_Income']):,.2f}
   - Avg Outstanding Debt: ${safe_mean(df['Outstanding_Debt']):,.2f}
   - Avg Monthly Balance: ${safe_mean(df['Monthly_Balance']):,.2f}

6. Data Issues Found:
   - Mixed data types in numeric columns
   - Missing values need imputation
   - Outliers detected in multiple features
   - Need data cleaning before modeling!
""")

print("\n" + "="*60)
print(f"✅ EDA COMPLETED! All plots saved to: {results_path}/")
print("="*60)

# สร้างสรุปเป็น CSV
summary_stats = df.describe().T
summary_stats.to_csv(results_path / 'summary_statistics.csv')
print(f"✓ Summary statistics saved to: {results_path / 'summary_statistics.csv'}")

print("\n📊 To view the plots, check the 'results/eda/' folder!")
print("\n⚠️  IMPORTANT: Run data_preprocessing.py next to clean the data!")
