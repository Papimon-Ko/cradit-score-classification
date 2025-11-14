# Credit Score Classification Project

The project classifies bank customers' credit scores into three levels: Good, Standard, and Poor.

## 📁 Project Structures

```
credit-score-classification/
├── data/                   # collect data (train.csv, test.csv)
├── notebooks/              # Jupyter notebooks for EDA and experimentation
├── src/                    # Main source code
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── model_evaluation.py
├── models/                 
├── results/                
├── requirements.txt        # Python packages
├── README.md              
└── .gitignore            
```

## 🚀 Let's Start !

### 1. install dependencies
```bash
pip install -r requirements.txt
```

### 2. Load Dataset
- Go to https://www.kaggle.com/datasets/parisrohan/credit-score-classification
- Download `train.csv` and `test.csv`
- Paste in `data/`

### 3. Run
```bash
# Data Preprocessing
python src/data_preprocessing.py

# Feature Engineering
python src/feature_engineering.py

# Model Training
python src/model_training.py

# Model Evaluation
python src/model_evaluation.py
```

## 📊 Dataset

- **Row**: ~100,000 records
- **Features**: 25 columns
- **Target**: Credit_Score (Good, Standard, Poor)
- **Problem**: Imbalanced classes, missing values, noisy data

## 🎯 Features Importance

- `Age`: อายุของลูกค้า
- `Annual_Income`: รายได้ต่อปี
- `Monthly_Inhand_Salary`: เงินเดือนรับสุทธิต่อเดือน
- `Num_Bank_Accounts`: จำนวนบัญชีธนาคาร
- `Num_Credit_Card`: จำนวนบัตรเครดิต
- `Outstanding_Debt`: หนี้คงค้าง
- `Credit_History_Age`: อายุของประวัติเครดิต
- `Payment_Behaviour`: พฤติกรรมการชำระเงิน

## 🤖 Moodeling

1. **Logistic Regression** (Baseline)
2. **Random Forest**
3. **XGBoost**
4. **LightGBM**
5. **Stacking Ensemble** (combine)

## 📈 Evaluation

- **Accuracy**
- **Precision, Recall, F1-Score** 
- **ROC-AUC Score**
- **Confusion Matrix**

## 🔧 Techniques

- **Data Cleaning**: handling missing values, outliers
- **Feature Engineering**: new features
- **SMOTE-ENN**: handling imbalanced data
- **Cross-Validation**: Check Accuracy
- **Hyperparameter Tuning**: Find the Best value

## 📝 Result

Results are saved in `results/`:
- Classification reports
- Confusion matrices
- Feature importance plots
- ROC curves

## 👨‍💻 Author

Papimon Konganrk

## 📄 License

MIT License
