# Credit Score Classification

This is a machine learning project I built to practice working with messy tabular data. The goal is to predict a customer's credit score as `Good`, `Standard`, or `Poor` from financial information and payment behaviour.

I used the Credit Score Classification dataset from Kaggle. The training file has about 100,000 rows and includes missing values, inconsistent numeric formats, outliers, and imbalanced target classes.

## What I worked on

- Explored the data and checked class distribution, missing values, and important financial variables.
- Cleaned numeric columns that contained strings, underscores, or invalid values.
- Created financial and behavioural features such as debt-to-income ratio, savings rate, EMI-to-salary ratio, and payment delay rate.
- Compared Logistic Regression, Random Forest, XGBoost, LightGBM, and a Stacking Ensemble.
- Used SMOTE-ENN to handle class imbalance.
- Evaluated the models with accuracy, weighted F1-score, classification reports, and confusion matrices.

## Project structure

```text
credit-score-classification/
├── data/                    # Local Kaggle data files (not committed)
├── models/                  # Saved best-model bundle (not committed)
├── notebooks/
│   └── eda_script.py        # Exploratory data analysis
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── model_evaluation.py
├── results/                 # Reports, plots, and model comparison results
├── tests/
│   └── test_credit_pipeline.py
├── requirements.txt
└── README.md
```

The dataset and model files are ignored by Git because they are large. To run the project, download the data separately and place `train.csv` and `test.csv` in `data/`.

## How the pipeline works

### 1. Data cleaning

`src/data_preprocessing.py` performs deterministic cleaning first. It converts numeric columns, parses `Credit_History_Age`, cleans payment-related fields, and marks impossible ages as missing.

Missing-value imputation and outlier clipping are not done at this stage anymore. They are learned only from the training split later, which avoids using information from the test set.

### 2. Feature engineering

`src/feature_engineering.py` creates 12 domain-based features, including:

- `Debt_to_Income_Ratio`
- `Credit_Utilization`
- `Monthly_Savings`
- `Savings_Rate`
- `Credit_per_Card`
- `Delay_Rate`
- `Avg_Delay_Days`
- `EMI_to_Salary`

The payment behaviour field is also split into `Spending_Pattern` and `Payment_Size`. The categorical values are encoded with an `OrdinalEncoder` inside the training pipeline so unseen categories can be handled during prediction.

### 3. Train-only preprocessing

Each model is trained through an imbalanced-learn pipeline containing:

1. IQR-based outlier clipping learned from `X_train`
2. Median imputation for numeric columns
3. Most-frequent imputation for categorical columns
4. Ordinal encoding with unknown-category handling
5. Standard scaling
6. SMOTE-ENN, when enabled
7. The classifier

The same pipeline is used during cross-validation and testing. The saved `best_model.joblib` file contains the model, preprocessing pipeline, target encoder, and feature engineering object together.

## Models

The project currently compares:

- Logistic Regression as a baseline
- Random Forest
- XGBoost
- LightGBM
- Stacking Ensemble

This project does not include hyperparameter tuning yet. The model settings are defined directly in `src/model_training.py`.

## Running the project

Run these commands from the project root:

```bash
pip install -r requirements.txt
python notebooks/eda_script.py
python src/data_preprocessing.py
python src/feature_engineering.py
python src/model_training.py
python src/model_evaluation.py
```

The training script saves the best-model bundle in `models/best_model.joblib` and writes the model comparison to `results/model_comparison.csv`. The evaluation script creates plots and a detailed report in `results/`.

## Current results

The checked-in result files were generated before the train-only pipeline refactor. They are kept as a reference, but I would rerun training before using the numbers in a report or resume.

The previous run selected LightGBM as the best model with:

| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| LightGBM | 69.89% | 0.7028 |
| XGBoost | 69.50% | 0.6973 |
| Stacking Ensemble | 69.13% | 0.6923 |
| Random Forest | 68.56% | 0.6877 |
| Logistic Regression | 60.11% | 0.6033 |

The class-level results show that the model does not perform equally well on every class, so I included the full classification report instead of relying only on accuracy.

## Tests

The regression tests cover the payment-size parsing, train-only imputation/scaling, and saved model bundle.

```bash
python -m unittest tests.test_credit_pipeline -v
```

## Next steps

- Rerun and compare the models after the pipeline refactor.
- Add a small prediction script that loads `best_model.joblib` and accepts a new customer record.
- Add more systematic model tuning and calibration if this is used beyond a learning project.

## Author

Papimon Konganrk

## License

MIT License
