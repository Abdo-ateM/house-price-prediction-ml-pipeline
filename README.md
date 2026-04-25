# House Price Prediction ML Pipeline

End-to-end machine learning pipeline for predicting house sale prices using the Ames Housing / House Prices dataset. The project focuses on professional ML workflow design: data validation, preprocessing, feature engineering, model comparison, evaluation, and submission generation.

## Project Overview

This repository is designed as a clean portfolio project for tabular regression. It predicts house prices from structured real-estate features such as zoning, lot size, neighborhood, building quality, year built, basement features, garage information, and sale condition.

The pipeline is implemented with scikit-learn and includes:

- data validation for expected House Prices columns
- numeric and categorical preprocessing
- missing value handling
- one-hot encoding for categorical features
- log transformation of `SalePrice`
- model comparison using cross-validation
- final model training
- evaluation metrics
- optional Kaggle-style submission generation

## Dataset

Expected files should be placed in `data/raw/`:

```text
data/raw/train.csv
data/raw/test.csv
data/raw/sample_submission.csv
```

The target column in the training file must be:

```text
SalePrice
```

A data dictionary is included in:

```text
data/raw/data_description.txt
```

> Note: the raw CSV files are not included in this cleaned repository package because the uploaded CSV files did not match the House Prices schema. Add the correct House Prices/Ames Housing `train.csv`, `test.csv`, and `sample_submission.csv` before running the full pipeline.

## Repository Structure

```text
house-price-prediction-ml-pipeline/
├── data/
│   └── raw/
│       ├── README.md
│       └── data_description.txt
├── notebooks/
│   └── House_Price_Prediction_ML_Pipeline.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_validation.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── outputs/
├── models/
├── run_pipeline.py
├── requirements.txt
├── PROJECT_SUMMARY.md
└── README.md
```

## Models

The pipeline compares several regression models:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- Gradient Boosting Regressor

## Evaluation Metrics

The project reports:

- RMSE on log-transformed SalePrice
- MAE on original SalePrice scale
- R² score on original SalePrice scale
- cross-validation RMSE comparison

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Abdo-ateM/house-price-prediction-ml-pipeline.git
cd house-price-prediction-ml-pipeline
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Add dataset files

Place the correct dataset files in:

```text
data/raw/train.csv
data/raw/test.csv
data/raw/sample_submission.csv
```

### 5. Run the pipeline

```bash
python run_pipeline.py
```

Outputs will be saved in:

```text
outputs/metrics.json
outputs/model_comparison.csv
outputs/submission.csv
models/best_model.joblib
```

## Resume Line

Built an end-to-end house price prediction pipeline using scikit-learn, feature engineering, ColumnTransformer preprocessing, regression model comparison, cross-validation, and Kaggle-style submission generation.

## Topics

`machine-learning` `regression` `house-price-prediction` `scikit-learn` `feature-engineering` `data-preprocessing` `model-evaluation` `kaggle` `tabular-data`
