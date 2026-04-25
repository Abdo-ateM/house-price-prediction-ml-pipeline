import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import ID_COLUMN, TARGET


def split_features_target(train_df: pd.DataFrame):
    X = train_df.drop(columns=[TARGET])
    y = train_df[TARGET]
    return X, y


def get_feature_columns(X: pd.DataFrame):
    excluded = [ID_COLUMN]
    feature_cols = [c for c in X.columns if c not in excluded]
    numeric_features = X[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X[feature_cols].select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric_features, categorical_features


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features, categorical_features = get_feature_columns(X)

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
