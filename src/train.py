import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from .config import N_SPLITS, RANDOM_STATE
from .preprocess import build_preprocessor


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Lasso Regression": Lasso(alpha=0.001, max_iter=10000),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def compare_models(X, y):
    y_log = np.log1p(y)
    preprocessor = build_preprocessor(X)
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for name, model in get_models().items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        scores = cross_val_score(
            pipe, X, y_log,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
        )
        rmse_scores = -scores
        rows.append({
            "model": name,
            "cv_log_rmse_mean": float(rmse_scores.mean()),
            "cv_log_rmse_std": float(rmse_scores.std()),
        })

    rows = sorted(rows, key=lambda r: r["cv_log_rmse_mean"])
    return rows


def train_best_model(X, y, model_name="Gradient Boosting"):
    y_log = np.log1p(y)
    preprocessor = build_preprocessor(X)
    model = get_models()[model_name]
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X, y_log)
    return pipe
