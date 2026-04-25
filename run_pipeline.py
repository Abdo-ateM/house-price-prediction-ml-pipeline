import json
import joblib
import pandas as pd

from src.config import MODEL_DIR, OUTPUT_DIR, TEST_PATH, TRAIN_PATH
from src.data_validation import validate_house_prices_schema
from src.preprocess import split_features_target
from src.predict import make_submission
from src.train import compare_models, train_best_model


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)
    validate_house_prices_schema(train_df, test_df)

    X, y = split_features_target(train_df)

    comparison = compare_models(X, y)
    pd.DataFrame(comparison).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    best_name = comparison[0]["model"]
    best_model = train_best_model(X, y, model_name=best_name)
    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")

    submission = make_submission(best_model, test_df)
    submission.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    metrics = {
        "best_model": best_name,
        "best_cv_log_rmse": comparison[0]["cv_log_rmse_mean"],
        "all_models": comparison,
    }
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Pipeline completed successfully.")
    print(f"Best model: {best_name}")
    print(f"Best CV log RMSE: {comparison[0]['cv_log_rmse_mean']:.4f}")


if __name__ == "__main__":
    main()
