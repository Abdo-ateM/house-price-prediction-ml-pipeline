import pandas as pd
from .config import TARGET, ID_COLUMN


def validate_house_prices_schema(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Validate that the loaded files match the House Prices schema."""
    if TARGET not in train_df.columns:
        raise ValueError(
            f"Expected target column '{TARGET}' in train.csv. "
            "The uploaded file may not be the House Prices dataset."
        )

    if ID_COLUMN not in train_df.columns or ID_COLUMN not in test_df.columns:
        raise ValueError(f"Expected ID column '{ID_COLUMN}' in both train.csv and test.csv.")

    pixel_like = [col for col in train_df.columns if col.startswith("pixel")]
    if "label" in train_df.columns and len(pixel_like) > 50:
        raise ValueError(
            "This looks like the MNIST digit dataset, not the House Prices dataset. "
            "Please replace data/raw/train.csv and data/raw/test.csv with the correct files."
        )
