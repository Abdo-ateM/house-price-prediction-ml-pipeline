import numpy as np
import pandas as pd
from .config import ID_COLUMN


def make_submission(model, test_df: pd.DataFrame) -> pd.DataFrame:
    predictions_log = model.predict(test_df)
    predictions = np.expm1(predictions_log)
    return pd.DataFrame({
        ID_COLUMN: test_df[ID_COLUMN],
        "SalePrice": predictions,
    })
