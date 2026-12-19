from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from common.paths import download_competition, get_data_dir

PROJECT_NAME = "credit_card_fraud"
COMPETITION_NAME = "playground-series-s6e11"

OUTPUT_COL = "is_fraud"
FLOAT_COLS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "merchant_risk_score",
    "prior_disputes",
]
CYCLIC_COLS = [
    "time_of_day_hour",
    "day_of_week",
]
CATEGORICAL_COLS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
]
BOOLEAN_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
INPUT_COLS = FLOAT_COLS + CYCLIC_COLS + CATEGORICAL_COLS + BOOLEAN_COLS


class FraudData:
    """Load data for the Predicting Credit Card Fraud Kaggle project."""

    def __init__(self, data_dir: Path | None = None, download: bool = False) -> None:
        self.data_dir = data_dir or get_data_dir() / PROJECT_NAME
        if download:
            download_competition(COMPETITION_NAME, self.data_dir)
        self.train_data = self._cleanup_data(pd.read_csv(self.data_dir / "train.csv"))
        self.train_data[OUTPUT_COL] = self.train_data[OUTPUT_COL].astype(bool)
        self.test_data = self._cleanup_data(pd.read_csv(self.data_dir / "test.csv"))
        self.sample_submission = self._cleanup_data(
            pd.read_csv(self.data_dir / "sample_submission.csv")
        )

    @staticmethod
    def _cleanup_data(data_df: pd.DataFrame) -> pd.DataFrame:
        data_df = data_df.set_index("id")
        bool_cols = data_df.columns.intersection(BOOLEAN_COLS)
        if not bool_cols.empty:
            data_df[bool_cols] = data_df[bool_cols].astype(bool)
        cat_cols = data_df.columns.intersection(CATEGORICAL_COLS)
        if not cat_cols.empty:
            data_df[cat_cols] = data_df[cat_cols].astype("category")
        return data_df


def preprocess_model(cols: list[str] = INPUT_COLS) -> ColumnTransformer:
    trans_stages = []
    if float_cols := [col for col in cols if col in FLOAT_COLS]:
        trans_stages.append(("float", StandardScaler(), float_cols))
    if cyclic_cols := [col for col in cols if col in CYCLIC_COLS]:
        trans_stages.append(
            ("cyclic", OneHotEncoder(handle_unknown="ignore"), cyclic_cols)
        )
    if cat_cols := [col for col in cols if col in CATEGORICAL_COLS]:
        trans_stages.append(
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols)
        )
    if bool_cols := [col for col in cols if col in BOOLEAN_COLS]:
        trans_stages.append(
            ("bool", FunctionTransformer(feature_names_out="one-to-one"), bool_cols)
        )
    preprocessor = ColumnTransformer(trans_stages, remainder="drop")
    return preprocessor
