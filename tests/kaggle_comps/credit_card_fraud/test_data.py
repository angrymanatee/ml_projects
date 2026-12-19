from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kaggle_comps.credit_card_fraud import data as fraud_data
from kaggle_comps.credit_card_fraud.data import (
    BOOLEAN_COLS,
    CATEGORICAL_COLS,
    COMPETITION_NAME,
    CYCLIC_COLS,
    FLOAT_COLS,
    INPUT_COLS,
    OUTPUT_COL,
    FraudData,
    preprocess_model,
)

NUM_ROWS = 6


def make_feature_frame(num_rows: int = NUM_ROWS, id_offset: int = 0) -> pd.DataFrame:
    """Synthetic frame with every input column, in the raw CSV representation."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"id": np.arange(id_offset, id_offset + num_rows)})
    for col in FLOAT_COLS:
        frame[col] = rng.normal(size=num_rows)
    frame["time_of_day_hour"] = np.arange(num_rows) % 24
    frame["day_of_week"] = np.arange(num_rows) % 7
    for col in CATEGORICAL_COLS:
        frame[col] = [f"{col}_{idx % 2}" for idx in range(num_rows)]
    for col in BOOLEAN_COLS:
        frame[col] = [str(idx % 2 == 0) for idx in range(num_rows)]
    return frame


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    train = make_feature_frame()
    train[OUTPUT_COL] = [1.0, 0.0] * (NUM_ROWS // 2)
    train.to_csv(tmp_path / "train.csv", index=False)
    make_feature_frame(id_offset=100).to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": np.arange(100, 100 + NUM_ROWS), OUTPUT_COL: 0.0167}).to_csv(
        tmp_path / "sample_submission.csv", index=False
    )
    return tmp_path


class TestFraudData:
    def test_frames_indexed_by_id(self, data_dir: Path) -> None:
        loaded = FraudData(data_dir=data_dir)
        assert loaded.train_data.index.name == "id"
        assert list(loaded.test_data.index) == list(range(100, 100 + NUM_ROWS))
        assert loaded.sample_submission.index.name == "id"
        assert "id" not in loaded.train_data.columns

    def test_boolean_columns_cast_to_bool(self, data_dir: Path) -> None:
        loaded = FraudData(data_dir=data_dir)
        for frame in (loaded.train_data, loaded.test_data):
            assert all(frame[col].dtype == bool for col in BOOLEAN_COLS)
        assert loaded.train_data["used_vpn"].tolist() == [True, False] * (NUM_ROWS // 2)

    def test_categorical_columns_cast_to_category(self, data_dir: Path) -> None:
        loaded = FraudData(data_dir=data_dir)
        for frame in (loaded.train_data, loaded.test_data):
            assert all(frame[col].dtype == "category" for col in CATEGORICAL_COLS)

    def test_train_target_cast_to_bool(self, data_dir: Path) -> None:
        loaded = FraudData(data_dir=data_dir)
        assert loaded.train_data[OUTPUT_COL].dtype == bool
        assert loaded.train_data[OUTPUT_COL].sum() == NUM_ROWS // 2

    def test_test_data_has_no_target(self, data_dir: Path) -> None:
        loaded = FraudData(data_dir=data_dir)
        assert OUTPUT_COL not in loaded.test_data.columns
        assert set(INPUT_COLS) == set(loaded.test_data.columns)

    def test_sample_submission_keeps_probabilities(self, data_dir: Path) -> None:
        loaded = FraudData(data_dir=data_dir)
        assert loaded.sample_submission[OUTPUT_COL].dtype == float
        assert loaded.sample_submission[OUTPUT_COL].iloc[0] == pytest.approx(0.0167)

    def test_default_data_dir(
        self, data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (data_dir / "credit_card_fraud").mkdir()
        for name in ("train.csv", "test.csv", "sample_submission.csv"):
            (data_dir / name).rename(data_dir / "credit_card_fraud" / name)
        monkeypatch.setattr(fraud_data, "get_data_dir", lambda: data_dir)
        assert FraudData().data_dir == data_dir / "credit_card_fraud"

    def test_download_flag(
        self, data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = []
        monkeypatch.setattr(
            fraud_data,
            "download_competition",
            lambda slug, target_dir: calls.append((slug, target_dir)),
        )
        FraudData(data_dir=data_dir)
        assert calls == []
        FraudData(data_dir=data_dir, download=True)
        assert calls == [(COMPETITION_NAME, data_dir)]


class TestPreprocessModel:
    @pytest.fixture
    def features(self, data_dir: Path) -> pd.DataFrame:
        return FraudData(data_dir=data_dir).train_data

    def test_default_output_width(self, features: pd.DataFrame) -> None:
        transformed = preprocess_model().fit_transform(features)
        one_hot_width = sum(features[col].nunique() for col in CYCLIC_COLS)
        one_hot_width += sum(features[col].nunique() for col in CATEGORICAL_COLS)
        expected = len(FLOAT_COLS) + one_hot_width + len(BOOLEAN_COLS)
        assert transformed.shape == (NUM_ROWS, expected)

    def test_feature_names_exclude_target(self, features: pd.DataFrame) -> None:
        names = preprocess_model().fit(features).get_feature_names_out()
        assert "bool__used_vpn" in names
        assert not any(OUTPUT_COL in name for name in names)

    def test_only_requested_stages_built(self) -> None:
        preprocessor = preprocess_model(["amount_usd", "card_type"])
        assert [name for name, _, _ in preprocessor.transformers] == [
            "float",
            "categorical",
        ]
        assert preprocessor.transformers[0][2] == ["amount_usd"]

    def test_unlisted_columns_ignored(self) -> None:
        preprocessor = preprocess_model(["amount_usd", "not_a_column"])
        assert preprocessor.transformers == [
            ("float", preprocessor.transformers[0][1], ["amount_usd"])
        ]

    def test_floats_standardized(self, features: pd.DataFrame) -> None:
        transformed = np.asarray(preprocess_model(FLOAT_COLS).fit_transform(features))
        np.testing.assert_allclose(transformed.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(transformed.std(axis=0), 1.0)

    def test_booleans_pass_through(self, features: pd.DataFrame) -> None:
        transformed = preprocess_model(BOOLEAN_COLS).fit_transform(features)
        np.testing.assert_array_equal(transformed, features[BOOLEAN_COLS].to_numpy())

    def test_unknown_category_ignored(self, features: pd.DataFrame) -> None:
        preprocessor = preprocess_model(["card_type", "day_of_week"]).fit(features)
        unseen = features.head(1).copy()
        unseen["card_type"] = "never_seen"
        unseen["day_of_week"] = 99
        assert preprocessor.transform(unseen).sum() == 0
