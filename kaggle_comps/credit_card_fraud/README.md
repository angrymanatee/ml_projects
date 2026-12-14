# Credit Card Fraud — Kaggle Playground S6E11

Kaggle competition: [Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11) (`playground-series-s6e11`). Deadline 2026-11-30 (closed; late submissions only).

## Task

Binary classification on tabular, synthetic transaction data: predict $P(\texttt{is\_fraud} = 1)$ for each test row.

- Submission: CSV `id,is_fraud` with a probability per row (see `sample_submission.csv`).
- Metric: not yet verified from the competition page. Probability submissions suggest ROC AUC, the usual Playground binary metric. Confirm on the Evaluation tab before tuning.

## Data

Stored in `data/credit_card_fraud/` (gitignored). Download with `FraudData(download=True)`, which calls `common.paths.download_competition`.

| File | Rows | Notes |
|---|---|---|
| `train.csv` | 699,960 | 24 features + `is_fraud` |
| `test.csv` | 299,984 | ids start at 699,960 |
| `sample_submission.csv` | 299,984 | constant prediction = train prior |

- Class balance: 1.67% positive in train, so expect heavy imbalance.
- No missing values in train.

### Features

- **Numeric:** `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`, `merchant_risk_score`, `prior_disputes`
- **Cyclic integer:** `time_of_day_hour` (0–23), `day_of_week`
- **Categorical:** `merchant_category` (12), `card_type` (5), `auth_method` (5), `channel` (5), `device_type` (8)
- **Boolean:** `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt`

## Layout

| Path | Purpose |
|---|---|
| `data.py` | `FraudData`: loads train, test and sample submission as DataFrames indexed by `id` |
| `DataExploration.ipynb` | EDA |

## Usage

```python
from kaggle_comps.credit_card_fraud.data import FraudData

data = FraudData()               # pass download=True on first run
data.train_data, data.test_data, data.sample_submission
```

```bash
uv run kaggle competitions submit -c playground-series-s6e11 -f submission.csv -m "<message>"
```
