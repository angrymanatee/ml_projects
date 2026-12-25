from collections.abc import Iterator
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
import pytest

from kaggle_comps.credit_card_fraud import tune_lightgbm

NUM_ROWS = 400


@pytest.fixture
def experiment_id(tmp_path: Path) -> Iterator[str]:
    original_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield mlflow.set_experiment("test").experiment_id
    mlflow.set_tracking_uri(original_uri)


@pytest.fixture
def separable_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    labels = pd.Series(rng.random(NUM_ROWS) < 0.2)
    features = pd.DataFrame(
        {
            "signal": labels.to_numpy() + rng.normal(scale=0.3, size=NUM_ROWS),
            "noise": rng.normal(size=NUM_ROWS),
            "category": pd.Categorical(rng.choice(["a", "b", "c"], size=NUM_ROWS)),
        }
    )
    return features, labels


def test_objective_logs_cv_auc(
    experiment_id: str,
    separable_data: tuple[pd.DataFrame, pd.Series],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tune_lightgbm, "MAX_ROUNDS", 50)
    features, labels = separable_data
    study = optuna.create_study(direction="maximize")
    # Sampled min_child_samples can exceed the tiny fold size, which yields stumps.
    for _ in range(2):
        study.enqueue_trial({"min_child_samples": 20})
    study.optimize(
        lambda trial: tune_lightgbm.objective(
            trial, features, labels, n_folds=3, learning_rate=0.1, seed=0
        ),
        n_trials=2,
    )
    assert study.best_value > 0.9
    assert 1 <= study.best_trial.user_attrs["best_iteration"] <= 50

    runs = mlflow.MlflowClient().search_runs([experiment_id])
    assert len(runs) == 2
    assert all(run.data.tags["pruned"] == "false" for run in runs)
    assert {run.data.metrics["cv_ROC_AUC"] for run in runs} == {
        trial.value for trial in study.trials
    }


def test_pruning_callback_raises_when_study_prunes() -> None:
    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.ThresholdPruner(lower=1.1),
    )
    trial = study.ask()
    callback = tune_lightgbm.pruning_callback(trial)

    env = lgb.callback.CallbackEnv(
        model=lgb.CVBooster(),
        params={},
        iteration=tune_lightgbm.PRUNING_REPORT_INTERVAL - 1,
        begin_iteration=0,
        end_iteration=tune_lightgbm.MAX_ROUNDS,
        evaluation_result_list=[lgb.EvalResult("valid", "auc", 0.8, True, 0.01)],
    )
    with pytest.raises(optuna.TrialPruned):
        callback(env)
