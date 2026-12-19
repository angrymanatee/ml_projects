"""Optuna hyperparameter sweep for LightGBM on the credit card fraud data.

Each trial scores one parameter set by stratified k-fold CV ROC AUC, with the number of
boosting rounds chosen by early stopping at a fixed learning rate. Trials are logged as
nested MLflow runs under a single parent study run; the parent records the best params.

Run with:
    uv run python -m kaggle_comps.credit_card_fraud.tune_lightgbm
    uv run python -m kaggle_comps.credit_card_fraud.tune_lightgbm --n-trials 100 --n-folds 3
"""

import argparse
from collections.abc import Callable
from typing import cast

import lightgbm as lgb
import mlflow
import optuna
import pandas as pd

from common.git import get_branch, get_sha
from common.model_registry import TRACKING_URI
from kaggle_comps.credit_card_fraud.data import OUTPUT_COL, FraudData

EXPERIMENT_NAME = "CreditCardFraud_LightGBM"
MAX_ROUNDS = 5000
EARLY_STOPPING_ROUNDS = 100
PRUNING_REPORT_INTERVAL = 25


def sample_params(trial: optuna.Trial) -> dict[str, float | int]:
    """Draw one LightGBM parameter set from the search space."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 2000, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 1.0),
    }


def pruning_callback(
    trial: optuna.Trial,
) -> Callable[[lgb.callback.CallbackEnv], None]:
    """LightGBM callback that reports CV AUC to Optuna and raises TrialPruned.

    Stands in for optuna_integration.LightGBMPruningCallback, which is not installed.
    """

    def _callback(env: lgb.callback.CallbackEnv) -> None:
        step = env.iteration + 1
        if step % PRUNING_REPORT_INTERVAL:
            return
        assert env.evaluation_result_list is not None
        # lgb.cv entries are (dataset_name, metric_name, mean, is_higher_better, stdv).
        auc_mean = next(
            entry[2] for entry in env.evaluation_result_list if entry[1] == "auc"
        )
        trial.report(auc_mean, step)
        if trial.should_prune():
            raise optuna.TrialPruned(f"pruned at round {step}, cv auc {auc_mean:.5f}")

    return _callback


def objective(
    trial: optuna.Trial,
    features: pd.DataFrame,
    labels: pd.Series,
    n_folds: int,
    learning_rate: float,
    seed: int,
) -> float:
    """Return mean CV ROC AUC for one sampled parameter set.

    Logs the trial as a nested MLflow run (a top-level run if no parent is active).
    Pruned trials are logged too, tagged ``pruned=true``, before TrialPruned propagates.
    """
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": learning_rate,
        "bagging_freq": 1,
        "seed": seed,
        "verbosity": -1,
        **sample_params(trial),
    }
    # A fresh Dataset per trial, with pre-filtering off, because min_child_samples
    # (min_data_in_leaf) is baked into a constructed Dataset when feature_pre_filter=True.
    train_dataset = lgb.Dataset(
        features, label=labels, params={"feature_pre_filter": False}
    )

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        mlflow.log_params(params)
        try:
            cv_results = cast(
                dict[str, list[float]],
                lgb.cv(
                    params,
                    train_dataset,
                    num_boost_round=MAX_ROUNDS,
                    nfold=n_folds,
                    stratified=True,
                    seed=seed,
                    callbacks=[
                        lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                        pruning_callback(trial),
                    ],
                ),
            )
        except optuna.TrialPruned:
            mlflow.set_tag("pruned", "true")
            raise

        auc_mean = cv_results["valid auc-mean"][-1]
        best_iteration = len(cv_results["valid auc-mean"])
        trial.set_user_attr("best_iteration", best_iteration)
        mlflow.set_tag("pruned", "false")
        mlflow.log_metrics(
            {
                "cv_ROC_AUC": auc_mean,
                "cv_ROC_AUC_std": cv_results["valid auc-stdv"][-1],
                "best_iteration": best_iteration,
            }
        )
    return auc_mean


def run_study(
    n_trials: int,
    n_folds: int,
    learning_rate: float,
    seed: int,
    study_name: str,
) -> optuna.Study:
    """Run the sweep on the full training set and log the best trial to the parent run."""
    fraud_data = FraudData()
    features = fraud_data.train_data.drop(OUTPUT_COL, axis="columns")
    labels = cast(pd.Series, fraud_data.train_data[OUTPUT_COL])

    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=200),
    )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(
        run_name=study_name,
        tags={"git_branch": get_branch(), "git_sha": get_sha(), "sweep": "optuna"},
    ):
        mlflow.log_params(
            {
                "n_trials": n_trials,
                "n_folds": n_folds,
                "learning_rate": learning_rate,
                "seed": seed,
                "max_rounds": MAX_ROUNDS,
                "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            }
        )
        study.optimize(
            lambda trial: objective(
                trial, features, labels, n_folds, learning_rate, seed
            ),
            n_trials=n_trials,
        )

        best = study.best_trial
        mlflow.log_params({f"best_{key}": value for key, value in best.params.items()})
        mlflow.log_metrics(
            {
                "best_cv_ROC_AUC": study.best_value,
                "best_iteration": best.user_attrs["best_iteration"],
                "best_trial_number": best.number,
                "n_pruned": sum(
                    trial.state == optuna.trial.TrialState.PRUNED
                    for trial in study.trials
                ),
            }
        )

    print(f"Best trial {best.number}: cv ROC AUC {study.best_value:.5f}")
    print(f"  best_iteration: {best.user_attrs['best_iteration']}")
    for key, value in best.params.items():
        print(f"  {key}: {value}")
    return study


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna sweep for fraud LightGBM")
    parser.add_argument("--n-trials", type=int, default=75)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--study-name", type=str, default="lightgbm_optuna_sweep")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_study(
        n_trials=args.n_trials,
        n_folds=args.n_folds,
        learning_rate=args.learning_rate,
        seed=args.seed,
        study_name=args.study_name,
    )


if __name__ == "__main__":
    main()
