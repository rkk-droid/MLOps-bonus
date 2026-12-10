"""
Скрипт оптимизации гиперпараметров через Optuna с логированием в MLflow.
HW07: Optuna + MLflow Nested Runs.
"""

import os
from pathlib import Path
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
import mlflow
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "olistguard_fraud_hpo"

FEATURE_COLS = [
    "total_items_count",
    "total_products_price",
    "total_freight_value",
    "freight_ratio",
    "total_payment_value",
    "max_installments",
    "payment_sequential_count",
    "has_credit_card",
    "has_voucher",
    "has_boleto",
    "order_hour",
    "order_dayofweek",
]


def load_data():
    data_path = Path(__file__).resolve().parents[3] / "common" / "data" / "train_fraud.parquet"
    if data_path.exists():
        df = pd.read_parquet(data_path)
    else:
        np.random.seed(42)
        n = 1500
        df = pd.DataFrame({
            col: np.random.uniform(1, 100, n) for col in FEATURE_COLS
        })
        df["is_fraud"] = np.random.binomial(1, 0.03, n)
    return df


def run_hpo_study(n_trials: int = 5):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_data()
    X = df[FEATURE_COLS].copy()
    y = df["is_fraud"].copy()

    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    scale_pos_weight = float(n_neg / max(n_pos, 1))

    with mlflow.start_run(run_name="optuna_study_master") as parent_run:
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("scale_pos_weight", scale_pos_weight)

        def objective(trial: optuna.Trial) -> float:
            depth = trial.suggest_int("depth", 4, 8)
            learning_rate = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
            l2_leaf_reg = trial.suggest_float("l2_leaf_reg", 1.0, 10.0)
            iterations = 30 if os.getenv("HPO_FAST") == "1" else 200

            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params({
                    "depth": depth,
                    "learning_rate": learning_rate,
                    "l2_leaf_reg": l2_leaf_reg,
                })
                scores = []
                cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
                for train_idx, val_idx in cv.split(X, y):
                    model = CatBoostClassifier(
                        iterations=iterations,
                        depth=depth,
                        learning_rate=learning_rate,
                        l2_leaf_reg=l2_leaf_reg,
                        scale_pos_weight=scale_pos_weight,
                        verbose=False,
                    )
                    model.fit(X.iloc[train_idx], y.iloc[train_idx])
                    proba = model.predict_proba(X.iloc[val_idx])[:, 1]
                    scores.append(average_precision_score(y.iloc[val_idx], proba))
                mean_pr_auc = float(np.mean(scores))
                mlflow.log_metric("val_pr_auc", mean_pr_auc)
                return mean_pr_auc

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials)

        print(f"[✓] Лучший Trial: {study.best_trial.number}, PR-AUC: {study.best_value:.4f}")
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_pr_auc", study.best_value)

        # Обучение и логирование финальной модели
        best_model = CatBoostClassifier(
            iterations=300,
            **study.best_params,
            scale_pos_weight=scale_pos_weight,
            verbose=False,
        )
        best_model.fit(X, y)
        mlflow.catboost.log_model(best_model, artifact_path="model")
        print("[✓] Лучшая модель залогирована в MLflow Artifacts.")


if __name__ == "__main__":
    run_hpo_study(n_trials=3)
