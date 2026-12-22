"""Walk-forward (expanding window) evaluation against a naive baseline.

Each fold trains only on dates before its test window, the way a model would be used in
practice. Every metric is reported for the model and for a simple baseline, so a model that
does not beat "predict zero" or "predict the average" is easy to spot.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_gamma_deviance,
    mean_poisson_deviance,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

FitPredict = Callable[[pd.DataFrame, pd.Series, pd.DataFrame], np.ndarray]
MetricFn = Callable[[np.ndarray, np.ndarray], dict[str, float]]

HIGHER_IS_BETTER = {"r2", "accuracy", "roc_auc"}


def zero_baseline(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
    """Always predict zero (for returns: "tomorrow is a flat day")."""
    return np.zeros(len(X_test))


def train_mean_baseline(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
    """Always predict the training average (for a 0/1 target: the historical up-rate)."""
    return np.full(len(X_test), float(np.mean(y_train)))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    prob = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    both_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, prob >= threshold)),
        "roc_auc": float(roc_auc_score(y_true, prob)) if both_classes else float("nan"),
        "brier": float(brier_score_loss(y_true, prob)),
        "log_loss": float(log_loss(y_true, prob, labels=[0, 1])),
    }


def glm_metrics(family: str) -> MetricFn:
    """Metrics suited to a GLM family, including its deviance where one applies."""
    if family == "binomial":
        return classification_metrics

    def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        result = regression_metrics(y_true, y_pred)
        positive_pred = np.clip(y_pred, 1e-9, None)
        if family == "gamma":
            result["gamma_deviance"] = float(mean_gamma_deviance(y_true, positive_pred))
        elif family == "poisson":
            result["poisson_deviance"] = float(mean_poisson_deviance(y_true, positive_pred))
        return result

    return metrics


@dataclass
class WalkForwardResult:
    folds: pd.DataFrame
    predictions: pd.DataFrame
    metric_names: list[str]

    def summary(self) -> pd.DataFrame:
        """Average of each metric across folds, for the model and the baseline."""
        rows = []
        for name in self.metric_names:
            model_value = self.folds[f"model_{name}"].mean()
            baseline_value = self.folds[f"baseline_{name}"].mean()
            if np.isnan(model_value) or np.isnan(baseline_value):
                better = "n/a"
            elif name in HIGHER_IS_BETTER:
                better = "model" if model_value > baseline_value else "baseline"
            else:
                better = "model" if model_value < baseline_value else "baseline"
            rows.append({"metric": name, "model": model_value, "baseline": baseline_value, "better": better})
        return pd.DataFrame(rows)

    def model_wins(self, metric: str) -> int:
        """Number of folds where the model beat the baseline on ``metric``."""
        model = self.folds[f"model_{metric}"]
        baseline = self.folds[f"baseline_{metric}"]
        wins = model > baseline if metric in HIGHER_IS_BETTER else model < baseline
        return int(wins.sum())


def walk_forward_evaluate(
    frame: pd.DataFrame,
    features: Sequence[str],
    target: str,
    fit_predict: FitPredict,
    baseline_predict: FitPredict,
    metric_fn: MetricFn,
    n_splits: int = 5,
    gap: int = 0,
) -> WalkForwardResult:
    """Train on the past, test on the next block of dates, repeat ``n_splits`` times.

    ``gap`` drops that many rows between each training and test window. Set it to the target's
    horizon (for example 5 for a 5-day-ahead target) so training targets never overlap test dates.
    """
    X = frame[list(features)]
    y = frame[target]
    dates = frame["date"]
    splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap)

    fold_rows = []
    prediction_frames = []
    metric_names: list[str] = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
        X_train, y_train, X_test = X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx]
        y_test = y.iloc[test_idx].to_numpy(dtype=float)
        model_pred = np.asarray(fit_predict(X_train, y_train, X_test), dtype=float)
        baseline_pred = np.asarray(baseline_predict(X_train, y_train, X_test), dtype=float)

        model_scores = metric_fn(y_test, model_pred)
        baseline_scores = metric_fn(y_test, baseline_pred)
        metric_names = list(model_scores)

        row = {
            "fold": fold,
            "train_start": dates.iloc[train_idx[0]],
            "train_end": dates.iloc[train_idx[-1]],
            "test_start": dates.iloc[test_idx[0]],
            "test_end": dates.iloc[test_idx[-1]],
            "n_train": len(train_idx),
            "n_test": len(test_idx),
        }
        row.update({f"model_{k}": v for k, v in model_scores.items()})
        row.update({f"baseline_{k}": v for k, v in baseline_scores.items()})
        fold_rows.append(row)

        prediction_frames.append(
            pd.DataFrame(
                {
                    "date": dates.iloc[test_idx].to_numpy(),
                    "fold": fold,
                    "actual": y_test,
                    "model": model_pred,
                    "baseline": baseline_pred,
                }
            )
        )

    return WalkForwardResult(
        folds=pd.DataFrame(fold_rows),
        predictions=pd.concat(prediction_frames, ignore_index=True),
        metric_names=metric_names,
    )


def baseline_verdict(result: WalkForwardResult, metric: str, baseline_name: str) -> str:
    """One plain-English sentence saying whether the model beat the baseline."""
    summary = result.summary().set_index("metric")
    model_value = summary.loc[metric, "model"]
    baseline_value = summary.loc[metric, "baseline"]
    wins = result.model_wins(metric)
    n_folds = len(result.folds)
    direction = "higher" if metric in HIGHER_IS_BETTER else "lower"
    beats = summary.loc[metric, "better"] == "model"
    outcome = "BEATS" if beats else "DOES NOT BEAT"
    return (
        f"The model {outcome} the baseline ({baseline_name}) on {metric} ({direction} is better): "
        f"{model_value:.6g} vs {baseline_value:.6g} on average, and won {wins} of {n_folds} test periods."
    )
