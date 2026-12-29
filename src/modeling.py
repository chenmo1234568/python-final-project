# -*- coding: utf-8 -*-
"""Model tuning, evaluation and comparison with a small class-based interface."""
from __future__ import annotations

import warnings
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, MODEL_LABELS, MODEL_NAMES, SEED, TARGET, TEST_SIZE
from .exceptions import DataQualityError, ModelConfigurationError, ModelingError
from .metrics import (
    calibration_intercept_slope, classification_metrics, delong_auc,
    delong_paired, evaluate_predictions, youden_threshold,
)


def split_dataset(df: pd.DataFrame, target: str = TARGET, test_size: float = TEST_SIZE,
                  seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 70/30 split by institution x outcome (pre-specified)."""
    if target not in df.columns or "institution_group" not in df.columns:
        raise ModelConfigurationError("split requires target and institution_group")
    stratum = df["institution_group"].astype(str) + "_" + df[target].astype(int).astype(str)
    train, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=stratum,
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def model_specs(seed: int = SEED) -> dict:
    """Estimators and search grids.  Scaling is inside the logistic pipeline."""
    return {
        "logistic": {
            "estimator": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, solver="lbfgs", random_state=seed)),
            ]),
            "param_grid": {"clf__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
            "search_space": "C ∈ {0.01, 0.03, 0.1, 0.3, 1, 3, 10}（L2 正则）",
        },
        "random_forest": {
            "estimator": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
            "param_grid": {"max_depth": [3, 5, None], "min_samples_leaf": [5, 10, 20],
                           "max_features": ["sqrt"]},
            "search_space": "max_depth ∈ {3, 5, 不限}，min_samples_leaf ∈ {5, 10, 20}",
        },
        "gradient_boosting": {
            "estimator": HistGradientBoostingClassifier(random_state=seed),
            "param_grid": {"learning_rate": [0.03, 0.05, 0.1], "max_depth": [2, 3, 5],
                           "max_iter": [200], "min_samples_leaf": [20]},
            "search_space": "learning_rate ∈ {0.03, 0.05, 0.1}，max_depth ∈ {2, 3, 5}",
        },
    }


class RiskModelBenchmark:
    """Tune and evaluate several classifiers on one fixed train/test split.

    The class owns the split, the search grids and the fitted estimators.  It
    never touches the test set during tuning; test predictions are produced only
    in ``evaluate`` after the best configuration has been selected by 5-fold
    cross-validation on the training set.
    """

    def __init__(self, train: pd.DataFrame, test: pd.DataFrame,
                 features: Iterable[str] = FEATURES, target: str = TARGET,
                 seed: int = SEED):
        self.features = list(features)
        self.target = target
        self.seed = seed
        self.train = train.reset_index(drop=True)
        self.test = test.reset_index(drop=True)

        for name, frame in (("训练集", self.train), ("测试集", self.test)):
            missing = [c for c in self.features + [self.target] if c not in frame.columns]
            if missing:
                raise ModelConfigurationError(f"{name} missing columns: " + ", ".join(missing))
            if frame[self.target].isna().any():
                raise DataQualityError(f"{name} has missing target values")
        if set(self.train[self.target].unique()) != {0, 1}:
            raise DataQualityError("training target must contain both 0 and 1")
        if set(self.test[self.target].unique()) != {0, 1}:
            raise DataQualityError("test target must contain both 0 and 1")
        if "row_id" in self.train.columns and "row_id" in self.test.columns:
            if not set(self.train["row_id"]).isdisjoint(set(self.test["row_id"])):
                raise ModelConfigurationError("train and test share row_id values")

        self.X_train = self.train[self.features].to_numpy(dtype=float)
        self.y_train = self.train[self.target].to_numpy(dtype=int)
        self.X_test = self.test[self.features].to_numpy(dtype=float)
        self.y_test = self.test[self.target].to_numpy(dtype=int)
        self.specs = model_specs(seed)
        self.searches: dict[str, GridSearchCV] = {}
        self.results: dict[str, dict] = {}
        self.predictions: dict[str, np.ndarray] = {}
        self._cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # ------------------------------------------------------------------
    def tune(self, name: str) -> GridSearchCV:
        if name not in self.specs:
            raise ModelConfigurationError(
                f"unknown model {name!r}; choices: {', '.join(MODEL_NAMES)}"
            )
        if name in self.searches:
            return self.searches[name]
        spec = self.specs[name]
        search = GridSearchCV(
            estimator=spec["estimator"], param_grid=spec["param_grid"],
            scoring="roc_auc", cv=self._cv, n_jobs=1, refit=True,
            return_train_score=True, error_score="raise",
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                search.fit(self.X_train, self.y_train)
        except Exception as exc:
            raise ModelingError(f"tuning failed for {name}: {exc}") from exc
        self.searches[name] = search
        return search

    def evaluate(self, name: str) -> dict:
        if name in self.results:
            return self.results[name]
        search = self.tune(name)
        best = search.best_estimator_
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                oof = cross_val_predict(
                    clone(best), self.X_train, self.y_train,
                    cv=self._cv, method="predict_proba", n_jobs=1,
                )[:, 1]
            pred_test = best.predict_proba(self.X_test)[:, 1]
        except Exception as exc:
            raise ModelingError(f"prediction failed for {name}: {exc}") from exc

        threshold = youden_threshold(self.y_train, oof)
        metrics = evaluate_predictions(self.y_test, pred_test, threshold)
        metrics.update({
            "model": name,
            "model_label": MODEL_LABELS[name],
            "cv_auc": float(delong_auc(self.y_train, oof)["auc"]),
            "best_params": search.best_params_,
        })
        self.results[name] = metrics
        self.predictions[name] = pred_test
        return metrics

    def run(self, names: Iterable[str] = MODEL_NAMES) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        names = list(names)
        rows, tuning_rows = [], []
        for name in names:
            metrics = self.evaluate(name)
            search = self.searches[name]
            rows.append(metrics)
            res = pd.DataFrame(search.cv_results_)
            param_cols = [c for c in res.columns if c.startswith("param_")]
            keep = param_cols + ["mean_test_score", "std_test_score", "mean_train_score",
                                 "rank_test_score"]
            res = res[keep].copy()
            res.insert(0, "model", name)
            res = res.sort_values("mean_test_score", ascending=False).head(8)
            tuning_rows.append(res)

        perf = pd.DataFrame(rows)
        tuning = pd.concat(tuning_rows, ignore_index=True)

        # Paired DeLong tests against the logistic model.
        if "logistic" in self.predictions:
            ref = self.predictions["logistic"]
            comp = []
            for name in names:
                if name == "logistic":
                    continue
                d = delong_paired(self.y_test, self.predictions[name], ref)
                comp.append({"model": name, "delta_auc": d["diff"], "ci_low": d["ci_low"],
                             "ci_high": d["ci_high"], "p": d["p"]})
            comparisons = pd.DataFrame(comp)
        else:
            comparisons = pd.DataFrame()
        return perf, tuning, comparisons

    def logistic_effects(self) -> pd.DataFrame:
        """Odds ratios per 1 SD for the fitted logistic model."""
        if "logistic" not in self.searches:
            self.tune("logistic")
        best = self.searches["logistic"].best_estimator_
        clf = best.named_steps["clf"]
        rows = []
        for name, coef in zip(self.features, clf.coef_[0]):
            rows.append({"feature": name, "coef": float(coef), "odds_ratio": float(np.exp(coef))})
        return pd.DataFrame(rows)
