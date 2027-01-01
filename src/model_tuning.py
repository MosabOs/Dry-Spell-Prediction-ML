import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit


def tune_random_forest(X_train, y_train):
    """
    Tune a Random Forest using ordered training data and time-series CV.

    X_train must already be in chronological order. Parallelism is assigned
    to RandomizedSearchCV; the estimator itself runs single-threaded to avoid
    nested parallelism and excessive resource contention.
    """
    if not hasattr(X_train, "shape") or len(X_train.shape) != 2:
        raise ValueError("X_train must be a two-dimensional array or DataFrame.")
    if X_train.shape[0] == 0 or X_train.shape[1] == 0:
        raise ValueError("X_train must contain at least one row and one feature.")

    y_array = np.asarray(y_train)
    if y_array.ndim != 1:
        raise ValueError("y_train must be one-dimensional.")
    if len(y_array) != X_train.shape[0]:
        raise ValueError(
            f"X_train and y_train have different row counts: "
            f"{X_train.shape[0]} and {len(y_array)}."
        )
    if len(y_array) < 5:
        raise ValueError("At least five training observations are required.")
    if pd_is_missing(y_array):
        raise ValueError("y_train contains missing values.")
    if not set(np.unique(y_array)).issubset({0, 1}):
        raise ValueError("y_train must contain only binary labels 0 and 1.")
    if np.unique(y_array).size < 2:
        raise ValueError("y_train must contain both classes (0 and 1).")

    time_series_cv = TimeSeriesSplit(n_splits=4)
    for fold_number, (train_indices, validation_indices) in enumerate(
        time_series_cv.split(X_train), start=1
    ):
        fold_train_classes = np.unique(y_array[train_indices])
        fold_validation_classes = np.unique(y_array[validation_indices])
        if fold_train_classes.size < 2:
            raise ValueError(
                f"TimeSeriesSplit fold {fold_number} training partition "
                "does not contain both classes."
            )
        if not np.any(y_array[validation_indices] == 1):
            raise ValueError(
                f"TimeSeriesSplit fold {fold_number} validation partition "
                "contains no positive examples; average_precision is not "
                "meaningfully comparable for this fold."
            )
        if fold_validation_classes.size < 2:
            # Average precision can be calculated with only positives, but
            # the fold is not representative of the binary classification task.
            raise ValueError(
                f"TimeSeriesSplit fold {fold_number} validation partition "
                "does not contain both classes."
            )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
        )),
    ])

    param_distributions = {
        "classifier__n_estimators": [200, 300, 500],
        "classifier__max_depth": [None, 10, 20, 30],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", 0.5, 0.8],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=12,
        scoring="average_precision",
        cv=time_series_cv,
        random_state=42,
        n_jobs=-1,
        verbose=1,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_array)
    return search


def pd_is_missing(values):
    """Return True when a target array contains missing values."""
    return bool(pd.isna(values).any())
