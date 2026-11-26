"""Load datasets for the from-scratch classifier.

Two sources are provided:
  - load_data(): a synthetic 10,000-sample binary classification dataset
    (sklearn.datasets.make_classification). Clean, no missing values,
    good for verifying the model's math is correct.
  - load_titanic_data(): the real Titanic passenger dataset. Messy, real
    data with missing values and categorical columns that need actual
    preprocessing -- a practical test of the whole pipeline.

sklearn/pandas are only used here to fetch/clean data, never to build
the model itself.
"""
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TITANIC_CSV_PATH = os.path.join(DATA_DIR, "titanic.csv")
TITANIC_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)


def load_data(n_samples=10_000, n_features=20, test_size=0.2, seed=42):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=15,
        n_redundant=5,
        n_classes=2,
        flip_y=0.02,  # a little label noise so the problem isn't trivially separable
        random_state=seed,
    )

    feature_names = np.array([f"feature_{i}" for i in range(n_features)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # Standardize features (mean 0, std 1) using TRAIN stats only,
    # so test data doesn't leak into training.
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    X_train = (X_train - mu) / sigma
    X_test = (X_test - mu) / sigma

    return X_train, X_test, y_train, y_test, feature_names


def _download_titanic_csv():
    os.makedirs(DATA_DIR, exist_ok=True)
    urllib.request.urlretrieve(TITANIC_URL, TITANIC_CSV_PATH)


def load_titanic_data(test_size=0.2, seed=42):
    """Load the real Titanic dataset: predict Survived (0/1) from passenger
    attributes. Downloads+caches the CSV on first use.

    Real-world messiness handled here:
      - Age and Embarked have missing values -> imputed.
      - Sex and Embarked are categorical -> one-hot encoded.
      - Name, Ticket, Cabin, PassengerId are dropped: free-text/high-cardinality
        identifiers that a plain logistic regression can't use without heavy
        feature engineering (out of scope for this learning project).
    """
    if not os.path.exists(TITANIC_CSV_PATH):
        _download_titanic_csv()

    df = pd.read_csv(TITANIC_CSV_PATH)

    y = df["Survived"].to_numpy()

    features = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]].copy()

    # Split BEFORE imputing, so we only ever learn fill-in values from train data.
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=test_size, random_state=seed, stratify=y
    )
    train_features = features.iloc[train_idx].copy()
    test_features = features.iloc[test_idx].copy()
    y_train, y_test = y[train_idx], y[test_idx]

    # Impute missing Age with the TRAIN median, missing Embarked with the
    # TRAIN mode -- using only statistics learned from training data.
    age_median = train_features["Age"].median()
    embarked_mode = train_features["Embarked"].mode()[0]

    for df_ in (train_features, test_features):
        df_["Age"] = df_["Age"].fillna(age_median)
        df_["Embarked"] = df_["Embarked"].fillna(embarked_mode)

    # One-hot encode categorical columns. Fit categories on TRAIN only, then
    # apply the identical columns to test (so an unseen category in test
    # can't silently create a new column there).
    train_features = pd.get_dummies(train_features, columns=["Sex", "Embarked"])
    test_features = pd.get_dummies(test_features, columns=["Sex", "Embarked"])
    test_features = test_features.reindex(columns=train_features.columns, fill_value=0)

    feature_names = train_features.columns.to_numpy()
    X_train = train_features.to_numpy(dtype=float)
    X_test = test_features.to_numpy(dtype=float)

    # Standardize using TRAIN stats only (same rule as load_data).
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0] = 1.0  # guard against a constant column (e.g. all-0 dummy)
    X_train = (X_train - mu) / sigma
    X_test = (X_test - mu) / sigma

    return X_train, X_test, y_train, y_test, feature_names


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_names = load_data()
    print("-- Synthetic data --")
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("Class balance (train):", np.bincount(y_train))
    print("First 5 feature names:", list(feature_names[:5]))

    X_train, X_test, y_train, y_test, feature_names = load_titanic_data()
    print("\n-- Titanic data --")
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("Class balance (train):", np.bincount(y_train))
    print("Feature names:", list(feature_names))
