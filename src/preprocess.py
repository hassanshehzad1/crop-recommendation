"""Preprocessing utilities for crop recommendation dataset."""

import os

import numpy as np
import pandas as pd


def load_data(data_path: str) -> pd.DataFrame:
    """Load the crop recommendation dataset.

    Args:
        data_path: Path to the CSV file.

    Returns:
        DataFrame with the loaded data.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    # Convert to absolute path if relative
    if not os.path.isabs(data_path):
        data_path = os.path.abspath(data_path)
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"File {data_path} not found. Check data/ folder.")
    df = pd.read_csv(data_path)
    return df


def outlier_report(df: pd.DataFrame, features: list, target: str, k: float = 1.5) -> pd.DataFrame:
    """Generate per-crop outlier report using IQR rule.

    This function identifies outliers per crop using the IQR method
    but does NOT remove any rows from the data.

    Args:
        df: Input DataFrame.
        features: List of feature column names.
        target: Target column name (crop label).
        k: IQR multiplier (default 1.5).

    Returns:
        DataFrame with per-crop outlier counts per feature.
    """
    grp = df.groupby(target)[features]
    Q1 = grp.transform(lambda x: x.quantile(0.25))
    Q3 = grp.transform(lambda x: x.quantile(0.75))
    IQR = Q3 - Q1
    low = Q1 - k * IQR
    high = Q3 + k * IQR
    mask = (df[features] < low) | (df[features] > high)

    by_crop = mask.groupby(df[target]).sum()
    by_crop["total"] = by_crop.sum(axis=1)
    return mask, by_crop


class LabelEncoder:
    """Custom label encoder for converting crop names to indices and back.

    This encoder sorts classes alphabetically to ensure consistent
    encoding across runs.
    """

    def __init__(self):
        self.classes_ = None
        self._to_index = None

    def fit(self, labels: np.ndarray):
        """Fit the encoder on unique labels.

        Args:
            labels: Array of string labels.

        Returns:
            self
        """
        self.classes_ = np.array(sorted(set(labels)))
        self._to_index = {name: i for i, name in enumerate(self.classes_)}
        return self

    def transform(self, labels: np.ndarray) -> np.ndarray:
        """Transform labels to integer indices.

        Args:
            labels: Array of string labels.

        Returns:
            Array of integer indices.

        Raises:
            ValueError: If unknown labels are encountered.
        """
        unknown = set(labels) - set(self._to_index)
        if unknown:
            raise ValueError(f"Unknown labels: {sorted(unknown)}")
        return np.array([self._to_index[name] for name in labels], dtype=int)

    def fit_transform(self, labels: np.ndarray) -> np.ndarray:
        """Fit and transform in one step.

        Args:
            labels: Array of string labels.

        Returns:
            Array of integer indices.
        """
        return self.fit(labels).transform(labels)

    def inverse_transform(self, indices: np.ndarray) -> np.ndarray:
        """Transform integer indices back to string labels.

        Args:
            indices: Array of integer indices.

        Returns:
            Array of string labels.
        """
        return self.classes_[np.asarray(indices, dtype=int)]


def stratified_train_test_split(
    X: np.ndarray,
    Y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Stratified train-test split ensuring each class has the same proportion.

    Args:
        X: Feature array of shape (n_samples, n_features).
        Y: Label array of shape (n_samples,).
        test_size: Proportion of data for test set (default 0.2).
        random_state: Random seed for reproducibility (default 42).

    Returns:
        Tuple of (X_train, Y_train, X_test, Y_test, train_idx, test_idx).
    """
    rng = np.random.default_rng(random_state)
    train_idx, test_idx = [], []

    for cls in np.unique(Y):
        idx = np.where(Y == cls)[0]
        rng.shuffle(idx)
        n_test = round(len(idx) * test_size)
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])

    train_idx = rng.permutation(train_idx)
    test_idx = rng.permutation(test_idx)

    return X[train_idx], Y[train_idx], X[test_idx], Y[test_idx], train_idx, test_idx


class Standardizer:
    """Standard scaler using mean and standard deviation.

    This scaler fits on training data (computes mean and std) and
    applies the same transformation to test data to prevent data leakage.
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray):
        """Fit the scaler on training data.

        Args:
            X: Training data array of shape (n_samples, n_features).

        Returns:
            self
        """
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1  # Avoid division by zero
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform data using fitted mean and std.

        Args:
            X: Data array of shape (n_samples, n_features).

        Returns:
            Standardized data array.
        """
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform in one step.

        Args:
            X: Data array of shape (n_samples, n_features).

        Returns:
            Standardized data array.
        """
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """Inverse transform scaled data back to original scale.

        Args:
            X_scaled: Standardized data array.

        Returns:
            Data in original scale.
        """
        return X_scaled * self.std_ + self.mean_
