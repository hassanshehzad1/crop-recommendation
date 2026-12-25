"""Tests for preprocessing module."""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import numpy as np
import pytest

from preprocess import (
    LabelEncoder,
    Standardizer,
    load_data,
    outlier_report,
    stratified_train_test_split,
)


def test_load_data():
    """Test data loading."""
    # Get absolute path to data file
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'Crop_recommendation.csv'))
    df = load_data(data_path)
    assert df.shape == (2200, 8)
    assert "N" in df.columns
    assert "label" in df.columns


def test_outlier_report():
    """Test outlier report generation."""
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'Crop_recommendation.csv'))
    df = load_data(data_path)
    features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    target = "label"

    mask, report = outlier_report(df, features, target)

    # Check mask shape
    assert mask.shape == (2200, 7)
    # Check report shape (22 crops x 8 columns including total)
    assert report.shape == (22, 8)
    # Check that total column exists
    assert "total" in report.columns
    # Data should be unchanged
    assert df.shape == (2200, 8)


def test_label_encoder():
    """Test label encoder round-trip."""
    encoder = LabelEncoder()
    labels = np.array(["rice", "maize", "rice", "maize", "chickpea"])

    # Fit and transform
    encoded = encoder.fit_transform(labels)
    assert len(encoded) == 5
    assert encoded.dtype == int

    # Inverse transform
    decoded = encoder.inverse_transform(encoded)
    assert np.array_equal(decoded, labels)

    # Test unknown label raises error
    with pytest.raises(ValueError, match="Unknown labels"):
        encoder.transform(["wheat"])


def test_stratified_train_test_split():
    """Test stratified split."""
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'Crop_recommendation.csv'))
    df = load_data(data_path)
    features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    target = "label"

    X = df[features].to_numpy(dtype=float)
    encoder = LabelEncoder()
    Y = encoder.fit_transform(df[target])

    X_train, Y_train, X_test, Y_test, train_idx, test_idx = stratified_train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    # Check shapes
    assert X_train.shape == (1760, 7)
    assert X_test.shape == (440, 7)
    assert Y_train.shape == (1760,)
    assert Y_test.shape == (440,)

    # Check per-class counts (80 train, 20 test)
    assert (np.bincount(Y_train) == 80).all()
    assert (np.bincount(Y_test) == 20).all()

    # Check no overlap
    assert len(set(train_idx) & set(test_idx)) == 0

    # Check same seed gives same split
    _X_train2, _Y_train2, _X_test2, _Y_test2, train_idx2, test_idx2 = stratified_train_test_split(
        X, Y, test_size=0.2, random_state=42
    )
    assert np.array_equal(train_idx, train_idx2)
    assert np.array_equal(test_idx, test_idx2)


def test_standardizer():
    """Test standard scaler."""
    data_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'Crop_recommendation.csv'))
    df = load_data(data_path)
    features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

    X = df[features].to_numpy(dtype=float)

    scaler = Standardizer()
    X_scaled = scaler.fit_transform(X)

    # Check train mean is 0 and std is 1
    assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(X_scaled.std(axis=0), 1)

    # Check inverse transform
    X_original = scaler.inverse_transform(X_scaled)
    assert np.allclose(X_original, X)

    # Test with constant column (no variance)
    X_const = np.ones((5, 2))
    scaler_const = Standardizer()
    X_const_scaled = scaler_const.fit_transform(X_const)
    assert np.isfinite(X_const_scaled).all()
