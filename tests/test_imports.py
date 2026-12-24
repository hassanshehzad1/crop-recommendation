"""Test that all src modules can be imported."""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))


def test_import_preprocess():
    """Test that preprocess module can be imported."""
    import preprocess
    assert preprocess is not None


def test_import_metrics():
    """Test that metrics module can be imported."""
    import metrics
    assert metrics is not None


def test_import_baselines():
    """Test that baselines module can be imported."""
    import baselines
    assert baselines is not None


def test_import_knn():
    """Test that knn module can be imported."""
    import knn
    assert knn is not None


def test_import_random_forest():
    """Test that random_forest module can be imported."""
    import random_forest
    assert random_forest is not None


def test_import_mlp():
    """Test that mlp module can be imported."""
    import mlp
    assert mlp is not None


def test_import_cv():
    """Test that cv module can be imported."""
    import cv
    assert cv is not None
