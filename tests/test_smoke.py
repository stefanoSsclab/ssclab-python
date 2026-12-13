import numpy as np
import pytest

from ssclab._core._smoke import dot_product


def test_cython_dot_product():
    a = np.array([1.5, 2.0, -3.5, 4.0], dtype=np.float64)
    b = np.array([2.0, -1.0, 4.0, 0.5], dtype=np.float64)
    expected = float(np.dot(a, b))
    assert dot_product(a, b) == pytest.approx(expected)


def test_cython_dot_product_length_mismatch():
    a = np.array([1.0, 2.0], dtype=np.float64)
    b = np.array([1.0], dtype=np.float64)
    with pytest.raises(ValueError):
        dot_product(a, b)
