import numpy as np
import pytest

from ssclab._core.sparse_lu import SparseLU
from ssclab._core.sparse_matrix import SparseMatrix


def _dense_to_sparse_matrix(A: np.ndarray) -> SparseMatrix:
    m, n = A.shape
    row_cols = []
    row_vals = []
    for i in range(m):
        cols = np.nonzero(np.abs(A[i]) > 1e-15)[0].astype(np.int32)
        vals = A[i, cols].astype(np.float64)
        row_cols.append(cols)
        row_vals.append(vals)
    return SparseMatrix(n, m, row_cols, row_vals)


def _basis_dense(A: np.ndarray, basis: np.ndarray) -> np.ndarray:
    m, n = A.shape
    B = np.zeros((m, m), dtype=np.float64)
    for k, col in enumerate(basis):
        if col < n:
            B[:, k] = A[:, col]
        else:
            B[col - n, k] = -1.0
    return B


def test_sparse_matrix_operations_and_dynamic_rows():
    A = np.array(
        [
            [2.0, 0.0, -1.5, 4.0],
            [0.0, 3.0, 1.0, 0.0],
            [-2.0, 1.0, 0.0, 5.0],
        ],
        dtype=np.float64,
    )
    mat = _dense_to_sparse_matrix(A)
    assert mat.num_rows == 3
    assert mat.num_structural_cols == 4
    assert mat.total_cols == 7

    # Extract structural & logical columns
    for j in range(4):
        assert np.allclose(mat.extract_col(j), A[:, j])
    for i in range(3):
        expected = np.zeros(3)
        expected[i] = -1.0
        assert np.allclose(mat.extract_col(4 + i), expected)

    # dot_col
    y = np.array([1.5, -2.0, 0.5], dtype=np.float64)
    for j in range(4):
        assert mat.dot_col(j, y) == pytest.approx(float(y @ A[:, j]))
    for i in range(3):
        assert mat.dot_col(4 + i, y) == pytest.approx(-y[i])

    # compute_pivot_row
    rho = np.array([2.0, -1.0, 3.0], dtype=np.float64)
    piv = mat.compute_pivot_row(rho)
    expected_piv = np.concatenate([rho @ A, -rho])
    assert np.allclose(piv, expected_piv)

    # axpy_col
    rhs = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    mat.axpy_col(0, 2.5, rhs)
    assert np.allclose(rhs, np.array([1.0, 2.0, 3.0]) + 2.5 * A[:, 0])
    mat.axpy_col(5, 4.0, rhs)  # logical col for row 1 -> subtracts 4.0 from rhs[1]
    assert rhs[1] == pytest.approx(2.0 + 2.5 * A[1, 0] - 4.0)

    # Append 80 rows (forces row_capacity doubling) then truncate back
    for r in range(80):
        idx = mat.append_row(
            np.array([0, 2], dtype=np.int32),
            np.array([1.0, float(r + 1)], dtype=np.float64),
        )
        assert idx == 3 + r
    assert mat.num_rows == 83
    assert mat.total_cols == 87

    mat.truncate_rows(5)
    assert mat.num_rows == 5
    mat.truncate_rows(3)
    assert mat.num_rows == 3
    for j in range(4):
        assert np.allclose(mat.extract_col(j), A[:, j])


def test_sparse_lu_ftran_btran_logical_and_structural():
    rng = np.random.default_rng(42)
    for m in (1, 5, 25, 60):
        n = m + 10
        A = rng.normal(size=(m, n))
        # Make sparse (~30% density) + strong diagonal on first m cols so non-singular
        mask = rng.random((m, n)) < 0.30
        A = A * mask
        for i in range(m):
            A[i, i] += 5.0

        mat = _dense_to_sparse_matrix(A)
        lu = SparseLU()

        # 1. Pure logical basis (-I)
        basis_log = np.arange(n, n + m, dtype=np.int32)
        assert lu.factorize(mat, basis_log)
        assert not lu.is_singular
        rhs = rng.normal(size=m)
        x = rhs.copy()
        lu.ftran(x)
        assert np.allclose(x, -rhs, atol=1e-11)

        # 2. Mixed structural + logical basis
        basis_mix = np.array([i if i % 2 == 0 else n + i for i in range(m)], dtype=np.int32)
        B = _basis_dense(A, basis_mix)
        assert lu.factorize(mat, basis_mix)
        assert not lu.is_singular

        rhs = rng.normal(size=m)
        x = rhs.copy()
        lu.ftran(x)
        assert np.allclose(x, np.linalg.solve(B, rhs), atol=1e-10)

        y = rhs.copy()
        lu.btran(y)
        assert np.allclose(y, np.linalg.solve(B.T, rhs), atol=1e-10)


def test_sparse_lu_pfi_eta_updates():
    rng = np.random.default_rng(123)
    m, n = 20, 40
    A = rng.normal(size=(m, n)) * (rng.random((m, n)) < 0.35)
    for i in range(m):
        A[i, i] += 4.0

    mat = _dense_to_sparse_matrix(A)
    basis = np.arange(0, m, dtype=np.int32)
    lu = SparseLU()
    assert lu.factorize(mat, basis)

    # Perform 15 consecutive basis replacements with PFI eta updates
    B = _basis_dense(A, basis)
    for step in range(15):
        enter_col = m + step
        d = mat.extract_col(enter_col)
        lu.ftran(d)
        # Pick pivot row with largest |d[i]|
        piv_row = int(np.argmax(np.abs(d)))
        piv_val = float(d[piv_row])
        assert abs(piv_val) > 1e-6

        lu.update(piv_row, d, piv_val)
        basis[piv_row] = enter_col
        B = _basis_dense(A, basis)

        rhs = rng.normal(size=m)
        x = rhs.copy()
        lu.ftran(x)
        assert np.allclose(x, np.linalg.solve(B, rhs), atol=1e-9)

        y = rhs.copy()
        lu.btran(y)
        assert np.allclose(y, np.linalg.solve(B.T, rhs), atol=1e-9)

    assert lu.eta_count == 15


def test_sparse_lu_singular_detection():
    # Rank-deficient 3x3 basis: col 2 == col 0 + col 1
    A = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 2.0, 2.0],
            [1.0, 2.0, 3.0],
        ],
        dtype=np.float64,
    )
    mat = _dense_to_sparse_matrix(A)
    basis = np.array([0, 1, 2], dtype=np.int32)
    lu = SparseLU()
    ok = lu.factorize(mat, basis)
    assert not ok
    assert lu.is_singular
    assert len(lu.singular_positions) >= 1
