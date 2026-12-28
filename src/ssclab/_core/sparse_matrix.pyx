# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Dynamic CSR + CSC sparse matrix for bounded-variable Revised Dual Simplex."""

from libc.math cimport fabs
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memcpy, memset
import numpy as np


cdef class SparseMatrix:
    """Dynamic sparse matrix supporting both row (CSR) and column (CSC) views.

    Represents:
        A x - I s = 0
    where columns 0 .. base_n-1 are structural variables and columns
    base_n .. base_n+m-1 are logical (slack/surplus) variables (-e_i).
    Supports appending cutting planes at the bottom and truncating them back.
    """

    def __cinit__(self, int base_n, int base_m, initial_row_cols, initial_row_vals):
        cdef int i, j, k, n_entries, cap, pos
        cdef int* counts = NULL
        cdef const int[::1] rcols_view
        cdef const double[::1] rvals_view

        if base_n < 0 or base_m < 0:
            raise ValueError("base_n and base_m must be non-negative")

        self.base_n = base_n
        self.base_m = base_m
        self.m = base_m
        self.row_capacity = base_m * 2 if base_m * 2 > base_m + 64 else base_m + 64

        self.row_cols = <int**>calloc(self.row_capacity, sizeof(int*))
        self.row_vals = <double**>calloc(self.row_capacity, sizeof(double*))
        self.row_len = <int*>calloc(self.row_capacity, sizeof(int))
        if self.row_cols == NULL or self.row_vals == NULL or self.row_len == NULL:
            raise MemoryError("Failed to allocate SparseMatrix row arrays")

        if base_n > 0:
            self.col_rows = <int**>calloc(base_n, sizeof(int*))
            self.col_vals = <double**>calloc(base_n, sizeof(double*))
            self.col_len = <int*>calloc(base_n, sizeof(int))
            self.col_cap = <int*>calloc(base_n, sizeof(int))
            counts = <int*>calloc(base_n, sizeof(int))
            if (
                self.col_rows == NULL
                or self.col_vals == NULL
                or self.col_len == NULL
                or self.col_cap == NULL
                or counts == NULL
            ):
                if counts != NULL:
                    free(counts)
                raise MemoryError("Failed to allocate SparseMatrix column arrays")
        else:
            self.col_rows = NULL
            self.col_vals = NULL
            self.col_len = NULL
            self.col_cap = NULL

        try:
            # Copy initial rows and count column nonzeros
            for i in range(base_m):
                rc_arr = np.ascontiguousarray(initial_row_cols[i], dtype=np.int32)
                rv_arr = np.ascontiguousarray(initial_row_vals[i], dtype=np.float64)
                n_entries = <int>rc_arr.shape[0]
                if <int>rv_arr.shape[0] != n_entries:
                    raise ValueError(f"Row {i} cols/vals length mismatch")
                self.row_len[i] = n_entries
                if n_entries > 0:
                    self.row_cols[i] = <int*>malloc(n_entries * sizeof(int))
                    self.row_vals[i] = <double*>malloc(n_entries * sizeof(double))
                    if self.row_cols[i] == NULL or self.row_vals[i] == NULL:
                        raise MemoryError("Failed to allocate row entry buffers")
                    rcols_view = rc_arr
                    rvals_view = rv_arr
                    memcpy(self.row_cols[i], &rcols_view[0], n_entries * sizeof(int))
                    memcpy(self.row_vals[i], &rvals_view[0], n_entries * sizeof(double))
                    for k in range(n_entries):
                        j = self.row_cols[i][k]
                        if j < 0 or j >= base_n:
                            raise IndexError(f"Column index {j} out of range [0, {base_n})")
                        counts[j] += 1

            # Allocate CSC buffers
            for j in range(base_n):
                cap = counts[j] + 4
                if cap < 4:
                    cap = 4
                self.col_cap[j] = cap
                self.col_rows[j] = <int*>malloc(cap * sizeof(int))
                self.col_vals[j] = <double*>malloc(cap * sizeof(double))
                if self.col_rows[j] == NULL or self.col_vals[j] == NULL:
                    raise MemoryError("Failed to allocate column entry buffers")

            # Populate CSC
            for i in range(base_m):
                n_entries = self.row_len[i]
                for k in range(n_entries):
                    j = self.row_cols[i][k]
                    pos = self.col_len[j]
                    self.col_rows[j][pos] = i
                    self.col_vals[j][pos] = self.row_vals[i][k]
                    self.col_len[j] = pos + 1
        finally:
            if counts != NULL:
                free(counts)

    def __dealloc__(self):
        cdef int i, j
        if self.row_cols != NULL:
            for i in range(self.m):
                if self.row_cols[i] != NULL:
                    free(self.row_cols[i])
            free(self.row_cols)
            self.row_cols = NULL
        if self.row_vals != NULL:
            for i in range(self.m):
                if self.row_vals[i] != NULL:
                    free(self.row_vals[i])
            free(self.row_vals)
            self.row_vals = NULL
        if self.row_len != NULL:
            free(self.row_len)
            self.row_len = NULL

        if self.col_rows != NULL:
            for j in range(self.base_n):
                if self.col_rows[j] != NULL:
                    free(self.col_rows[j])
            free(self.col_rows)
            self.col_rows = NULL
        if self.col_vals != NULL:
            for j in range(self.base_n):
                if self.col_vals[j] != NULL:
                    free(self.col_vals[j])
            free(self.col_vals)
            self.col_vals = NULL
        if self.col_len != NULL:
            free(self.col_len)
            self.col_len = NULL
        if self.col_cap != NULL:
            free(self.col_cap)
            self.col_cap = NULL

    @property
    def num_rows(self) -> int:
        return self.m

    @property
    def num_structural_cols(self) -> int:
        return self.base_n

    @property
    def total_cols(self) -> int:
        return self.base_n + self.m

    def get_row(self, int row):
        if row < 0 or row >= self.m:
            raise IndexError(f"Row index {row} out of range")
        cdef int n_entries = self.row_len[row]
        cols_out = np.empty(n_entries, dtype=np.int32)
        vals_out = np.empty(n_entries, dtype=np.float64)
        cdef int[::1] cv
        cdef double[::1] vv
        if n_entries > 0:
            cv = cols_out
            vv = vals_out
            memcpy(&cv[0], self.row_cols[row], n_entries * sizeof(int))
            memcpy(&vv[0], self.row_vals[row], n_entries * sizeof(double))
        return cols_out, vals_out

    def get_col(self, int col):
        if col < 0 or col >= self.base_n:
            raise IndexError(f"Structural column index {col} out of range")
        cdef int length = self.col_len[col]
        rows_out = np.empty(length, dtype=np.int32)
        vals_out = np.empty(length, dtype=np.float64)
        cdef int[::1] rv
        cdef double[::1] vv
        if length > 0:
            rv = rows_out
            vv = vals_out
            memcpy(&rv[0], self.col_rows[col], length * sizeof(int))
            memcpy(&vv[0], self.col_vals[col], length * sizeof(double))
        return rows_out, vals_out

    cdef int append_row_c(self, const int* cols, const double* vals, int length) noexcept nogil:
        cdef int new_row = self.m
        cdef int new_cap, k, j, clen, new_ccap
        cdef int** new_rcols
        cdef double** new_rvals
        cdef int* new_rlen
        cdef int* new_crows
        cdef double* new_cvals

        if self.m >= self.row_capacity:
            new_cap = self.row_capacity * 2
            new_rcols = <int**>realloc(self.row_cols, new_cap * sizeof(int*))
            if new_rcols != NULL:
                self.row_cols = new_rcols
            new_rvals = <double**>realloc(self.row_vals, new_cap * sizeof(double*))
            if new_rvals != NULL:
                self.row_vals = new_rvals
            new_rlen = <int*>realloc(self.row_len, new_cap * sizeof(int))
            if new_rlen != NULL:
                self.row_len = new_rlen
            if new_rcols == NULL or new_rvals == NULL or new_rlen == NULL:
                return -1
            for k in range(self.row_capacity, new_cap):
                self.row_cols[k] = NULL
                self.row_vals[k] = NULL
                self.row_len[k] = 0
            self.row_capacity = new_cap

        self.row_len[new_row] = length
        if length > 0:
            self.row_cols[new_row] = <int*>malloc(length * sizeof(int))
            self.row_vals[new_row] = <double*>malloc(length * sizeof(double))
            if self.row_cols[new_row] == NULL or self.row_vals[new_row] == NULL:
                return -1
            memcpy(self.row_cols[new_row], cols, length * sizeof(int))
            memcpy(self.row_vals[new_row], vals, length * sizeof(double))
        else:
            self.row_cols[new_row] = NULL
            self.row_vals[new_row] = NULL

        for k in range(length):
            j = cols[k]
            clen = self.col_len[j]
            if clen >= self.col_cap[j]:
                new_ccap = self.col_cap[j] * 2
                if new_ccap < 4:
                    new_ccap = 4
                new_crows = <int*>realloc(self.col_rows[j], new_ccap * sizeof(int))
                if new_crows != NULL:
                    self.col_rows[j] = new_crows
                new_cvals = <double*>realloc(self.col_vals[j], new_ccap * sizeof(double))
                if new_cvals != NULL:
                    self.col_vals[j] = new_cvals
                if new_crows == NULL or new_cvals == NULL:
                    return -1
                self.col_cap[j] = new_ccap
            self.col_rows[j][clen] = new_row
            self.col_vals[j][clen] = vals[k]
            self.col_len[j] = clen + 1

        self.m += 1
        return new_row

    def append_row(self, cols, vals) -> int:
        cdef int[::1] cols_arr = np.ascontiguousarray(cols, dtype=np.int32)
        cdef double[::1] vals_arr = np.ascontiguousarray(vals, dtype=np.float64)
        cdef int length = <int>cols_arr.shape[0]
        if <int>vals_arr.shape[0] != length:
            raise ValueError("cols and vals must have the same length")
        cdef int res
        if length > 0:
            res = self.append_row_c(&cols_arr[0], &vals_arr[0], length)
        else:
            res = self.append_row_c(NULL, NULL, 0)
        if res < 0:
            raise MemoryError("Failed to append row to SparseMatrix")
        return res

    cdef void truncate_rows_c(self, int target_m) noexcept nogil:
        cdef int i, k, j, rlen
        cdef int* cols
        if target_m < self.base_m or target_m >= self.m:
            return
        for i in range(target_m, self.m):
            cols = self.row_cols[i]
            rlen = self.row_len[i]
            if cols != NULL:
                for k in range(rlen):
                    j = cols[k]
                    while self.col_len[j] > 0 and self.col_rows[j][self.col_len[j] - 1] >= target_m:
                        self.col_len[j] -= 1
                free(cols)
                self.row_cols[i] = NULL
            if self.row_vals[i] != NULL:
                free(self.row_vals[i])
                self.row_vals[i] = NULL
            self.row_len[i] = 0
        self.m = target_m

    def truncate_rows(self, int target_m) -> None:
        self.truncate_rows_c(target_m)

    cdef void extract_col_c(self, int j, double* out) noexcept nogil:
        cdef int k, clen, row
        cdef int* r
        cdef double* v
        memset(out, 0, self.m * sizeof(double))
        if j < self.base_n:
            clen = self.col_len[j]
            r = self.col_rows[j]
            v = self.col_vals[j]
            for k in range(clen):
                out[r[k]] = v[k]
        else:
            row = j - self.base_n
            if 0 <= row < self.m:
                out[row] = -1.0

    def extract_col(self, int j, double[::1] out=None):
        if out is None:
            out_arr = np.empty(self.m, dtype=np.float64)
            out = out_arr
        else:
            out_arr = None
        if out.shape[0] < self.m:
            raise ValueError("Output buffer smaller than num_rows")
        if self.m > 0:
            self.extract_col_c(j, &out[0])
        return out_arr if out_arr is not None else np.asarray(out)

    cdef double dot_col_c(self, int j, const double* y) noexcept nogil:
        cdef int k, clen, row
        cdef int* r
        cdef double* v
        cdef double total = 0.0
        if j < self.base_n:
            clen = self.col_len[j]
            r = self.col_rows[j]
            v = self.col_vals[j]
            for k in range(clen):
                total += y[r[k]] * v[k]
            return total
        else:
            row = j - self.base_n
            if 0 <= row < self.m:
                return -y[row]
            return 0.0

    def dot_col(self, int j, const double[::1] y) -> float:
        if y.shape[0] < self.m:
            raise ValueError("Vector y smaller than num_rows")
        if self.m == 0:
            return 0.0
        return self.dot_col_c(j, &y[0])

    cdef void compute_pivot_row_c(self, const double* rho, double* out) noexcept nogil:
        cdef int i, k, rlen
        cdef double ri
        cdef int* cols
        cdef double* vals
        memset(out, 0, (self.base_n + self.m) * sizeof(double))
        for i in range(self.m):
            ri = rho[i]
            if fabs(ri) > 1e-15:
                out[self.base_n + i] = -ri
                rlen = self.row_len[i]
                cols = self.row_cols[i]
                vals = self.row_vals[i]
                for k in range(rlen):
                    out[cols[k]] += ri * vals[k]

    def compute_pivot_row(self, const double[::1] rho, double[::1] out=None):
        cdef int total = self.base_n + self.m
        if out is None:
            out_arr = np.empty(total, dtype=np.float64)
            out = out_arr
        else:
            out_arr = None
        if rho.shape[0] < self.m or out.shape[0] < total:
            raise ValueError("Buffer size mismatch in compute_pivot_row")
        if total > 0 and self.m > 0:
            self.compute_pivot_row_c(&rho[0], &out[0])
        elif total > 0:
            memset(&out[0], 0, total * sizeof(double))
        return out_arr if out_arr is not None else np.asarray(out)

    cdef void axpy_col_c(self, int j, double alpha, double* rhs) noexcept nogil:
        cdef int k, clen, row
        cdef int* r
        cdef double* v
        if alpha == 0.0:
            return
        if j < self.base_n:
            clen = self.col_len[j]
            r = self.col_rows[j]
            v = self.col_vals[j]
            for k in range(clen):
                rhs[r[k]] += alpha * v[k]
        else:
            row = j - self.base_n
            if 0 <= row < self.m:
                rhs[row] -= alpha

    def axpy_col(self, int j, double alpha, double[::1] rhs) -> None:
        if rhs.shape[0] < self.m:
            raise ValueError("rhs buffer smaller than num_rows")
        if self.m > 0:
            self.axpy_col_c(j, alpha, &rhs[0])
