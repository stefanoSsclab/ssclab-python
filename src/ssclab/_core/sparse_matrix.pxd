# cython: language_level=3

cdef class SparseMatrix:
    cdef public int base_n
    cdef public int base_m
    cdef int m
    cdef int row_capacity

    # Row storage (0 .. m-1)
    cdef int** row_cols
    cdef double** row_vals
    cdef int* row_len

    # Column storage for structural variables (0 .. base_n-1)
    cdef int** col_rows
    cdef double** col_vals
    cdef int* col_len
    cdef int* col_cap

    cdef int append_row_c(self, const int* cols, const double* vals, int length) noexcept nogil
    cdef void truncate_rows_c(self, int target_m) noexcept nogil
    cdef void extract_col_c(self, int j, double* out) noexcept nogil
    cdef double dot_col_c(self, int j, const double* y) noexcept nogil
    cdef void compute_pivot_row_c(self, const double* rho, double* out) noexcept nogil
    cdef void axpy_col_c(self, int j, double alpha, double* rhs) noexcept nogil
