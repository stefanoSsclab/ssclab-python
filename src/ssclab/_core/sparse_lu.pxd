# cython: language_level=3

from ssclab._core.sparse_matrix cimport SparseMatrix


cdef class SparseLU:
    cdef int m
    cdef int alloc_dim

    # Permutations
    cdef int* row_perm
    cdef int* col_perm
    cdef int* row_pos
    cdef int* col_pos

    # L factors
    cdef int** l_row_pos
    cdef double** l_val
    cdef int* l_len

    # U factors
    cdef double* u_diag
    cdef int** u_col_pos
    cdef double** u_val
    cdef int* u_len

    cdef int base_nnz

    # PFI eta updates
    cdef int max_etas
    cdef int eta_count
    cdef int eta_total_nnz
    cdef long long refactor_count
    cdef int* eta_pivot_row
    cdef double* eta_pivot_val
    cdef int** eta_idx
    cdef double** eta_val
    cdef int* eta_len

    cdef bint singular
    cdef int* singular_positions
    cdef int singular_count

    # Scratch workspace
    cdef int work_cap
    cdef double* dense_work
    cdef int* nz_list
    cdef unsigned char* in_nz

    cdef void _free_lu_entries(self) noexcept nogil
    cdef void _free_eta_entries(self) noexcept nogil
    cdef int _ensure_work_capacity(self, int dim) noexcept nogil
    cdef int _ensure_dim_capacity(self, int dim) noexcept nogil

    cdef int get_refactor_frequency_c(self) noexcept nogil
    cdef bint needs_refactor_c(self) noexcept nogil
    cdef void truncate_etas_c(self, int target_eta_count) noexcept nogil
    cdef bint factorize_c(self, SparseMatrix mat, const int* basis, int dim) noexcept nogil
    cdef int update_c(self, int pivot_row, const double* d, double pivot_val) noexcept nogil
    cdef void ftran_c(self, double* x) noexcept nogil
    cdef void btran_c(self, double* y) noexcept nogil
