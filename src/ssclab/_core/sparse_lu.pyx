# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Sparse LU factorization with singleton triangularization, Markowitz ordering,
threshold partial pivoting, and Product Form of the Inverse (PFI) eta updates.
"""

from libc.limits cimport LLONG_MAX
from libc.math cimport fabs
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memcpy, memset
import numpy as np

from ssclab._core.sparse_matrix cimport SparseMatrix


cdef double PIVOT_TOL = 1e-12
cdef double MARKOWITZ_TAU = 0.1
cdef double FALLBACK_TAU = 1e-4
cdef double DROP_TOL = 1e-14


cdef inline double _find_val_in_row(const int* cols, const double* vals, int length, int target_col) noexcept nogil:
    cdef int k
    for k in range(length):
        if cols[k] == target_col:
            return vals[k]
    return 0.0


cdef inline double _remove_col_from_row(int* cols, double* vals, int* row_len, int r, int target_col) noexcept nogil:
    cdef int length = row_len[r]
    cdef int k, last
    cdef double v
    for k in range(length):
        if cols[k] == target_col:
            v = vals[k]
            last = length - 1
            cols[k] = cols[last]
            vals[k] = vals[last]
            row_len[r] = last
            return v
    return 0.0


cdef inline void _remove_row_from_col(int* rows, int* col_len, int c, int target_row) noexcept nogil:
    cdef int length = col_len[c]
    cdef int k
    for k in range(length):
        if rows[k] == target_row:
            rows[k] = rows[length - 1]
            col_len[c] = length - 1
            return


cdef class SparseLU:
    """Sparse LU factorization + PFI eta updates for basis matrices."""

    def __cinit__(self):
        self.m = 0
        self.alloc_dim = 0
        self.row_perm = NULL
        self.col_perm = NULL
        self.row_pos = NULL
        self.col_pos = NULL
        self.l_row_pos = NULL
        self.l_val = NULL
        self.l_len = NULL
        self.u_diag = NULL
        self.u_col_pos = NULL
        self.u_val = NULL
        self.u_len = NULL
        self.base_nnz = 0

        self.max_etas = 80
        self.eta_count = 0
        self.eta_total_nnz = 0
        self.eta_pivot_row = <int*>calloc(self.max_etas, sizeof(int))
        self.eta_pivot_val = <double*>calloc(self.max_etas, sizeof(double))
        self.eta_idx = <int**>calloc(self.max_etas, sizeof(int*))
        self.eta_val = <double**>calloc(self.max_etas, sizeof(double*))
        self.eta_len = <int*>calloc(self.max_etas, sizeof(int))
        if (
            self.eta_pivot_row == NULL
            or self.eta_pivot_val == NULL
            or self.eta_idx == NULL
            or self.eta_val == NULL
            or self.eta_len == NULL
        ):
            raise MemoryError("Failed to allocate SparseLU eta buffers")

        self.singular = False
        self.singular_positions = NULL
        self.singular_count = 0

        self.work_cap = 0
        self.dense_work = NULL
        self.nz_list = NULL
        self.in_nz = NULL

    cdef void _free_lu_entries(self) noexcept nogil:
        cdef int k
        if self.alloc_dim > 0:
            if self.l_row_pos != NULL:
                for k in range(self.alloc_dim):
                    if self.l_row_pos[k] != NULL:
                        free(self.l_row_pos[k])
                        self.l_row_pos[k] = NULL
            if self.l_val != NULL:
                for k in range(self.alloc_dim):
                    if self.l_val[k] != NULL:
                        free(self.l_val[k])
                        self.l_val[k] = NULL
            if self.u_col_pos != NULL:
                for k in range(self.alloc_dim):
                    if self.u_col_pos[k] != NULL:
                        free(self.u_col_pos[k])
                        self.u_col_pos[k] = NULL
            if self.u_val != NULL:
                for k in range(self.alloc_dim):
                    if self.u_val[k] != NULL:
                        free(self.u_val[k])
                        self.u_val[k] = NULL

    cdef void _free_eta_entries(self) noexcept nogil:
        cdef int e
        for e in range(self.eta_count):
            if self.eta_idx[e] != NULL:
                free(self.eta_idx[e])
                self.eta_idx[e] = NULL
            if self.eta_val[e] != NULL:
                free(self.eta_val[e])
                self.eta_val[e] = NULL
            self.eta_len[e] = 0
        self.eta_count = 0
        self.eta_total_nnz = 0

    def __dealloc__(self):
        self._free_lu_entries()
        self._free_eta_entries()

        if self.row_perm != NULL:
            free(self.row_perm)
        if self.col_perm != NULL:
            free(self.col_perm)
        if self.row_pos != NULL:
            free(self.row_pos)
        if self.col_pos != NULL:
            free(self.col_pos)
        if self.l_row_pos != NULL:
            free(self.l_row_pos)
        if self.l_val != NULL:
            free(self.l_val)
        if self.l_len != NULL:
            free(self.l_len)
        if self.u_diag != NULL:
            free(self.u_diag)
        if self.u_col_pos != NULL:
            free(self.u_col_pos)
        if self.u_val != NULL:
            free(self.u_val)
        if self.u_len != NULL:
            free(self.u_len)
        if self.singular_positions != NULL:
            free(self.singular_positions)

        if self.eta_pivot_row != NULL:
            free(self.eta_pivot_row)
        if self.eta_pivot_val != NULL:
            free(self.eta_pivot_val)
        if self.eta_idx != NULL:
            free(self.eta_idx)
        if self.eta_val != NULL:
            free(self.eta_val)
        if self.eta_len != NULL:
            free(self.eta_len)

        if self.dense_work != NULL:
            free(self.dense_work)
        if self.nz_list != NULL:
            free(self.nz_list)
        if self.in_nz != NULL:
            free(self.in_nz)

    cdef int _ensure_work_capacity(self, int dim) noexcept nogil:
        if self.work_cap >= dim:
            return 0
        if self.dense_work != NULL:
            free(self.dense_work)
        if self.nz_list != NULL:
            free(self.nz_list)
        if self.in_nz != NULL:
            free(self.in_nz)
        self.dense_work = <double*>calloc(dim, sizeof(double))
        self.nz_list = <int*>malloc(dim * sizeof(int))
        self.in_nz = <unsigned char*>calloc(dim, sizeof(unsigned char))
        if self.dense_work == NULL or self.nz_list == NULL or self.in_nz == NULL:
            self.work_cap = 0
            return -1
        self.work_cap = dim
        return 0

    cdef int _ensure_dim_capacity(self, int dim) noexcept nogil:
        self._free_lu_entries()
        if self.alloc_dim >= dim:
            return 0
        if self.row_perm != NULL:
            free(self.row_perm)
        if self.col_perm != NULL:
            free(self.col_perm)
        if self.row_pos != NULL:
            free(self.row_pos)
        if self.col_pos != NULL:
            free(self.col_pos)
        if self.l_row_pos != NULL:
            free(self.l_row_pos)
        if self.l_val != NULL:
            free(self.l_val)
        if self.l_len != NULL:
            free(self.l_len)
        if self.u_diag != NULL:
            free(self.u_diag)
        if self.u_col_pos != NULL:
            free(self.u_col_pos)
        if self.u_val != NULL:
            free(self.u_val)
        if self.u_len != NULL:
            free(self.u_len)
        if self.singular_positions != NULL:
            free(self.singular_positions)

        self.row_perm = <int*>malloc(dim * sizeof(int))
        self.col_perm = <int*>malloc(dim * sizeof(int))
        self.row_pos = <int*>malloc(dim * sizeof(int))
        self.col_pos = <int*>malloc(dim * sizeof(int))
        self.l_row_pos = <int**>calloc(dim, sizeof(int*))
        self.l_val = <double**>calloc(dim, sizeof(double*))
        self.l_len = <int*>calloc(dim, sizeof(int))
        self.u_diag = <double*>malloc(dim * sizeof(double))
        self.u_col_pos = <int**>calloc(dim, sizeof(int*))
        self.u_val = <double**>calloc(dim, sizeof(double*))
        self.u_len = <int*>calloc(dim, sizeof(int))
        self.singular_positions = <int*>malloc(dim * sizeof(int))
        if (
            self.row_perm == NULL
            or self.col_perm == NULL
            or self.row_pos == NULL
            or self.col_pos == NULL
            or self.l_row_pos == NULL
            or self.l_val == NULL
            or self.l_len == NULL
            or self.u_diag == NULL
            or self.u_col_pos == NULL
            or self.u_val == NULL
            or self.u_len == NULL
            or self.singular_positions == NULL
        ):
            self.alloc_dim = 0
            return -1
        self.alloc_dim = dim
        return 0

    @property
    def is_singular(self) -> bool:
        return bool(self.singular)

    @property
    def singular_positions(self):
        out = np.empty(self.singular_count, dtype=np.int32)
        cdef int[::1] ov
        if self.singular_count > 0:
            ov = out
            memcpy(&ov[0], self.singular_positions, self.singular_count * sizeof(int))
        return out

    @property
    def eta_count(self) -> int:
        return self.eta_count

    cdef int get_refactor_frequency_c(self) noexcept nogil:
        cdef int third = self.m // 3
        cdef int inner = third if third > 35 else 35
        return inner if inner < 80 else 80

    cdef void truncate_etas_c(self, int target_eta_count) noexcept nogil:
        cdef int e
        if target_eta_count < 0 or target_eta_count >= self.eta_count:
            return
        for e in range(target_eta_count, self.eta_count):
            if self.eta_idx[e] != NULL:
                free(self.eta_idx[e])
                self.eta_idx[e] = NULL
            if self.eta_val[e] != NULL:
                free(self.eta_val[e])
                self.eta_val[e] = NULL
            self.eta_total_nnz -= self.eta_len[e]
            self.eta_len[e] = 0
        if self.eta_total_nnz < 0:
            self.eta_total_nnz = 0
        self.eta_count = target_eta_count

    def get_refactor_frequency(self) -> int:
        return self.get_refactor_frequency_c()

    cdef bint needs_refactor_c(self) noexcept nogil:
        cdef int base_ref
        if self.eta_count >= self.get_refactor_frequency_c():
            return True
        base_ref = self.m if self.m > self.base_nnz else self.base_nnz
        if self.eta_count >= 16 and self.eta_total_nnz > 2 * base_ref:
            return True
        return False

    def needs_refactor(self) -> bool:
        return bool(self.needs_refactor_c())

    cdef bint factorize_c(self, SparseMatrix mat, const int* basis, int dim) noexcept nogil:
        cdef int i, j, k, t, r, c, col_idx, length, rp, cp, rc, cc
        cdef int base_n = mat.base_n
        cdef int* c_rows
        cdef double* c_vals
        cdef double v, av, c_max, thresh, best_score_val, piv_val, a_rp, mult, upd
        cdef long long best_markowitz, c_deg, mk

        cdef int* row_cap = NULL
        cdef int** act_row_cols = NULL
        cdef double** act_row_vals = NULL
        cdef int* act_row_len = NULL
        cdef int* act_row_cap = NULL

        cdef int* col_cap = NULL
        cdef int** act_col_rows = NULL
        cdef int* act_col_len = NULL
        cdef int* act_col_cap = NULL

        cdef unsigned char* row_done = NULL
        cdef unsigned char* col_done = NULL
        cdef int* sing_queue = NULL
        cdef int sq_cap = dim * 4 if dim > 0 else 4
        cdef int sq_head = 0
        cdef int sq_tail = 0

        cdef int step, piv_row, piv_col, code, pass_idx, rem_step
        cdef bint is_singleton
        cdef int p_row_len, u_count, l_count, c_len_piv, r_len, nz_cnt, new_len, new_cap
        cdef int* p_cols
        cdef double* p_vals
        cdef int* u_tmp_cols = NULL
        cdef double* u_tmp_vals = NULL
        cdef int* l_tmp_rows = NULL
        cdef double* l_tmp_vals = NULL
        cdef int* r_cols
        cdef double* r_vals
        cdef int ll, ul
        cdef int* lr
        cdef int* uc
        cdef double tau

        self.m = dim
        self.refactor_count += 1
        self._free_eta_entries()
        self.singular = False
        self.singular_count = 0
        self.base_nnz = 0

        if dim == 0:
            return True

        if self._ensure_work_capacity(dim) != 0 or self._ensure_dim_capacity(dim) != 0:
            self.singular = True
            return False

        row_cap = <int*>calloc(dim, sizeof(int))
        act_row_cols = <int**>calloc(dim, sizeof(int*))
        act_row_vals = <double**>calloc(dim, sizeof(double*))
        act_row_len = <int*>calloc(dim, sizeof(int))
        act_row_cap = <int*>calloc(dim, sizeof(int))

        col_cap = <int*>calloc(dim, sizeof(int))
        act_col_rows = <int**>calloc(dim, sizeof(int*))
        act_col_len = <int*>calloc(dim, sizeof(int))
        act_col_cap = <int*>calloc(dim, sizeof(int))

        row_done = <unsigned char*>calloc(dim, sizeof(unsigned char))
        col_done = <unsigned char*>calloc(dim, sizeof(unsigned char))
        sing_queue = <int*>malloc(sq_cap * sizeof(int))

        u_tmp_cols = <int*>malloc(dim * sizeof(int))
        u_tmp_vals = <double*>malloc(dim * sizeof(double))
        l_tmp_rows = <int*>malloc(dim * sizeof(int))
        l_tmp_vals = <double*>malloc(dim * sizeof(double))

        try:
            if (
                row_cap == NULL or act_row_cols == NULL or act_row_vals == NULL
                or act_row_len == NULL or act_row_cap == NULL
                or col_cap == NULL or act_col_rows == NULL or act_col_len == NULL or act_col_cap == NULL
                or row_done == NULL or col_done == NULL or sing_queue == NULL
                or u_tmp_cols == NULL or u_tmp_vals == NULL or l_tmp_rows == NULL or l_tmp_vals == NULL
            ):
                self.singular = True
                return False

            # Count nonzeros per row and col
            for j in range(dim):
                col_idx = basis[j]
                if col_idx < base_n:
                    length = mat.col_len[col_idx]
                    col_cap[j] = length if length > 4 else 4
                    c_rows = mat.col_rows[col_idx]
                    for t in range(length):
                        r = c_rows[t]
                        if r < dim:
                            row_cap[r] += 1
                else:
                    r = col_idx - base_n
                    col_cap[j] = 4
                    if 0 <= r < dim:
                        row_cap[r] += 1

            for i in range(dim):
                rc = row_cap[i] + 2
                if rc < 4:
                    rc = 4
                cc = col_cap[i] + 2
                if cc < 4:
                    cc = 4
                act_row_cap[i] = rc
                act_col_cap[i] = cc
                act_row_cols[i] = <int*>malloc(rc * sizeof(int))
                act_row_vals[i] = <double*>malloc(rc * sizeof(double))
                act_col_rows[i] = <int*>malloc(cc * sizeof(int))
                if act_row_cols[i] == NULL or act_row_vals[i] == NULL or act_col_rows[i] == NULL:
                    self.singular = True
                    return False

            # Populate active submatrix
            for j in range(dim):
                col_idx = basis[j]
                if col_idx < base_n:
                    length = mat.col_len[col_idx]
                    c_rows = mat.col_rows[col_idx]
                    c_vals = mat.col_vals[col_idx]
                    for t in range(length):
                        r = c_rows[t]
                        v = c_vals[t]
                        if r < dim and fabs(v) > DROP_TOL:
                            rp = act_row_len[r]
                            if rp >= act_row_cap[r]:
                                new_cap = act_row_cap[r] * 2
                                act_row_cols[r] = <int*>realloc(act_row_cols[r], new_cap * sizeof(int))
                                act_row_vals[r] = <double*>realloc(act_row_vals[r], new_cap * sizeof(double))
                                act_row_cap[r] = new_cap
                            act_row_cols[r][rp] = j
                            act_row_vals[r][rp] = v
                            act_row_len[r] = rp + 1

                            cp = act_col_len[j]
                            if cp >= act_col_cap[j]:
                                new_cap = act_col_cap[j] * 2
                                act_col_rows[j] = <int*>realloc(act_col_rows[j], new_cap * sizeof(int))
                                act_col_cap[j] = new_cap
                            act_col_rows[j][cp] = r
                            act_col_len[j] = cp + 1
                else:
                    r = col_idx - base_n
                    if 0 <= r < dim:
                        rp = act_row_len[r]
                        if rp >= act_row_cap[r]:
                            new_cap = act_row_cap[r] * 2
                            act_row_cols[r] = <int*>realloc(act_row_cols[r], new_cap * sizeof(int))
                            act_row_vals[r] = <double*>realloc(act_row_vals[r], new_cap * sizeof(double))
                            act_row_cap[r] = new_cap
                        act_row_cols[r][rp] = j
                        act_row_vals[r][rp] = -1.0
                        act_row_len[r] = rp + 1

                        cp = act_col_len[j]
                        if cp >= act_col_cap[j]:
                            new_cap = act_col_cap[j] * 2
                            act_col_rows[j] = <int*>realloc(act_col_rows[j], new_cap * sizeof(int))
                            act_col_cap[j] = new_cap
                        act_col_rows[j][cp] = r
                        act_col_len[j] = cp + 1

            for i in range(dim):
                self.row_pos[i] = -1
                self.col_pos[i] = -1
                if act_col_len[i] == 1 and sq_tail < sq_cap:
                    sing_queue[sq_tail] = i
                    sq_tail += 1
                if act_row_len[i] == 1 and sq_tail < sq_cap:
                    sing_queue[sq_tail] = -(i + 1)
                    sq_tail += 1

            step = 0
            while step < dim:
                piv_row = -1
                piv_col = -1
                piv_val = 0.0
                is_singleton = False

                # Phase A: Singleton peeling
                while sq_head < sq_tail:
                    code = sing_queue[sq_head]
                    sq_head += 1
                    if code >= 0:
                        j = code
                        if col_done[j] or act_col_len[j] != 1:
                            continue
                        r = act_col_rows[j][0]
                        if row_done[r]:
                            continue
                        v = _find_val_in_row(act_row_cols[r], act_row_vals[r], act_row_len[r], j)
                        if fabs(v) >= PIVOT_TOL:
                            piv_row = r
                            piv_col = j
                            piv_val = v
                            is_singleton = True
                            break
                    else:
                        r = -(code + 1)
                        if row_done[r] or act_row_len[r] != 1:
                            continue
                        j = act_row_cols[r][0]
                        v = act_row_vals[r][0]
                        if (not col_done[j]) and fabs(v) >= PIVOT_TOL:
                            piv_row = r
                            piv_col = j
                            piv_val = v
                            is_singleton = True
                            break

                # Phase B: Markowitz selection
                if not is_singleton:
                    best_markowitz = LLONG_MAX
                    best_score_val = 0.0
                    for pass_idx in range(2):
                        if piv_row >= 0:
                            break
                        tau = MARKOWITZ_TAU if pass_idx == 0 else FALLBACK_TAU
                        for j in range(dim):
                            if col_done[j] or act_col_len[j] == 0:
                                continue
                            c_max = 0.0
                            c_rows = act_col_rows[j]
                            length = act_col_len[j]
                            for t in range(length):
                                r = c_rows[t]
                                av = fabs(_find_val_in_row(act_row_cols[r], act_row_vals[r], act_row_len[r], j))
                                if av > c_max:
                                    c_max = av
                            if c_max < PIVOT_TOL:
                                continue
                            thresh = tau * c_max
                            if thresh < PIVOT_TOL:
                                thresh = PIVOT_TOL
                            c_deg = <long long>(length - 1)
                            for t in range(length):
                                r = c_rows[t]
                                v = _find_val_in_row(act_row_cols[r], act_row_vals[r], act_row_len[r], j)
                                av = fabs(v)
                                if av >= thresh:
                                    mk = c_deg * (<long long>(act_row_len[r] - 1))
                                    if mk < best_markowitz or (mk == best_markowitz and av > best_score_val):
                                        best_markowitz = mk
                                        best_score_val = av
                                        piv_row = r
                                        piv_col = j
                                        piv_val = v
                            if best_markowitz == 0:
                                break

                if piv_row < 0:
                    # Singular remaining submatrix
                    self.singular = True
                    for j in range(dim):
                        if not col_done[j]:
                            self.singular_positions[self.singular_count] = j
                            self.singular_count += 1
                    rem_step = step
                    for i in range(dim):
                        if not row_done[i]:
                            self.row_perm[rem_step] = i
                            self.row_pos[i] = rem_step
                            rem_step += 1
                    rem_step = step
                    for j in range(dim):
                        if not col_done[j]:
                            self.col_perm[rem_step] = j
                            self.col_pos[j] = rem_step
                            self.u_diag[rem_step] = 1.0
                            self.l_len[rem_step] = 0
                            self.u_len[rem_step] = 0
                            rem_step += 1
                    return False

                # Record pivot
                self.row_perm[step] = piv_row
                self.col_perm[step] = piv_col
                self.row_pos[piv_row] = step
                self.col_pos[piv_col] = step
                row_done[piv_row] = 1
                col_done[piv_col] = 1
                self.u_diag[step] = piv_val

                # Extract pivot row into U[step] and update column lists
                p_row_len = act_row_len[piv_row]
                p_cols = act_row_cols[piv_row]
                p_vals = act_row_vals[piv_row]
                u_count = 0
                for k in range(p_row_len):
                    c = p_cols[k]
                    v = p_vals[k]
                    if c != piv_col and fabs(v) > DROP_TOL:
                        u_tmp_cols[u_count] = c
                        u_tmp_vals[u_count] = v
                        u_count += 1
                    if c != piv_col:
                        _remove_row_from_col(act_col_rows[c], act_col_len, c, piv_row)
                        if (not col_done[c]) and act_col_len[c] == 1 and sq_tail < sq_cap:
                            sing_queue[sq_tail] = c
                            sq_tail += 1

                self.u_len[step] = u_count
                if u_count > 0:
                    self.u_col_pos[step] = <int*>malloc(u_count * sizeof(int))
                    self.u_val[step] = <double*>malloc(u_count * sizeof(double))
                    memcpy(self.u_col_pos[step], u_tmp_cols, u_count * sizeof(int))
                    memcpy(self.u_val[step], u_tmp_vals, u_count * sizeof(double))
                else:
                    self.u_col_pos[step] = NULL
                    self.u_val[step] = NULL
                self.base_nnz += 1 + u_count

                # Eliminate piv_col from remaining rows
                c_len_piv = act_col_len[piv_col]
                c_rows = act_col_rows[piv_col]
                l_count = 0
                for t in range(c_len_piv):
                    r = c_rows[t]
                    if r == piv_row or row_done[r]:
                        continue
                    a_rp = _remove_col_from_row(act_row_cols[r], act_row_vals[r], act_row_len, r, piv_col)
                    mult = a_rp / piv_val
                    if fabs(mult) <= DROP_TOL:
                        if act_row_len[r] == 1 and sq_tail < sq_cap:
                            sing_queue[sq_tail] = -(r + 1)
                            sq_tail += 1
                        continue
                    l_tmp_rows[l_count] = r
                    l_tmp_vals[l_count] = mult
                    l_count += 1

                    if u_count > 0:
                        r_len = act_row_len[r]
                        r_cols = act_row_cols[r]
                        r_vals = act_row_vals[r]
                        nz_cnt = 0
                        for k in range(r_len):
                            c = r_cols[k]
                            self.dense_work[c] = r_vals[k]
                            self.nz_list[nz_cnt] = c
                            nz_cnt += 1
                            self.in_nz[c] = 1
                        for k in range(u_count):
                            c = u_tmp_cols[k]
                            upd = -mult * u_tmp_vals[k]
                            if not self.in_nz[c]:
                                self.dense_work[c] = upd
                                self.nz_list[nz_cnt] = c
                                nz_cnt += 1
                                self.in_nz[c] = 1
                                cp = act_col_len[c]
                                if cp >= act_col_cap[c]:
                                    new_cap = act_col_cap[c] * 2
                                    act_col_rows[c] = <int*>realloc(act_col_rows[c], new_cap * sizeof(int))
                                    act_col_cap[c] = new_cap
                                act_col_rows[c][cp] = r
                                act_col_len[c] = cp + 1
                            else:
                                self.dense_work[c] += upd

                        if nz_cnt > act_row_cap[r]:
                            new_cap = nz_cnt + 4
                            if act_row_cap[r] * 2 > new_cap:
                                new_cap = act_row_cap[r] * 2
                            free(act_row_cols[r])
                            free(act_row_vals[r])
                            act_row_cols[r] = <int*>malloc(new_cap * sizeof(int))
                            act_row_vals[r] = <double*>malloc(new_cap * sizeof(double))
                            act_row_cap[r] = new_cap

                        new_len = 0
                        for k in range(nz_cnt):
                            c = self.nz_list[k]
                            v = self.dense_work[c]
                            self.dense_work[c] = 0.0
                            self.in_nz[c] = 0
                            if fabs(v) > DROP_TOL:
                                act_row_cols[r][new_len] = c
                                act_row_vals[r][new_len] = v
                                new_len += 1
                            else:
                                _remove_row_from_col(act_col_rows[c], act_col_len, c, r)
                                if (not col_done[c]) and act_col_len[c] == 1 and sq_tail < sq_cap:
                                    sing_queue[sq_tail] = c
                                    sq_tail += 1
                        act_row_len[r] = new_len

                    if act_row_len[r] == 1 and sq_tail < sq_cap:
                        sing_queue[sq_tail] = -(r + 1)
                        sq_tail += 1

                self.l_len[step] = l_count
                if l_count > 0:
                    self.l_row_pos[step] = <int*>malloc(l_count * sizeof(int))
                    self.l_val[step] = <double*>malloc(l_count * sizeof(double))
                    memcpy(self.l_row_pos[step], l_tmp_rows, l_count * sizeof(int))
                    memcpy(self.l_val[step], l_tmp_vals, l_count * sizeof(double))
                else:
                    self.l_row_pos[step] = NULL
                    self.l_val[step] = NULL
                self.base_nnz += l_count

                free(act_row_cols[piv_row])
                act_row_cols[piv_row] = NULL
                free(act_row_vals[piv_row])
                act_row_vals[piv_row] = NULL
                free(act_col_rows[piv_col])
                act_col_rows[piv_col] = NULL
                step += 1

            # Remap L row indices -> step positions, U col indices -> step positions
            for k in range(dim):
                ll = self.l_len[k]
                if ll > 0:
                    lr = self.l_row_pos[k]
                    for t in range(ll):
                        lr[t] = self.row_pos[lr[t]]
                ul = self.u_len[k]
                if ul > 0:
                    uc = self.u_col_pos[k]
                    for t in range(ul):
                        uc[t] = self.col_pos[uc[t]]

            return True
        finally:
            if act_row_cols != NULL:
                for i in range(dim):
                    if act_row_cols[i] != NULL:
                        free(act_row_cols[i])
                free(act_row_cols)
            if act_row_vals != NULL:
                for i in range(dim):
                    if act_row_vals[i] != NULL:
                        free(act_row_vals[i])
                free(act_row_vals)
            if act_col_rows != NULL:
                for i in range(dim):
                    if act_col_rows[i] != NULL:
                        free(act_col_rows[i])
                free(act_col_rows)
            if row_cap != NULL:
                free(row_cap)
            if act_row_len != NULL:
                free(act_row_len)
            if act_row_cap != NULL:
                free(act_row_cap)
            if col_cap != NULL:
                free(col_cap)
            if act_col_len != NULL:
                free(act_col_len)
            if act_col_cap != NULL:
                free(act_col_cap)
            if row_done != NULL:
                free(row_done)
            if col_done != NULL:
                free(col_done)
            if sing_queue != NULL:
                free(sing_queue)
            if u_tmp_cols != NULL:
                free(u_tmp_cols)
            if u_tmp_vals != NULL:
                free(u_tmp_vals)
            if l_tmp_rows != NULL:
                free(l_tmp_rows)
            if l_tmp_vals != NULL:
                free(l_tmp_vals)

    def factorize(self, SparseMatrix mat, basis, int dim=-1) -> bool:
        cdef int[::1] basis_arr = np.ascontiguousarray(basis, dtype=np.int32)
        if dim < 0:
            dim = <int>basis_arr.shape[0]
        if dim > <int>basis_arr.shape[0]:
            raise ValueError("dim exceeds basis array length")
        cdef bint ok
        if dim == 0:
            ok = self.factorize_c(mat, NULL, 0)
        else:
            with nogil:
                ok = self.factorize_c(mat, &basis_arr[0], dim)
        return bool(ok)

    cdef int update_c(self, int pivot_row, const double* d, double pivot_val) noexcept nogil:
        cdef int new_max, i, cnt, p
        cdef int* idx = NULL
        cdef double* val = NULL
        cdef int* new_pr
        cdef double* new_pv
        cdef int** new_ei
        cdef double** new_ev
        cdef int* new_el

        if self.eta_count >= self.max_etas:
            new_max = self.max_etas * 2
            new_pr = <int*>realloc(self.eta_pivot_row, new_max * sizeof(int))
            if new_pr != NULL:
                self.eta_pivot_row = new_pr
            new_pv = <double*>realloc(self.eta_pivot_val, new_max * sizeof(double))
            if new_pv != NULL:
                self.eta_pivot_val = new_pv
            new_ei = <int**>realloc(self.eta_idx, new_max * sizeof(int*))
            if new_ei != NULL:
                self.eta_idx = new_ei
            new_ev = <double**>realloc(self.eta_val, new_max * sizeof(double*))
            if new_ev != NULL:
                self.eta_val = new_ev
            new_el = <int*>realloc(self.eta_len, new_max * sizeof(int))
            if new_el != NULL:
                self.eta_len = new_el
            if new_pr == NULL or new_pv == NULL or new_ei == NULL or new_ev == NULL or new_el == NULL:
                return -1
            for i in range(self.max_etas, new_max):
                self.eta_idx[i] = NULL
                self.eta_val[i] = NULL
                self.eta_len[i] = 0
            self.max_etas = new_max

        cnt = 0
        for i in range(self.m):
            if i != pivot_row and fabs(d[i]) > 1e-15:
                cnt += 1

        if cnt > 0:
            idx = <int*>malloc(cnt * sizeof(int))
            val = <double*>malloc(cnt * sizeof(double))
            if idx == NULL or val == NULL:
                if idx != NULL:
                    free(idx)
                if val != NULL:
                    free(val)
                return -1
            p = 0
            for i in range(self.m):
                if i != pivot_row and fabs(d[i]) > 1e-15:
                    idx[p] = i
                    val[p] = d[i]
                    p += 1

        self.eta_pivot_row[self.eta_count] = pivot_row
        self.eta_pivot_val[self.eta_count] = pivot_val
        self.eta_idx[self.eta_count] = idx
        self.eta_val[self.eta_count] = val
        self.eta_len[self.eta_count] = cnt
        self.eta_count += 1
        self.eta_total_nnz += cnt + 1
        return 0

    def update(self, int pivot_row, const double[::1] d, double pivot_val) -> None:
        if d.shape[0] < self.m:
            raise ValueError("Vector d smaller than basis dimension")
        cdef int rc = 0
        if self.m > 0:
            with nogil:
                rc = self.update_c(pivot_row, &d[0], pivot_val)
        if rc != 0:
            raise MemoryError("Failed to record PFI eta update")

    cdef void ftran_c(self, double* x) noexcept nogil:
        cdef int k, t, e, ll, ul, p_row, elen
        cdef double zk, total, xp
        cdef int* lr
        cdef double* lv
        cdef int* uc
        cdef double* uv
        cdef int* idx
        cdef double* val

        if self.m == 0:
            return
        if self._ensure_work_capacity(self.m) != 0:
            return

        # 1. Apply P: w[k] = x[row_perm[k]]
        for k in range(self.m):
            self.dense_work[k] = x[self.row_perm[k]]

        # 2. Forward solve L z = w
        for k in range(self.m):
            zk = self.dense_work[k]
            if zk != 0.0:
                ll = self.l_len[k]
                if ll > 0:
                    lr = self.l_row_pos[k]
                    lv = self.l_val[k]
                    for t in range(ll):
                        self.dense_work[lr[t]] -= lv[t] * zk

        # 3. Backward solve U v = z
        for k in range(self.m - 1, -1, -1):
            total = self.dense_work[k]
            ul = self.u_len[k]
            if ul > 0:
                uc = self.u_col_pos[k]
                uv = self.u_val[k]
                for t in range(ul):
                    total -= uv[t] * self.dense_work[uc[t]]
            self.dense_work[k] = total / self.u_diag[k]

        # 4. Apply Q: x[col_perm[k]] = dense_work[k]
        for k in range(self.m):
            x[self.col_perm[k]] = self.dense_work[k]
            self.dense_work[k] = 0.0

        # 5. Apply PFI eta updates forward
        for e in range(self.eta_count):
            p_row = self.eta_pivot_row[e]
            xp = x[p_row] / self.eta_pivot_val[e]
            x[p_row] = xp
            if xp != 0.0:
                elen = self.eta_len[e]
                if elen > 0:
                    idx = self.eta_idx[e]
                    val = self.eta_val[e]
                    for t in range(elen):
                        x[idx[t]] -= val[t] * xp

    def ftran(self, double[::1] x) -> None:
        if x.shape[0] < self.m:
            raise ValueError("Vector x smaller than basis dimension")
        if self.m > 0:
            with nogil:
                self.ftran_c(&x[0])

    cdef void btran_c(self, double* y) noexcept nogil:
        cdef int k, t, e, ll, ul, p_row, elen
        cdef double zk, total
        cdef int* lr
        cdef double* lv
        cdef int* uc
        cdef double* uv
        cdef int* idx
        cdef double* val

        if self.m == 0:
            return
        if self._ensure_work_capacity(self.m) != 0:
            return

        # 1. Apply PFI eta transposes backward
        for e in range(self.eta_count - 1, -1, -1):
            p_row = self.eta_pivot_row[e]
            total = y[p_row]
            elen = self.eta_len[e]
            if elen > 0:
                idx = self.eta_idx[e]
                val = self.eta_val[e]
                for t in range(elen):
                    total -= val[t] * y[idx[t]]
            y[p_row] = total / self.eta_pivot_val[e]

        # 2. Apply Q^T: v[k] = y[col_perm[k]]
        for k in range(self.m):
            self.dense_work[k] = y[self.col_perm[k]]

        # 3. Forward solve U^T z = v
        for k in range(self.m):
            zk = self.dense_work[k] / self.u_diag[k]
            self.dense_work[k] = zk
            if zk != 0.0:
                ul = self.u_len[k]
                if ul > 0:
                    uc = self.u_col_pos[k]
                    uv = self.u_val[k]
                    for t in range(ul):
                        self.dense_work[uc[t]] -= uv[t] * zk

        # 4. Backward solve L^T u = z
        for k in range(self.m - 1, -1, -1):
            total = self.dense_work[k]
            ll = self.l_len[k]
            if ll > 0:
                lr = self.l_row_pos[k]
                lv = self.l_val[k]
                for t in range(ll):
                    total -= lv[t] * self.dense_work[lr[t]]
            self.dense_work[k] = total

        # 5. Apply P^T: y[row_perm[k]] = dense_work[k]
        for k in range(self.m):
            y[self.row_perm[k]] = self.dense_work[k]
            self.dense_work[k] = 0.0

    def btran(self, double[::1] y) -> None:
        if y.shape[0] < self.m:
            raise ValueError("Vector y smaller than basis dimension")
        if self.m > 0:
            with nogil:
                self.btran_c(&y[0])
