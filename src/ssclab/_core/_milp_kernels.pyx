# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""High-performance Cython nogil kernels for MILP hot paths:
- Feasibility verification (bounds, semicontinuous, integrality, CSR row activities)
- Integer snapping and presolve solution unmapping
- Variable lock computation and nearest / lock-guided rounding heuristics
- Branching candidate collection and pseudo-cost scoring
- Fixed-integer polishing bound construction
"""

from libc.limits cimport INT_MAX
from libc.math cimport fabs, floor, ceil, rint, isnan, isinf, isfinite
from libc.stdlib cimport calloc, malloc, free
from libc.string cimport memcpy, memset
import numpy as np
cimport numpy as cnp

cdef int VAR_CONTINUOUS = 0
cdef int VAR_INTEGER = 1
cdef int VAR_BINARY = 2


cdef inline double _clamp_c(double val, double lo, double hi) noexcept nogil:
    if not isinf(lo) and val < lo:
        return lo
    if not isinf(hi) and val > hi:
        return hi
    return val


cdef inline void _snap_integers_c(
    double* x,
    const signed char* var_type,
    const unsigned char* is_semicont,
    int num_vars,
) noexcept nogil:
    cdef int j
    cdef double v
    for j in range(num_vars):
        if var_type[j] != VAR_CONTINUOUS:
            v = rint(x[j])
            x[j] = 0.0 if v == 0.0 else v
        if is_semicont[j] != 0 and fabs(x[j]) <= 1e-12:
            x[j] = 0.0


cdef inline void _unmap_solution_c(
    const double* presolved_x,
    const int* orig_to_presolved,
    const double* orig_fixed_values,
    double* orig_x,
    int orig_num_vars,
) noexcept nogil:
    cdef int j, pj
    for j in range(orig_num_vars):
        pj = orig_to_presolved[j]
        if pj >= 0 and presolved_x != NULL:
            orig_x[j] = presolved_x[pj]
        else:
            orig_x[j] = orig_fixed_values[j]


cdef inline bint _verify_feasibility_c(
    const double* x,
    int num_vars,
    int num_rows,
    const double* lb,
    const double* ub,
    const signed char* var_type,
    const unsigned char* is_semicont,
    const double* semi_lower,
    const double* semi_upper,
    const int* csr_row_ptr,
    const int* csr_col_idx,
    const double* csr_val,
    const double* row_lhs,
    const double* row_rhs,
    double p_tol,
    double i_tol,
) noexcept nogil:
    cdef int j, i, k, start, end
    cdef signed char vt
    cdef double v, act, lhs_i, rhs_i, s_lhs, s_rhs, scale, tol
    cdef bint at_zero, in_interval

    for j in range(num_vars):
        v = x[j]
        if isnan(v) or isinf(v):
            return False
        if is_semicont[j] != 0:
            at_zero = fabs(v) <= p_tol
            in_interval = (v >= semi_lower[j] - p_tol) and (v <= semi_upper[j] + p_tol)
            if not at_zero and not in_interval:
                return False
        else:
            if v < lb[j] - p_tol or v > ub[j] + p_tol:
                return False
        vt = var_type[j]
        if vt == VAR_BINARY:
            if fabs(v) > i_tol and fabs(v - 1.0) > i_tol:
                return False
        elif vt == VAR_INTEGER:
            if fabs(v - rint(v)) > i_tol:
                return False

    for i in range(num_rows):
        start = csr_row_ptr[i]
        end = csr_row_ptr[i + 1]
        act = 0.0
        for k in range(start, end):
            act += csr_val[k] * x[csr_col_idx[k]]
        lhs_i = row_lhs[i]
        rhs_i = row_rhs[i]
        s_lhs = fabs(lhs_i) if fabs(lhs_i) < 1e300 else 0.0
        s_rhs = fabs(rhs_i) if fabs(rhs_i) < 1e300 else 0.0
        scale = 1.0
        if s_lhs > scale:
            scale = s_lhs
        if s_rhs > scale:
            scale = s_rhs
        tol = p_tol * scale
        if not isinf(lhs_i) and act < lhs_i - tol:
            return False
        if not isinf(rhs_i) and act > rhs_i + tol:
            return False

    return True


def snap_integers_fast(
    double[::1] x,
    signed char[::1] var_type,
    unsigned char[::1] is_semicont,
    int num_vars,
) -> None:
    if num_vars <= 0:
        return
    with nogil:
        _snap_integers_c(&x[0], &var_type[0], &is_semicont[0], num_vars)


def unmap_solution_fast(
    double[::1] presolved_x,
    int[::1] orig_to_presolved,
    double[::1] orig_fixed_values,
    int orig_num_vars,
):
    cdef cnp.ndarray[cnp.float64_t, ndim=1] orig_x = np.empty(orig_num_vars, dtype=np.float64)
    if orig_num_vars <= 0:
        return orig_x
    cdef double* p_ptr = &presolved_x[0] if presolved_x is not None and presolved_x.shape[0] > 0 else NULL
    cdef double[::1] orig_view = orig_x
    with nogil:
        _unmap_solution_c(p_ptr, &orig_to_presolved[0], &orig_fixed_values[0], &orig_view[0], orig_num_vars)
    return orig_x


def verify_feasibility_fast(
    double[::1] x,
    int num_vars,
    int num_rows,
    double[::1] lb,
    double[::1] ub,
    signed char[::1] var_type,
    unsigned char[::1] is_semicont,
    double[::1] semi_lower,
    double[::1] semi_upper,
    int[::1] csr_row_ptr,
    int[::1] csr_col_idx,
    double[::1] csr_val,
    double[::1] row_lhs,
    double[::1] row_rhs,
    double p_tol,
    double i_tol,
) -> bool:
    cdef bint ok
    cdef const double* x_ptr = &x[0] if num_vars > 0 else NULL
    cdef const double* lb_ptr = &lb[0] if num_vars > 0 else NULL
    cdef const double* ub_ptr = &ub[0] if num_vars > 0 else NULL
    cdef const signed char* vt_ptr = &var_type[0] if num_vars > 0 else NULL
    cdef const unsigned char* sc_ptr = &is_semicont[0] if num_vars > 0 else NULL
    cdef const double* sl_ptr = &semi_lower[0] if num_vars > 0 else NULL
    cdef const double* su_ptr = &semi_upper[0] if num_vars > 0 else NULL
    cdef const int* rp_ptr = &csr_row_ptr[0]
    cdef const int* ci_ptr = &csr_col_idx[0] if csr_col_idx.shape[0] > 0 else NULL
    cdef const double* cv_ptr = &csr_val[0] if csr_val.shape[0] > 0 else NULL
    cdef const double* lhs_ptr = &row_lhs[0] if num_rows > 0 else NULL
    cdef const double* rhs_ptr = &row_rhs[0] if num_rows > 0 else NULL

    with nogil:
        ok = _verify_feasibility_c(
            x_ptr, num_vars, num_rows,
            lb_ptr, ub_ptr, vt_ptr, sc_ptr, sl_ptr, su_ptr,
            rp_ptr, ci_ptr, cv_ptr, lhs_ptr, rhs_ptr,
            p_tol, i_tol,
        )
    return ok


cdef bint is_discrete_feasible_c(
    const double* x,
    const signed char* var_type,
    const unsigned char* is_semicont,
    const double* semi_lower,
    int num_vars,
    double p_tol,
    double i_tol,
) noexcept nogil:
    cdef int j
    cdef double v
    cdef signed char vt
    for j in range(num_vars):
        v = x[j]
        vt = var_type[j]
        if vt == VAR_BINARY:
            if fabs(v) > i_tol and fabs(v - 1.0) > i_tol:
                return False
        elif vt == VAR_INTEGER:
            if fabs(v - rint(v)) > i_tol:
                return False
        if is_semicont[j] != 0:
            if v > p_tol and v < semi_lower[j] - p_tol:
                return False
    return True


def is_discrete_feasible_fast(
    double[::1] x,
    signed char[::1] var_type,
    unsigned char[::1] is_semicont,
    double[::1] semi_lower,
    int num_vars,
    double p_tol,
    double i_tol,
) -> bool:
    cdef bint ok
    if num_vars <= 0:
        return True
    with nogil:
        ok = is_discrete_feasible_c(&x[0], &var_type[0], &is_semicont[0], &semi_lower[0], num_vars, p_tol, i_tol)
    return ok


def compute_locks_fast(
    int num_vars,
    int num_rows,
    int[::1] csr_row_ptr,
    int[::1] csr_col_idx,
    double[::1] csr_val,
    double[::1] row_lhs,
    double[::1] row_rhs,
):
    cdef cnp.ndarray[cnp.int32_t, ndim=1] up_locks = np.zeros(num_vars, dtype=np.int32)
    cdef cnp.ndarray[cnp.int32_t, ndim=1] down_locks = np.zeros(num_vars, dtype=np.int32)
    if num_vars <= 0 or num_rows <= 0 or csr_col_idx.shape[0] == 0:
        return up_locks, down_locks

    cdef int[::1] up_v = up_locks
    cdef int[::1] dn_v = down_locks
    cdef int i, k, start, end, j
    cdef double a
    cdef bint has_l, has_r

    with nogil:
        for i in range(num_rows):
            has_l = not isinf(row_lhs[i])
            has_r = not isinf(row_rhs[i])
            start = csr_row_ptr[i]
            end = csr_row_ptr[i + 1]
            for k in range(start, end):
                j = csr_col_idx[k]
                a = csr_val[k]
                if has_r:
                    if a > 0.0:
                        up_v[j] += 1
                    elif a < 0.0:
                        dn_v[j] += 1
                if has_l:
                    if a > 0.0:
                        dn_v[j] += 1
                    elif a < 0.0:
                        up_v[j] += 1

    return up_locks, down_locks


cdef int try_rounding_c(
    const double* x_lp,
    int p_num_vars,
    const signed char* p_var_type,
    const unsigned char* p_is_semicont,
    const double* p_semi_lower,
    const double* node_lb,
    const double* node_ub,
    const int* up_locks,
    const int* down_locks,
    const int* orig_to_presolved,
    const double* orig_fixed_values,
    int o_num_vars,
    int o_num_rows,
    const double* o_lb,
    const double* o_ub,
    const signed char* o_var_type,
    const unsigned char* o_is_semicont,
    const double* o_semi_lower,
    const double* o_semi_upper,
    const int* o_csr_row_ptr,
    const int* o_csr_col_idx,
    const double* o_csr_val,
    const double* o_row_lhs,
    const double* o_row_rhs,
    double primal_tol,
    double feas_check_tol,
    double int_tol,
    double* cand_buf,
    double* orig_out,
) noexcept nogil:
    cdef int j
    cdef double val, rv, sl
    cdef bint ok
    if p_num_vars <= 0 or o_num_vars <= 0:
        return 0

    # Strategy 1: nearest integer rounding
    for j in range(p_num_vars):
        val = x_lp[j]
        if p_var_type[j] != VAR_CONTINUOUS:
            val = _clamp_c(rint(val), node_lb[j], node_ub[j])
        if p_is_semicont[j] != 0:
            sl = p_semi_lower[j]
            if val < sl - primal_tol:
                val = sl if val >= 0.5 * sl else 0.0
        cand_buf[j] = val

    _unmap_solution_c(cand_buf, orig_to_presolved, orig_fixed_values, orig_out, o_num_vars)
    _snap_integers_c(orig_out, o_var_type, o_is_semicont, o_num_vars)
    ok = _verify_feasibility_c(
        orig_out, o_num_vars, o_num_rows,
        o_lb, o_ub, o_var_type, o_is_semicont,
        o_semi_lower, o_semi_upper,
        o_csr_row_ptr, o_csr_col_idx, o_csr_val, o_row_lhs, o_row_rhs,
        feas_check_tol, int_tol,
    )
    if ok:
        return 1

    # Strategy 2: lock-guided rounding
    for j in range(p_num_vars):
        val = x_lp[j]
        if p_var_type[j] != VAR_CONTINUOUS:
            rv = rint(val)
            if fabs(val - rv) <= int_tol:
                val = rv
            elif up_locks[j] < down_locks[j]:
                val = _clamp_c(ceil(val), node_lb[j], node_ub[j])
            elif down_locks[j] < up_locks[j]:
                val = _clamp_c(floor(val), node_lb[j], node_ub[j])
            else:
                val = _clamp_c(rv, node_lb[j], node_ub[j])
        cand_buf[j] = val

    _unmap_solution_c(cand_buf, orig_to_presolved, orig_fixed_values, orig_out, o_num_vars)
    _snap_integers_c(orig_out, o_var_type, o_is_semicont, o_num_vars)
    ok = _verify_feasibility_c(
        orig_out, o_num_vars, o_num_rows,
        o_lb, o_ub, o_var_type, o_is_semicont,
        o_semi_lower, o_semi_upper,
        o_csr_row_ptr, o_csr_col_idx, o_csr_val, o_row_lhs, o_row_rhs,
        feas_check_tol, int_tol,
    )
    if ok:
        return 2
    return 0


def try_rounding_fast(
    double[::1] x_lp,
    int p_num_vars,
    signed char[::1] p_var_type,
    unsigned char[::1] p_is_semicont,
    double[::1] p_semi_lower,
    double[::1] node_lb,
    double[::1] node_ub,
    int[::1] up_locks,
    int[::1] down_locks,
    int[::1] orig_to_presolved,
    double[::1] orig_fixed_values,
    int o_num_vars,
    int o_num_rows,
    double[::1] o_lb,
    double[::1] o_ub,
    signed char[::1] o_var_type,
    unsigned char[::1] o_is_semicont,
    double[::1] o_semi_lower,
    double[::1] o_semi_upper,
    int[::1] o_csr_row_ptr,
    int[::1] o_csr_col_idx,
    double[::1] o_csr_val,
    double[::1] o_row_lhs,
    double[::1] o_row_rhs,
    double primal_tol,
    double feas_check_tol,
    double int_tol,
):
    """Run nearest-integer and lock-guided rounding + unmap + snap + feasibility check in C nogil.
    Returns (orig_cand, strategy_used) where strategy_used is 1, 2, or 0 if neither succeeded.
    """
    if p_num_vars <= 0 or o_num_vars <= 0:
        return None, 0

    cdef cnp.ndarray[cnp.float64_t, ndim=1] orig_cand = np.empty(o_num_vars, dtype=np.float64)
    cdef double[::1] orig_view = orig_cand
    cdef double* cand = <double*>malloc(<size_t>p_num_vars * sizeof(double))
    if cand == NULL:
        raise MemoryError()

    cdef int j
    cdef int strategy = 0
    cdef double val, rv, sl
    cdef bint ok
    cdef const int* o_ci_ptr = &o_csr_col_idx[0] if o_csr_col_idx.shape[0] > 0 else NULL
    cdef const double* o_cv_ptr = &o_csr_val[0] if o_csr_val.shape[0] > 0 else NULL
    cdef const double* o_lhs_ptr = &o_row_lhs[0] if o_num_rows > 0 else NULL
    cdef const double* o_rhs_ptr = &o_row_rhs[0] if o_num_rows > 0 else NULL

    try:
        with nogil:
            # Strategy 1: nearest integer rounding
            for j in range(p_num_vars):
                val = x_lp[j]
                if p_var_type[j] != VAR_CONTINUOUS:
                    val = _clamp_c(rint(val), node_lb[j], node_ub[j])
                if p_is_semicont[j] != 0:
                    sl = p_semi_lower[j]
                    if val < sl - primal_tol:
                        val = sl if val >= 0.5 * sl else 0.0
                cand[j] = val

            _unmap_solution_c(cand, &orig_to_presolved[0], &orig_fixed_values[0], &orig_view[0], o_num_vars)
            _snap_integers_c(&orig_view[0], &o_var_type[0], &o_is_semicont[0], o_num_vars)
            ok = _verify_feasibility_c(
                &orig_view[0], o_num_vars, o_num_rows,
                &o_lb[0], &o_ub[0], &o_var_type[0], &o_is_semicont[0],
                &o_semi_lower[0], &o_semi_upper[0],
                &o_csr_row_ptr[0], o_ci_ptr, o_cv_ptr, o_lhs_ptr, o_rhs_ptr,
                feas_check_tol, int_tol,
            )
            if ok:
                strategy = 1
            else:
                # Strategy 2: lock-guided rounding
                for j in range(p_num_vars):
                    val = x_lp[j]
                    if p_var_type[j] != VAR_CONTINUOUS:
                        rv = rint(val)
                        if fabs(val - rv) <= int_tol:
                            val = rv
                        elif up_locks[j] < down_locks[j]:
                            val = _clamp_c(ceil(val), node_lb[j], node_ub[j])
                        elif down_locks[j] < up_locks[j]:
                            val = _clamp_c(floor(val), node_lb[j], node_ub[j])
                        else:
                            val = _clamp_c(rv, node_lb[j], node_ub[j])
                    cand[j] = val

                _unmap_solution_c(cand, &orig_to_presolved[0], &orig_fixed_values[0], &orig_view[0], o_num_vars)
                _snap_integers_c(&orig_view[0], &o_var_type[0], &o_is_semicont[0], o_num_vars)
                ok = _verify_feasibility_c(
                    &orig_view[0], o_num_vars, o_num_rows,
                    &o_lb[0], &o_ub[0], &o_var_type[0], &o_is_semicont[0],
                    &o_semi_lower[0], &o_semi_upper[0],
                    &o_csr_row_ptr[0], o_ci_ptr, o_cv_ptr, o_lhs_ptr, o_rhs_ptr,
                    feas_check_tol, int_tol,
                )
                if ok:
                    strategy = 2
    finally:
        free(cand)

    if strategy > 0:
        return orig_cand, strategy
    return None, 0


def find_semicont_violation_fast(
    double[::1] x_lp,
    unsigned char[::1] is_semicont,
    double[::1] semi_lower,
    int num_vars,
    double primal_tol,
) -> int:
    cdef int j, found = -1
    cdef double v
    with nogil:
        for j in range(num_vars):
            if is_semicont[j] != 0:
                v = x_lp[j]
                if v > primal_tol and v < semi_lower[j] - primal_tol:
                    found = j
                    break
    return found


def collect_and_score_frac_vars_fast(
    double[::1] x_lp,
    double[::1] node_lb,
    double[::1] node_ub,
    signed char[::1] var_type,
    double[::1] obj,
    double[::1] down_sum,
    double[::1] up_sum,
    int[::1] down_count,
    int[::1] up_count,
    double global_down_avg,
    double global_up_avg,
    bint has_global_down,
    bint has_global_up,
    int num_vars,
    double int_tol,
):
    """Collect fractional integer/binary vars and compute pseudo-cost scores in C nogil.
    Returns (frac_indices, frac_scores) as contiguous numpy arrays.
    """
    cdef cnp.ndarray[cnp.int32_t, ndim=1] idx_arr = np.empty(num_vars, dtype=np.int32)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] score_arr = np.empty(num_vars, dtype=np.float64)
    cdef int[::1] idx_v = idx_arr
    cdef double[::1] score_v = score_arr

    cdef int j, count = 0, dc, uc
    cdef double v, frac, frac_up, abs_cj, avg_d, avg_u, est_d, est_u

    with nogil:
        for j in range(num_vars):
            if var_type[j] == VAR_CONTINUOUS:
                continue
            v = _clamp_c(x_lp[j], node_lb[j], node_ub[j])
            frac = v - floor(v)
            if frac > int_tol and frac < 1.0 - int_tol:
                frac_up = 1.0 - frac
                abs_cj = fabs(obj[j])
                dc = down_count[j]
                uc = up_count[j]
                if dc > 0:
                    avg_d = down_sum[j] / dc
                elif has_global_down:
                    avg_d = global_down_avg
                else:
                    avg_d = abs_cj if abs_cj > 1e-3 else 1e-3
                if uc > 0:
                    avg_u = up_sum[j] / uc
                elif has_global_up:
                    avg_u = global_up_avg
                else:
                    avg_u = abs_cj if abs_cj > 1e-3 else 1e-3
                est_d = avg_d * frac
                est_u = avg_u * frac_up
                if est_d < 1e-6:
                    est_d = 1e-6
                if est_u < 1e-6:
                    est_u = 1e-6
                idx_v[count] = j
                score_v[count] = est_d * est_u
                count += 1

    return idx_arr[:count], score_arr[:count]


def build_polish_bounds_fast(
    double[::1] orig_x,
    double[::1] lb,
    double[::1] ub,
    signed char[::1] var_type,
    unsigned char[::1] is_semicont,
    double[::1] semi_lower,
    int num_vars,
    double feas_check_tol,
):
    cdef cnp.ndarray[cnp.float64_t, ndim=1] p_lb = np.empty(num_vars, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] p_ub = np.empty(num_vars, dtype=np.float64)
    cdef double[::1] plb_v = p_lb
    cdef double[::1] pub_v = p_ub
    cdef int j
    cdef double iv, sl

    with nogil:
        for j in range(num_vars):
            if var_type[j] != VAR_CONTINUOUS:
                iv = rint(orig_x[j])
                if iv == 0.0:
                    iv = 0.0
                plb_v[j] = iv
                pub_v[j] = iv
            elif is_semicont[j] != 0:
                if fabs(orig_x[j]) <= feas_check_tol:
                    plb_v[j] = 0.0
                    pub_v[j] = 0.0
                else:
                    sl = semi_lower[j]
                    plb_v[j] = lb[j] if lb[j] > sl else sl
                    pub_v[j] = ub[j]
            else:
                plb_v[j] = lb[j]
                pub_v[j] = ub[j]

    return p_lb, p_ub


cdef class BoundDelta:
    """Compact persistent immutable single-variable monotonic bound tightening (~48 bytes)."""

    def __cinit__(self, BoundDelta parent, int var_idx, double lb, double ub):
        self.parent = parent
        self.var_idx = var_idx
        self.lb = lb
        self.ub = ub


def materialize_bounds_fast(
    BoundDelta head,
    const double[::1] root_lb,
    const double[::1] root_ub,
    double[::1] out_lb,
    double[::1] out_ub,
    int num_vars,
) -> None:
    """Materialize node bounds from compact BoundDelta chain into reusable worker buffers."""
    cdef int j
    cdef BoundDelta d = head
    cdef double* olb
    cdef double* oub
    if num_vars <= 0:
        return
    olb = &out_lb[0]
    oub = &out_ub[0]
    memcpy(olb, &root_lb[0], <size_t>num_vars * sizeof(double))
    memcpy(oub, &root_ub[0], <size_t>num_vars * sizeof(double))
    while d is not None:
        j = d.var_idx
        if d.lb > olb[j]:
            olb[j] = d.lb
        if d.ub < oub[j]:
            oub[j] = d.ub
        d = d.parent


cdef void _sort_idx_desc_c(int* idx, double* scores, int lo, int hi) noexcept nogil:
    cdef int i, j, mid, pivot, tmp, key
    cdef double pivot_s, key_s
    if hi - lo <= 16:
        for i in range(lo + 1, hi + 1):
            key = idx[i]
            key_s = scores[key]
            j = i - 1
            while j >= lo and (scores[idx[j]] < key_s or (scores[idx[j]] == key_s and idx[j] > key)):
                idx[j + 1] = idx[j]
                j -= 1
            idx[j + 1] = key
        return
    mid = (lo + hi) >> 1
    pivot = idx[mid]
    pivot_s = scores[pivot]
    i = lo
    j = hi
    while i <= j:
        while scores[idx[i]] > pivot_s or (scores[idx[i]] == pivot_s and idx[i] < pivot):
            i += 1
        while scores[idx[j]] < pivot_s or (scores[idx[j]] == pivot_s and idx[j] > pivot):
            j -= 1
        if i <= j:
            tmp = idx[i]
            idx[i] = idx[j]
            idx[j] = tmp
            i += 1
            j -= 1
    if lo < j:
        _sort_idx_desc_c(idx, scores, lo, j)
    if i < hi:
        _sort_idx_desc_c(idx, scores, i, hi)


def select_branch_candidates_fast(
    const double[::1] x_lp,
    const double[::1] node_lb,
    const double[::1] node_ub,
    const signed char[::1] var_type,
    const double[::1] obj,
    const double[::1] down_sum,
    const double[::1] up_sum,
    const int[::1] down_count,
    const int[::1] up_count,
    double global_down_avg,
    double global_up_avg,
    bint has_global_down,
    bint has_global_up,
    int reliability_threshold,
    bint allow_sb,
    int num_vars,
    double int_tol,
):
    """Single-pass C nogil branching candidate evaluation.
    When all fractional candidates are reliable (or allow_sb=False, ~99% of nodes),
    performs ZERO malloc/free and ZERO NumPy sorting/allocations!
    Only allocates & sorts candidate arrays when strong branching is actually needed.
    """
    if num_vars <= 0:
        return 0, -1, 0.0, 0.0, False, None, None, None, None, None

    cdef int j, k, count = 0, dc, uc, best_var = -1
    cdef double v, fl, frac, frac_up, abs_cj, avg_d, avg_u, avg_d_est, avg_u_est, est_d, est_u, s, best_score = -1.0
    cdef double best_d_deg = 0.0, best_u_deg = 0.0, d_deg, u_deg
    cdef bint any_unreliable = False, is_rel, need_sb = False

    # Pass 1: pure register scan in nogil — zero heap allocations on ~99% of B&B nodes
    with nogil:
        for j in range(num_vars):
            if var_type[j] == VAR_CONTINUOUS:
                continue
            if node_ub[j] - node_lb[j] <= int_tol:
                continue
            v = _clamp_c(x_lp[j], node_lb[j], node_ub[j])
            fl = floor(v)
            frac = v - fl
            if frac > int_tol and frac < 1.0 - int_tol:
                frac_up = 1.0 - frac
                abs_cj = fabs(obj[j])
                dc = down_count[j]
                uc = up_count[j]
                if dc > 0:
                    avg_d = down_sum[j] / dc
                    avg_d_est = avg_d
                elif has_global_down:
                    avg_d = global_down_avg
                    avg_d_est = global_down_avg
                else:
                    avg_d = abs_cj if abs_cj > 1e-3 else 1e-3
                    avg_d_est = 1e-3
                if uc > 0:
                    avg_u = up_sum[j] / uc
                    avg_u_est = avg_u
                elif has_global_up:
                    avg_u = global_up_avg
                    avg_u_est = global_up_avg
                else:
                    avg_u = abs_cj if abs_cj > 1e-3 else 1e-3
                    avg_u_est = 1e-3

                est_d = avg_d * frac
                est_u = avg_u * frac_up
                if est_d < 1e-6:
                    est_d = 1e-6
                if est_u < 1e-6:
                    est_u = 1e-6
                s = est_d * est_u
                if isnan(s):
                    s = 0.0

                is_rel = (dc >= reliability_threshold) and (uc >= reliability_threshold)
                if not is_rel:
                    any_unreliable = True

                d_deg = avg_d_est * frac
                u_deg = avg_u_est * frac_up
                if s > best_score:
                    best_score = s
                    best_var = j
                    best_d_deg = d_deg
                    best_u_deg = u_deg
                count += 1

        need_sb = (count > 1) and allow_sb and any_unreliable

    if not need_sb:
        return count, best_var, best_d_deg, best_u_deg, False, None, None, None, None, None

    # Pass 2 (rare ~1% nodes needing strong branching): populate & sort candidate arrays
    cdef int* frac_buf = <int*>malloc(<size_t>count * sizeof(int))
    cdef double* score_by_var = <double*>malloc(<size_t>num_vars * sizeof(double))
    cdef double* ddeg_by_var = <double*>malloc(<size_t>num_vars * sizeof(double))
    cdef double* udeg_by_var = <double*>malloc(<size_t>num_vars * sizeof(double))
    cdef unsigned char* rel_by_var = <unsigned char*>malloc(<size_t>num_vars * sizeof(unsigned char))
    if frac_buf == NULL or score_by_var == NULL or ddeg_by_var == NULL or udeg_by_var == NULL or rel_by_var == NULL:
        if frac_buf != NULL: free(frac_buf)
        if score_by_var != NULL: free(score_by_var)
        if ddeg_by_var != NULL: free(ddeg_by_var)
        if udeg_by_var != NULL: free(udeg_by_var)
        if rel_by_var != NULL: free(rel_by_var)
        raise MemoryError()

    cdef cnp.ndarray[cnp.int32_t, ndim=1] out_idx
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out_scores
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out_ddeg
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out_udeg
    cdef cnp.ndarray[cnp.uint8_t, ndim=1] out_rel
    cdef int[::1] oi_v
    cdef double[::1] os_v
    cdef double[::1] od_v
    cdef double[::1] ou_v
    cdef unsigned char[::1] or_v
    cdef int pos = 0

    try:
        with nogil:
            for j in range(num_vars):
                if var_type[j] == VAR_CONTINUOUS:
                    continue
                if node_ub[j] - node_lb[j] <= int_tol:
                    continue
                v = _clamp_c(x_lp[j], node_lb[j], node_ub[j])
                fl = floor(v)
                frac = v - fl
                if frac > int_tol and frac < 1.0 - int_tol and pos < count:
                    frac_up = 1.0 - frac
                    abs_cj = fabs(obj[j])
                    dc = down_count[j]
                    uc = up_count[j]
                    if dc > 0:
                        avg_d = down_sum[j] / dc
                        avg_d_est = avg_d
                    elif has_global_down:
                        avg_d = global_down_avg
                        avg_d_est = global_down_avg
                    else:
                        avg_d = abs_cj if abs_cj > 1e-3 else 1e-3
                        avg_d_est = 1e-3
                    if uc > 0:
                        avg_u = up_sum[j] / uc
                        avg_u_est = avg_u
                    elif has_global_up:
                        avg_u = global_up_avg
                        avg_u_est = global_up_avg
                    else:
                        avg_u = abs_cj if abs_cj > 1e-3 else 1e-3
                        avg_u_est = 1e-3

                    est_d = avg_d * frac
                    est_u = avg_u * frac_up
                    if est_d < 1e-6:
                        est_d = 1e-6
                    if est_u < 1e-6:
                        est_u = 1e-6
                    s = est_d * est_u
                    if isnan(s):
                        s = 0.0

                    is_rel = (dc >= reliability_threshold) and (uc >= reliability_threshold)
                    frac_buf[pos] = j
                    score_by_var[j] = s
                    ddeg_by_var[j] = avg_d_est * frac
                    udeg_by_var[j] = avg_u_est * frac_up
                    rel_by_var[j] = 1 if is_rel else 0
                    pos += 1

            if pos > 1:
                _sort_idx_desc_c(frac_buf, score_by_var, 0, pos - 1)

        out_idx = np.empty(pos, dtype=np.int32)
        out_scores = np.empty(pos, dtype=np.float64)
        out_ddeg = np.empty(pos, dtype=np.float64)
        out_udeg = np.empty(pos, dtype=np.float64)
        out_rel = np.empty(pos, dtype=np.uint8)
        oi_v = out_idx
        os_v = out_scores
        od_v = out_ddeg
        ou_v = out_udeg
        or_v = out_rel
        with nogil:
            for k in range(pos):
                j = frac_buf[k]
                oi_v[k] = j
                os_v[k] = score_by_var[j]
                od_v[k] = ddeg_by_var[j]
                ou_v[k] = udeg_by_var[j]
                or_v[k] = rel_by_var[j]
        return pos, best_var, best_d_deg, best_u_deg, True, out_idx, out_scores, out_ddeg, out_udeg, out_rel
    finally:
        free(frac_buf)
        free(score_by_var)
        free(ddeg_by_var)
        free(udeg_by_var)
        free(rel_by_var)


cdef class NodePropagator:
    """Per-worker zero-GIL Cython local domain propagator for Branch-and-Cut nodes.
    Runs incremental FBBT/VUB, flat CSR ConflictGraph propagation, and Reduced-Cost Fixing
    entirely inside C nogil so all worker threads scale linearly without GIL contention.
    """

    def __cinit__(
        self,
        int num_vars,
        int num_rows,
        int prop_rows_limit,
        signed char[::1] var_type,
        unsigned char[::1] is_semicont_u8,
        int[::1] csr_row_ptr,
        int[::1] csr_col_idx,
        double[::1] csr_val,
        double[::1] row_lhs,
        double[::1] row_rhs,
        int[::1] csc_col_ptr,
        int[::1] csc_col_rows,
        int[::1] cg_ptr,
        int[::1] cg_adj,
    ):
        self.num_vars = num_vars
        self.num_rows = num_rows
        self.prop_rows_limit = prop_rows_limit if prop_rows_limit < num_rows else num_rows
        self.max_row_pops = 64
        self.stamp = 0

        self._keep_refs = (
            var_type, is_semicont_u8, csr_row_ptr, csr_col_idx, csr_val,
            row_lhs, row_rhs, csc_col_ptr, csc_col_rows, cg_ptr, cg_adj,
        )
        self.var_type = &var_type[0] if num_vars > 0 else NULL
        self.is_semicont = &is_semicont_u8[0] if num_vars > 0 else NULL
        self.csr_row_ptr = &csr_row_ptr[0]
        self.csr_col_idx = &csr_col_idx[0] if csr_col_idx.shape[0] > 0 else NULL
        self.csr_val = &csr_val[0] if csr_val.shape[0] > 0 else NULL
        self.row_lhs = &row_lhs[0] if num_rows > 0 else NULL
        self.row_rhs = &row_rhs[0] if num_rows > 0 else NULL
        self.csc_col_ptr = &csc_col_ptr[0]
        self.csc_col_rows = &csc_col_rows[0] if csc_col_rows.shape[0] > 0 else NULL

        self.cg_num_lits = <int>(cg_ptr.shape[0] - 1) if cg_ptr is not None and cg_ptr.shape[0] > 1 else 0
        self.has_cg = (self.cg_num_lits > 0) and (cg_adj is not None) and (cg_adj.shape[0] > 0)
        self.cg_ptr = &cg_ptr[0] if self.has_cg else NULL
        self.cg_adj = &cg_adj[0] if self.has_cg else NULL

        cdef int q_cap = num_rows if num_rows > 16 else 16
        cdef int v_cap = num_vars if num_vars > 16 else 16
        self.chg_cap = (num_vars * 4) if (num_vars * 4) > 64 else 64

        self.row_queue = <int*>malloc(<size_t>q_cap * sizeof(int))
        self.row_stamp = <int*>calloc(<size_t>q_cap, sizeof(int))
        self.seed_buf = <int*>malloc(<size_t>v_cap * sizeof(int))
        self.chg_var = <int*>malloc(<size_t>self.chg_cap * sizeof(int))
        self.chg_lb = <double*>malloc(<size_t>self.chg_cap * sizeof(double))
        self.chg_ub = <double*>malloc(<size_t>self.chg_cap * sizeof(double))
        if (
            self.row_queue == NULL or self.row_stamp == NULL or self.seed_buf == NULL
            or self.chg_var == NULL or self.chg_lb == NULL or self.chg_ub == NULL
        ):
            raise MemoryError("Failed to allocate NodePropagator buffers")

    def __dealloc__(self):
        if self.row_queue != NULL: free(self.row_queue)
        if self.row_stamp != NULL: free(self.row_stamp)
        if self.seed_buf != NULL: free(self.seed_buf)
        if self.chg_var != NULL: free(self.chg_var)
        if self.chg_lb != NULL: free(self.chg_lb)
        if self.chg_ub != NULL: free(self.chg_ub)

    cdef inline int _enqueue_rows_c(self, int j, int cur_stamp, int q_tail, int q_cap) noexcept nogil:
        cdef int start = self.csc_col_ptr[j]
        cdef int end = self.csc_col_ptr[j + 1]
        cdef int k, r
        for k in range(start, end):
            r = self.csc_col_rows[k]
            if self.row_stamp[r] != cur_stamp and q_tail < q_cap:
                self.row_stamp[r] = cur_stamp
                self.row_queue[q_tail] = r
                q_tail += 1
        return q_tail

    cdef inline int _propagate_conflicts_c(
        self, int j, double* lb, double* ub, int cur_stamp, int q_tail, int q_cap, int* chg_cnt_p
    ) noexcept nogil:
        cdef int fixed_lit, start, end, k, nb_lit, nb_var, cc
        if (not self.has_cg) or self.var_type[j] != VAR_BINARY:
            return q_tail
        if lb[j] >= 1.0 - 1e-6 and ub[j] >= 1.0 - 1e-6:
            fixed_lit = 2 * j
        elif ub[j] <= 1e-6 and lb[j] <= 1e-6:
            fixed_lit = 2 * j + 1
        else:
            return q_tail
        if fixed_lit < 0 or fixed_lit >= self.cg_num_lits:
            return q_tail
        start = self.cg_ptr[fixed_lit]
        end = self.cg_ptr[fixed_lit + 1]
        for k in range(start, end):
            nb_lit = self.cg_adj[k]
            nb_var = nb_lit >> 1
            if nb_var < 0 or nb_var >= self.num_vars or self.is_semicont[nb_var] != 0:
                continue
            if (nb_lit & 1) == 0:
                if lb[nb_var] > 1e-5:
                    return -1
                if ub[nb_var] > 1e-6:
                    ub[nb_var] = 0.0
                    cc = chg_cnt_p[0]
                    if cc < self.chg_cap:
                        self.chg_var[cc] = nb_var
                        self.chg_lb[cc] = lb[nb_var]
                        self.chg_ub[cc] = 0.0
                        chg_cnt_p[0] = cc + 1
                    q_tail = self._enqueue_rows_c(nb_var, cur_stamp, q_tail, q_cap)
            else:
                if ub[nb_var] < 1.0 - 1e-5:
                    return -1
                if lb[nb_var] < 1.0 - 1e-6:
                    lb[nb_var] = 1.0
                    cc = chg_cnt_p[0]
                    if cc < self.chg_cap:
                        self.chg_var[cc] = nb_var
                        self.chg_lb[cc] = 1.0
                        self.chg_ub[cc] = ub[nb_var]
                        chg_cnt_p[0] = cc + 1
                    q_tail = self._enqueue_rows_c(nb_var, cur_stamp, q_tail, q_cap)
        return q_tail

    cdef inline bint _is_sig_ub_c(self, int j, double imp_ub, double cur_ub) noexcept nogil:
        cdef double margin
        if isinf(cur_ub):
            return True
        if self.var_type[j] != VAR_CONTINUOUS:
            return imp_ub <= cur_ub - 1.0 + 1e-9
        margin = 1e-4 * fabs(cur_ub)
        if margin < 1e-5:
            margin = 1e-5
        return imp_ub < cur_ub - margin

    cdef inline bint _is_sig_lb_c(self, int j, double imp_lb, double cur_lb) noexcept nogil:
        cdef double margin
        if isinf(cur_lb):
            return True
        if self.var_type[j] != VAR_CONTINUOUS:
            return imp_lb >= cur_lb + 1.0 - 1e-9
        margin = 1e-4 * fabs(cur_lb)
        if margin < 1e-5:
            margin = 1e-5
        return imp_lb > cur_lb + margin

    cdef bint _propagate_seeds_c(self, int seed_count, double* lb, double* ub, int* chg_cnt_p) noexcept nogil:
        cdef int cur_stamp, q_head = 0, q_tail = 0, q_cap = self.num_rows if self.num_rows > 16 else 16
        cdef int s, j, r, popped = 0, start, end, k, min_inf, max_inf, min_inf_pos, max_inf_pos, cc
        cdef double lhs, rhs, min_act, max_act, a, lj, uj, tol, rest_min, rest_max, eps, imp_ub, imp_lb, new_ub, new_lb

        chg_cnt_p[0] = 0
        if seed_count <= 0 or self.num_vars <= 0:
            return True

        self.stamp += 1
        if self.stamp >= INT_MAX - 1:
            memset(self.row_stamp, 0, <size_t>q_cap * sizeof(int))
            self.stamp = 1
        cur_stamp = self.stamp

        for s in range(seed_count):
            j = self.seed_buf[s]
            if j < 0 or j >= self.num_vars:
                continue
            if lb[j] > ub[j] + 1e-5:
                return False
            q_tail = self._enqueue_rows_c(j, cur_stamp, q_tail, q_cap)
            q_tail = self._propagate_conflicts_c(j, lb, ub, cur_stamp, q_tail, q_cap, chg_cnt_p)
            if q_tail < 0:
                return False

        while q_head < q_tail and popped < self.max_row_pops:
            r = self.row_queue[q_head]
            q_head += 1
            popped += 1

            start = self.csr_row_ptr[r]
            end = self.csr_row_ptr[r + 1]
            lhs = self.row_lhs[r]
            rhs = self.row_rhs[r]

            # Pass A: RHS check & tightening (sum a_k x_k <= rhs)
            if not isinf(rhs):
                min_act = 0.0
                min_inf = 0
                min_inf_pos = -1
                for k in range(start, end):
                    j = self.csr_col_idx[k]
                    a = self.csr_val[k]
                    if a > 0.0:
                        lj = lb[j]
                        if isinf(lj):
                            min_inf += 1
                            min_inf_pos = k
                        else:
                            min_act += a * lj
                    elif a < 0.0:
                        uj = ub[j]
                        if isinf(uj):
                            min_inf += 1
                            min_inf_pos = k
                        else:
                            min_act += a * uj
                if min_inf == 0:
                    tol = 1e-5 * (1.0 + fabs(rhs) + fabs(min_act))
                    if min_act > rhs + tol:
                        return False
                if min_inf <= 1:
                    for k in range(start, end):
                        if min_inf == 1 and k != min_inf_pos:
                            continue
                        j = self.csr_col_idx[k]
                        if self.is_semicont[j] != 0:
                            continue
                        a = self.csr_val[k]
                        if fabs(a) < 1e-9:
                            continue
                        rest_min = (min_act - (a * lb[j] if a > 0.0 else a * ub[j])) if min_inf == 0 else min_act
                        eps = 1e-7 * (1.0 + fabs(rhs) + fabs(rest_min))
                        if a > 0.0:
                            imp_ub = floor((rhs - rest_min) / a + 1e-6) if self.var_type[j] != VAR_CONTINUOUS else ((rhs - rest_min + eps) / a)
                            if imp_ub < lb[j] - 1e-5 * (1.0 + fabs(lb[j])):
                                return False
                            if self._is_sig_ub_c(j, imp_ub, ub[j]):
                                new_ub = lb[j] if lb[j] > imp_ub else imp_ub
                                ub[j] = new_ub
                                cc = chg_cnt_p[0]
                                if cc < self.chg_cap:
                                    self.chg_var[cc] = j
                                    self.chg_lb[cc] = lb[j]
                                    self.chg_ub[cc] = new_ub
                                    chg_cnt_p[0] = cc + 1
                                q_tail = self._enqueue_rows_c(j, cur_stamp, q_tail, q_cap)
                                q_tail = self._propagate_conflicts_c(j, lb, ub, cur_stamp, q_tail, q_cap, chg_cnt_p)
                                if q_tail < 0:
                                    return False
                        else:
                            imp_lb = ceil((rhs - rest_min) / a - 1e-6) if self.var_type[j] != VAR_CONTINUOUS else ((rhs - rest_min + eps) / a)
                            if imp_lb > ub[j] + 1e-5 * (1.0 + fabs(ub[j])):
                                return False
                            if self._is_sig_lb_c(j, imp_lb, lb[j]):
                                new_lb = ub[j] if ub[j] < imp_lb else imp_lb
                                lb[j] = new_lb
                                cc = chg_cnt_p[0]
                                if cc < self.chg_cap:
                                    self.chg_var[cc] = j
                                    self.chg_lb[cc] = new_lb
                                    self.chg_ub[cc] = ub[j]
                                    chg_cnt_p[0] = cc + 1
                                q_tail = self._enqueue_rows_c(j, cur_stamp, q_tail, q_cap)
                                q_tail = self._propagate_conflicts_c(j, lb, ub, cur_stamp, q_tail, q_cap, chg_cnt_p)
                                if q_tail < 0:
                                    return False

            # Pass B: LHS check & tightening (sum a_k x_k >= lhs), fresh bounds
            if not isinf(lhs):
                max_act = 0.0
                max_inf = 0
                max_inf_pos = -1
                for k in range(start, end):
                    j = self.csr_col_idx[k]
                    a = self.csr_val[k]
                    if a > 0.0:
                        uj = ub[j]
                        if isinf(uj):
                            max_inf += 1
                            max_inf_pos = k
                        else:
                            max_act += a * uj
                    elif a < 0.0:
                        lj = lb[j]
                        if isinf(lj):
                            max_inf += 1
                            max_inf_pos = k
                        else:
                            max_act += a * lj
                if max_inf == 0:
                    tol = 1e-5 * (1.0 + fabs(lhs) + fabs(max_act))
                    if max_act < lhs - tol:
                        return False
                if max_inf <= 1:
                    for k in range(start, end):
                        if max_inf == 1 and k != max_inf_pos:
                            continue
                        j = self.csr_col_idx[k]
                        if self.is_semicont[j] != 0:
                            continue
                        a = self.csr_val[k]
                        if fabs(a) < 1e-9:
                            continue
                        rest_max = (max_act - (a * ub[j] if a > 0.0 else a * lb[j])) if max_inf == 0 else max_act
                        eps = 1e-7 * (1.0 + fabs(lhs) + fabs(rest_max))
                        if a > 0.0:
                            imp_lb = ceil((lhs - rest_max) / a - 1e-6) if self.var_type[j] != VAR_CONTINUOUS else ((lhs - rest_max - eps) / a)
                            if imp_lb > ub[j] + 1e-5 * (1.0 + fabs(ub[j])):
                                return False
                            if self._is_sig_lb_c(j, imp_lb, lb[j]):
                                new_lb = ub[j] if ub[j] < imp_lb else imp_lb
                                lb[j] = new_lb
                                cc = chg_cnt_p[0]
                                if cc < self.chg_cap:
                                    self.chg_var[cc] = j
                                    self.chg_lb[cc] = new_lb
                                    self.chg_ub[cc] = ub[j]
                                    chg_cnt_p[0] = cc + 1
                                q_tail = self._enqueue_rows_c(j, cur_stamp, q_tail, q_cap)
                                q_tail = self._propagate_conflicts_c(j, lb, ub, cur_stamp, q_tail, q_cap, chg_cnt_p)
                                if q_tail < 0:
                                    return False
                        else:
                            imp_ub = floor((lhs - rest_max) / a + 1e-6) if self.var_type[j] != VAR_CONTINUOUS else ((lhs - rest_max - eps) / a)
                            if imp_ub < lb[j] - 1e-5 * (1.0 + fabs(lb[j])):
                                return False
                            if self._is_sig_ub_c(j, imp_ub, ub[j]):
                                new_ub = lb[j] if lb[j] > imp_ub else imp_ub
                                ub[j] = new_ub
                                cc = chg_cnt_p[0]
                                if cc < self.chg_cap:
                                    self.chg_var[cc] = j
                                    self.chg_lb[cc] = lb[j]
                                    self.chg_ub[cc] = new_ub
                                    chg_cnt_p[0] = cc + 1
                                q_tail = self._enqueue_rows_c(j, cur_stamp, q_tail, q_cap)
                                q_tail = self._propagate_conflicts_c(j, lb, ub, cur_stamp, q_tail, q_cap, chg_cnt_p)
                                if q_tail < 0:
                                    return False
        return True

    cdef BoundDelta _chain_changes(self, BoundDelta base, int chg_cnt):
        cdef int k
        cdef BoundDelta cur = base
        for k in range(chg_cnt):
            cur = BoundDelta(cur, self.chg_var[k], self.chg_lb[k], self.chg_ub[k])
        return cur

    cdef bint propagate_single_c(self, int var_idx, double* lb, double* ub, int* chg_cnt_out) noexcept nogil:
        chg_cnt_out[0] = 0
        if var_idx < 0 or var_idx >= self.num_vars:
            return True
        self.seed_buf[0] = var_idx
        return self._propagate_seeds_c(1, lb, ub, chg_cnt_out)

    cdef int apply_rc_fixing_c(
        self,
        double obj_val,
        double global_cutoff,
        const double* reduced_costs,
        const signed char* var_status,
        const double* x_lp,
        double* lb,
        double* ub,
        int* prop_chg_out,
        bint* lp_violated_out,
    ) noexcept nogil:
        cdef int n = self.num_vars
        cdef int j, fixed_cnt = 0
        cdef double gap, safe_gap, lj, uj, dj, max_delta, new_ub, new_lb, xv
        cdef signed char st
        cdef bint ok

        prop_chg_out[0] = 0
        lp_violated_out[0] = False
        if n <= 0 or (not isfinite(global_cutoff)) or (not isfinite(obj_val)):
            return 0
        gap = global_cutoff - obj_val
        if gap <= 0.0 or gap > 1e12:
            return 0

        for j in range(n):
            st = var_status[j]
            if st == 1 and reduced_costs[j] < -1e-5:
                return 0
            if st == 2 and reduced_costs[j] > 1e-5:
                return 0

        safe_gap = gap + 1e-6 * (1.0 + fabs(global_cutoff))
        for j in range(n):
            if self.var_type[j] == VAR_CONTINUOUS or self.is_semicont[j] != 0:
                continue
            lj = lb[j]
            uj = ub[j]
            if uj - lj <= 1e-6:
                continue
            st = var_status[j]
            dj = reduced_costs[j]
            if st == 1 and dj > 1e-6 and (not isinf(lj)):
                max_delta = safe_gap / dj
                if isinf(uj) or lj + max_delta < uj - 0.5:
                    new_ub = floor(lj + max_delta)
                    if new_ub < uj - 1e-9 and new_ub >= lj - 1e-9:
                        ub[j] = lj if lj > new_ub else new_ub
                        self.seed_buf[fixed_cnt] = j
                        fixed_cnt += 1
            elif st == 2 and dj < -1e-6 and (not isinf(uj)):
                max_delta = safe_gap / (-dj)
                if isinf(lj) or uj - max_delta > lj + 0.5:
                    new_lb = ceil(uj - max_delta)
                    if new_lb > lj + 1e-9 and new_lb <= uj + 1e-9:
                        lb[j] = uj if uj < new_lb else new_lb
                        self.seed_buf[fixed_cnt] = j
                        fixed_cnt += 1

        if fixed_cnt <= 0:
            return 0
        ok = self._propagate_seeds_c(fixed_cnt, lb, ub, prop_chg_out)
        if not ok:
            return -1
        for j in range(n):
            xv = x_lp[j]
            if xv < lb[j] - 1e-6 or xv > ub[j] + 1e-6:
                lp_violated_out[0] = True
                break
        return fixed_cnt

    def propagate_single(self, int var_idx, double[::1] lb, double[::1] ub, BoundDelta base_bounds=None):
        cdef int chg_cnt = 0
        cdef bint ok
        if var_idx < 0 or var_idx >= self.num_vars:
            return True, base_bounds
        self.seed_buf[0] = var_idx
        with nogil:
            ok = self._propagate_seeds_c(1, &lb[0], &ub[0], &chg_cnt)
        if not ok:
            return False, base_bounds
        if chg_cnt > 0:
            return True, self._chain_changes(base_bounds, chg_cnt)
        return True, base_bounds

    def apply_rc_fixing_and_propagate(
        self,
        double obj_val,
        double global_cutoff,
        const double[::1] reduced_costs,
        const signed char[::1] var_status,
        const double[::1] x_lp,
        double[::1] lb,
        double[::1] ub,
        BoundDelta base_bounds=None,
    ):
        """Run Reduced-Cost Variable Fixing + follow-up FBBT/ConflictGraph propagation in C nogil.
        Returns (feasible, lp_violated, new_bounds).
        """
        cdef int n = self.num_vars
        cdef int j, fixed_cnt = 0, chg_cnt = 0, prop_chg = 0, k
        cdef double gap, safe_gap, lj, uj, dj, max_delta, new_ub, new_lb, xv
        cdef signed char st
        cdef bint ok = True, lp_violated = False
        cdef BoundDelta cur = base_bounds

        if n <= 0 or (not isfinite(global_cutoff)) or (not isfinite(obj_val)):
            return True, False, base_bounds
        gap = global_cutoff - obj_val
        if gap <= 0.0 or gap > 1e12:
            return True, False, base_bounds
        if reduced_costs.shape[0] < n or var_status.shape[0] < n:
            return True, False, base_bounds

        with nogil:
            # Verify structural dual feasibility before trusting reduced costs
            for j in range(n):
                st = var_status[j]
                if st == 1 and reduced_costs[j] < -1e-5:
                    fixed_cnt = -1
                    break
                if st == 2 and reduced_costs[j] > 1e-5:
                    fixed_cnt = -1
                    break

            if fixed_cnt >= 0:
                safe_gap = gap + 1e-6 * (1.0 + fabs(global_cutoff))
                for j in range(n):
                    if self.var_type[j] == VAR_CONTINUOUS or self.is_semicont[j] != 0:
                        continue
                    lj = lb[j]
                    uj = ub[j]
                    if uj - lj <= 1e-6:
                        continue
                    st = var_status[j]
                    dj = reduced_costs[j]
                    if st == 1 and dj > 1e-6 and (not isinf(lj)):
                        max_delta = safe_gap / dj
                        if isinf(uj) or lj + max_delta < uj - 0.5:
                            new_ub = floor(lj + max_delta)
                            if new_ub < uj - 1e-9 and new_ub >= lj - 1e-9:
                                ub[j] = lj if lj > new_ub else new_ub
                                self.seed_buf[fixed_cnt] = j
                                fixed_cnt += 1
                    elif st == 2 and dj < -1e-6 and (not isinf(uj)):
                        max_delta = safe_gap / (-dj)
                        if isinf(lj) or uj - max_delta > lj + 0.5:
                            new_lb = ceil(uj - max_delta)
                            if new_lb > lj + 1e-9 and new_lb <= uj + 1e-9:
                                lb[j] = uj if uj < new_lb else new_lb
                                self.seed_buf[fixed_cnt] = j
                                fixed_cnt += 1

                if fixed_cnt > 0:
                    ok = self._propagate_seeds_c(fixed_cnt, &lb[0], &ub[0], &prop_chg)
                    if ok:
                        for j in range(n):
                            xv = x_lp[j]
                            if xv < lb[j] - 1e-6 or xv > ub[j] + 1e-6:
                                lp_violated = True
                                break

        if fixed_cnt <= 0:
            return True, False, base_bounds
        if not ok:
            return False, False, base_bounds

        # Chain RC-fixed bounds + any propagated bounds
        for k in range(fixed_cnt):
            j = self.seed_buf[k]
            cur = BoundDelta(cur, j, lb[j], ub[j])
        if prop_chg > 0:
            cur = self._chain_changes(cur, prop_chg)
        return True, lp_violated, cur
