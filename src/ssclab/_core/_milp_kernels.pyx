# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""High-performance Cython nogil kernels for MILP hot paths:
- Feasibility verification (bounds, semicontinuous, integrality, CSR row activities)
- Integer snapping and presolve solution unmapping
- Variable lock computation and nearest / lock-guided rounding heuristics
- Branching candidate collection and pseudo-cost scoring
- Fixed-integer polishing bound construction
"""

from libc.math cimport fabs, floor, ceil, rint, isnan, isinf
from libc.stdlib cimport malloc, free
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


def is_discrete_feasible_fast(
    double[::1] x,
    signed char[::1] var_type,
    unsigned char[::1] is_semicont,
    double[::1] semi_lower,
    int num_vars,
    double p_tol,
    double i_tol,
) -> bool:
    cdef int j
    cdef double v
    cdef signed char vt
    cdef bint ok = True
    with nogil:
        for j in range(num_vars):
            v = x[j]
            vt = var_type[j]
            if vt == VAR_BINARY:
                if fabs(v) > i_tol and fabs(v - 1.0) > i_tol:
                    ok = False
                    break
            elif vt == VAR_INTEGER:
                if fabs(v - rint(v)) > i_tol:
                    ok = False
                    break
            if is_semicont[j] != 0:
                if v > p_tol and v < semi_lower[j] - p_tol:
                    ok = False
                    break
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
            v = x_lp[j]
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
