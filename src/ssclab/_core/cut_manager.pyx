# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Cutting plane generator, validator, scorer, and filter in Cython:
GMI, MIR, Lifted Knapsack Cover, Clique, and Flow Cover cuts.
"""

from enum import Enum
from libc.math cimport fabs, floor, isinf, rint, sqrt, INFINITY
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memcpy, memset
import time
import numpy as np

from ssclab._core.dual_simplex cimport DualSimplexSolver


cdef signed char ST_BASIC = 0
cdef signed char ST_AT_LOWER = 1
cdef signed char ST_AT_UPPER = 2
cdef signed char ST_FIXED = 3
cdef signed char ST_FREE = 4

cdef signed char VAR_CONTINUOUS = 0
cdef signed char VAR_BINARY = 2


class CutType(Enum):
    GMI = 0
    MIR = 1
    COVER = 2
    CLIQUE = 3
    FLOW_COVER = 4


class Cut:
    """Linear cutting plane: sum_k vals[k] * x[cols[k]] <= rhs."""

    __slots__ = ("cols", "vals", "rhs", "cut_type", "norm", "efficacy")

    def __init__(self, cols, vals, double rhs, cut_type, double norm, double efficacy):
        self.cols = cols
        self.vals = vals
        self.rhs = rhs
        self.cut_type = cut_type
        self.norm = norm
        self.efficacy = efficacy


cdef inline void _sort_cut_cols(int* cols, double* vals, int length) noexcept nogil:
    cdef int i, j, kc
    cdef double kv
    for i in range(1, length):
        kc = cols[i]
        kv = vals[i]
        j = i - 1
        while j >= 0 and cols[j] > kc:
            cols[j + 1] = cols[j]
            vals[j + 1] = vals[j]
            j -= 1
        cols[j + 1] = kc
        vals[j + 1] = kv


cdef inline double _dot_normalized_cuts(
    const int* ca, const double* va, int la,
    const int* cb, const double* vb, int lb,
) noexcept nogil:
    cdef int i = 0, j = 0, a, b
    cdef double dot = 0.0
    while i < la and j < lb:
        a = ca[i]
        b = cb[j]
        if a == b:
            dot += va[i] * vb[j]
            i += 1
            j += 1
        elif a < b:
            i += 1
        else:
            j += 1
    return dot


cdef class CutManager:
    """Generates, validates, scores, and filters GMI, MIR, Cover, Clique, and Flow Cover cuts."""

    cdef object model
    cdef object config
    cdef object conflict_graph
    cdef object vub_map
    cdef object stats

    cdef int num_vars
    cdef int num_rows
    cdef int alpha_cap
    cdef double* alpha_buf
    cdef double* dense_cut
    cdef int* nz_idx
    cdef unsigned char* in_nz
    cdef unsigned char* is_int_row

    def __cinit__(self, model, config, conflict_graph, vub_map, stats):
        cdef int i, k, rlen
        cdef const int[::1] rcols
        cdef const double[::1] rvals
        cdef const signed char[::1] vtype
        cdef const double[::1] rlhs
        cdef const double[::1] rrhs
        cdef bint all_int

        self.model = model
        self.config = config
        self.conflict_graph = conflict_graph
        self.vub_map = vub_map
        self.stats = stats

        self.num_vars = <int>model.num_vars
        self.num_rows = <int>model.num_rows
        self.alpha_cap = self.num_vars + self.num_rows + 2048

        self.alpha_buf = <double*>calloc(self.alpha_cap, sizeof(double))
        self.dense_cut = <double*>calloc(self.num_vars if self.num_vars > 0 else 1, sizeof(double))
        self.nz_idx = <int*>malloc((self.num_vars if self.num_vars > 0 else 1) * sizeof(int))
        self.in_nz = <unsigned char*>calloc(self.num_vars if self.num_vars > 0 else 1, sizeof(unsigned char))
        self.is_int_row = <unsigned char*>calloc(self.num_rows if self.num_rows > 0 else 1, sizeof(unsigned char))
        if (
            self.alpha_buf == NULL
            or self.dense_cut == NULL
            or self.nz_idx == NULL
            or self.in_nz == NULL
            or self.is_int_row == NULL
        ):
            raise MemoryError("Failed to allocate CutManager buffers")

        if self.num_rows > 0 and self.num_vars > 0:
            vtype = model.var_type
            rlhs = model.row_lhs
            rrhs = model.row_rhs
            for i in range(self.num_rows):
                all_int = True
                if (not isinf(rlhs[i])) and fabs(rlhs[i] - rint(rlhs[i])) > 1e-11:
                    all_int = False
                elif (not isinf(rrhs[i])) and fabs(rrhs[i] - rint(rrhs[i])) > 1e-11:
                    all_int = False
                else:
                    cols_arr = model.row_col_idx[i]
                    vals_arr = model.row_val[i]
                    rlen = <int>cols_arr.shape[0]
                    if rlen > 0:
                        rcols = cols_arr
                        rvals = vals_arr
                        for k in range(rlen):
                            if vtype[rcols[k]] == VAR_CONTINUOUS or fabs(rvals[k] - rint(rvals[k])) > 1e-11:
                                all_int = False
                                break
                self.is_int_row[i] = 1 if all_int else 0

    def __dealloc__(self):
        if self.alpha_buf != NULL: free(self.alpha_buf)
        if self.dense_cut != NULL: free(self.dense_cut)
        if self.nz_idx != NULL: free(self.nz_idx)
        if self.in_nz != NULL: free(self.in_nz)
        if self.is_int_row != NULL: free(self.is_int_row)

    cdef void _clear_dense(self, int nz_count) noexcept nogil:
        cdef int k, j
        for k in range(nz_count):
            j = self.nz_idx[k]
            self.dense_cut[j] = 0.0
            self.in_nz[j] = 0

    cdef object _build_validated_cut(
        self, int nz_count, double cut_rhs, object cut_type, const double* x_lp, double min_efficacy
    ):
        cdef int k, j, p, clean_len = 0
        cdef double v, av, max_abs = 0.0, min_abs = INFINITY, norm_sq = 0.0, lhs_val = 0.0
        cdef double norm, inv_norm, norm_rhs, violation, max_ratio
        cdef int[::1] cv
        cdef double[::1] vv

        for k in range(nz_count):
            j = self.nz_idx[k]
            v = self.dense_cut[j]
            av = fabs(v)
            if av > 1e-12:
                if av > max_abs: max_abs = av
                if av < min_abs: min_abs = av
                norm_sq += v * v
                lhs_val += v * x_lp[j]
                clean_len += 1

        if clean_len == 0 or norm_sq <= 1e-24:
            return None
        max_ratio = 1e6 if (cut_type == CutType.FLOW_COVER or cut_type == CutType.MIR) else 1e5
        if max_abs / min_abs > max_ratio:
            return None

        norm = sqrt(norm_sq)
        inv_norm = 1.0 / norm
        norm_rhs = (cut_rhs + 1e-10 * (1.0 + fabs(cut_rhs))) * inv_norm
        violation = lhs_val * inv_norm - norm_rhs
        if violation < min_efficacy:
            return None

        cols_out = np.empty(clean_len, dtype=np.int32)
        vals_out = np.empty(clean_len, dtype=np.float64)
        cv = cols_out
        vv = vals_out
        p = 0
        for k in range(nz_count):
            j = self.nz_idx[k]
            v = self.dense_cut[j]
            if fabs(v) > 1e-12:
                cv[p] = j
                vv[p] = v * inv_norm
                p += 1

        _sort_cut_cols(&cv[0], &vv[0], clean_len)
        return Cut(cols_out, vals_out, norm_rhs, cut_type, 1.0, violation)

    def separate(self, DualSimplexSolver solver, x_lp, node_lb, node_ub, bint is_root):
        t0 = time.perf_counter_ns()
        cdef double[::1] x_arr = np.ascontiguousarray(x_lp, dtype=np.float64)
        cdef double[::1] lb_arr = np.ascontiguousarray(node_lb, dtype=np.float64)
        cdef double[::1] ub_arr = np.ascontiguousarray(node_ub, dtype=np.float64)

        candidates = []
        cdef double min_efficacy = self.config.min_cut_efficacy_root if is_root else self.config.min_cut_efficacy_tree
        cdef int max_cuts = self.config.max_cuts_per_round_root if is_root else self.config.max_cuts_per_round_tree

        if self.num_vars > 0:
            self._generate_gmi_cuts(solver, &x_arr[0], &lb_arr[0], &ub_arr[0], min_efficacy, candidates)
            self._generate_mir_cuts(&x_arr[0], &lb_arr[0], &ub_arr[0], min_efficacy, is_root, candidates)
            self._generate_cover_cuts(&x_arr[0], &lb_arr[0], &ub_arr[0], min_efficacy, candidates)
            if self.conflict_graph is not None and not self.conflict_graph.is_empty:
                self._generate_clique_cuts(&x_arr[0], &lb_arr[0], &ub_arr[0], min_efficacy, candidates)
            if self.vub_map:
                self._generate_flow_cover_cuts(&x_arr[0], &lb_arr[0], &ub_arr[0], min_efficacy, candidates)

        self.stats.cuts_generated += len(candidates)
        selected = self._select_and_filter(candidates, max_cuts, min_efficacy)
        self.stats.cuts_added += len(selected)
        for cut in selected:
            ct = cut.cut_type
            if ct == CutType.GMI:
                self.stats.gmi_cuts += 1
            elif ct == CutType.MIR:
                self.stats.mir_cuts += 1
            elif ct == CutType.COVER:
                self.stats.cover_cuts += 1
            elif ct == CutType.CLIQUE:
                self.stats.clique_cuts += 1
            elif ct == CutType.FLOW_COVER:
                self.stats.flow_cover_cuts += 1

        self.stats.cut_time_nanos += time.perf_counter_ns() - t0
        return selected

    cdef void _generate_gmi_cuts(
        self,
        DualSimplexSolver solver,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        list out,
    ):
        cdef int m = solver.m
        cdef int n = self.num_vars
        cdef int total_cols = n + m
        cdef int gmi_limit = 30
        cdef int generated = 0
        cdef int r, j, t, basic_col, nz_count, row_idx, rlen, col
        cdef double xb, f0, alpha, a_prime, fj, g, cut_rhs, bnd, coeff, sign, c_val
        cdef bint has_free, aborted, u_int
        cdef signed char st
        cdef const signed char[::1] vtype = self.model.var_type
        cdef int* rcols_ptr
        cdef double* rvals_ptr

        if self.alpha_cap < total_cols:
            free(self.alpha_buf)
            self.alpha_cap = total_cols + 512
            self.alpha_buf = <double*>calloc(self.alpha_cap, sizeof(double))

        for r in range(m):
            if generated >= gmi_limit:
                break
            basic_col = solver.basis[r]
            if basic_col >= n or vtype[basic_col] == VAR_CONTINUOUS:
                continue
            xb = solver.xB[r]
            f0 = xb - floor(xb)
            if f0 < 0.02 or f0 > 0.98:
                continue

            with nogil:
                solver.extract_tableau_row_c(r, self.alpha_buf)

            has_free = False
            for j in range(total_cols):
                if solver.var_status[j] == ST_FREE and fabs(self.alpha_buf[j]) > 1e-11:
                    has_free = True
                    break
            if has_free:
                continue

            nz_count = 0
            cut_rhs = -1.0
            aborted = False

            for j in range(total_cols):
                st = solver.var_status[j]
                if st == ST_BASIC or st == ST_FIXED or st == ST_FREE:
                    continue
                alpha = self.alpha_buf[j]
                if fabs(alpha) <= 1e-12:
                    continue

                a_prime = alpha if st == ST_AT_LOWER else -alpha
                if j < n:
                    u_int = vtype[j] != VAR_CONTINUOUS
                else:
                    row_idx = j - n
                    u_int = (self.is_int_row[row_idx] != 0) if row_idx < self.num_rows else False

                if u_int:
                    fj = a_prime - floor(a_prime)
                    if fj <= 1e-12 or fj >= 1.0 - 1e-12:
                        continue
                    g = (fj / f0) if fj <= f0 else ((1.0 - fj) / (1.0 - f0))
                else:
                    g = (a_prime / f0) if a_prime >= 0.0 else (-a_prime / (1.0 - f0))
                if g <= 1e-13:
                    continue

                if j < n:
                    bnd = node_lb[j] if st == ST_AT_LOWER else node_ub[j]
                    if isinf(bnd):
                        aborted = True
                        break
                    coeff = -g if st == ST_AT_LOWER else g
                    if not self.in_nz[j]:
                        self.in_nz[j] = 1
                        self.nz_idx[nz_count] = j
                        nz_count += 1
                        self.dense_cut[j] = coeff
                    else:
                        self.dense_cut[j] += coeff
                    cut_rhs += coeff * bnd
                else:
                    row_idx = j - n
                    bnd = solver.lb[j] if st == ST_AT_LOWER else solver.ub[j]
                    if isinf(bnd):
                        aborted = True
                        break
                    sign = -g if st == ST_AT_LOWER else g
                    rlen = solver.matrix.row_len[row_idx]
                    rcols_ptr = solver.matrix.row_cols[row_idx]
                    rvals_ptr = solver.matrix.row_vals[row_idx]
                    for t in range(rlen):
                        col = rcols_ptr[t]
                        c_val = sign * rvals_ptr[t]
                        if not self.in_nz[col]:
                            self.in_nz[col] = 1
                            self.nz_idx[nz_count] = col
                            nz_count += 1
                            self.dense_cut[col] = c_val
                        else:
                            self.dense_cut[col] += c_val
                    cut_rhs += sign * bnd

            if aborted:
                self._clear_dense(nz_count)
                continue

            cut = self._build_validated_cut(nz_count, cut_rhs, CutType.GMI, x_lp, min_efficacy)
            self._clear_dense(nz_count)
            if cut is not None:
                out.append(cut)
                generated += 1

    cdef void _generate_mir_cuts(
        self,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        bint is_root,
        list out,
    ):
        cdef int i, rlen
        cdef const double[::1] rlhs = self.model.row_lhs
        cdef const double[::1] rrhs = self.model.row_rhs
        cdef const int[::1] rcols
        cdef const double[::1] rvals

        for i in range(self.num_rows):
            cols_arr = self.model.row_col_idx[i]
            vals_arr = self.model.row_val[i]
            rlen = <int>cols_arr.shape[0]
            if rlen < 2 or rlen > 200:
                continue
            rcols = cols_arr
            rvals = vals_arr
            if not isinf(rrhs[i]):
                self._try_mir_on_row(&rcols[0], &rvals[0], rlen, 1.0, rrhs[i], x_lp, node_lb, node_ub, min_efficacy, out)
            if not isinf(rlhs[i]):
                self._try_mir_on_row(&rcols[0], &rvals[0], rlen, -1.0, -rlhs[i], x_lp, node_lb, node_ub, min_efficacy, out)

        if is_root and self.num_rows >= 2 and self.num_vars > 0:
            self._generate_aggregated_mir_cuts(x_lp, node_lb, node_ub, min_efficacy, out)

    cdef void _generate_aggregated_mir_cuts(
        self,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        list out,
    ):
        """Marchand-Wolsey 2-row aggregation + c-MIR at root: cancels active continuous linking variables."""
        cdef const double[::1] rlhs = self.model.row_lhs
        cdef const double[::1] rrhs = self.model.row_rhs
        cdef const signed char[::1] vtype = self.model.var_type
        csr_row_ptr_arr, csr_col_idx_arr, csr_val_arr = self.model.get_csr_arrays()
        csc_col_ptr_arr, csc_col_rows_arr = self.model.get_propagation_csc(self.num_rows, 48)
        if csr_col_idx_arr.shape[0] == 0 or csc_col_rows_arr.shape[0] == 0:
            return

        cdef const int[::1] row_ptr = csr_row_ptr_arr
        cdef const int[::1] col_idx = csr_col_idx_arr
        cdef const double[::1] col_val = csr_val_arr
        cdef const int[::1] csc_ptr = csc_col_ptr_arr
        cdef const int[::1] csc_rows = csc_col_rows_arr

        cdef int m = self.num_rows
        cdef int r1, r2, s1, s2, e1, e2, k, p, q, v, c, agg_len, pairs_tried = 0, max_pairs = 400
        cdef int dir1, dir2, d1_idx, d2_idx
        cdef double act, lhs_r, rhs_r, slack, a1, a2, mult, b1, b2, agg_rhs, val
        cdef int agg_cols[200]
        cdef double agg_vals[200]
        cdef unsigned char* tight_flags = <unsigned char*>calloc(m, sizeof(unsigned char))
        if tight_flags == NULL:
            return

        try:
            # Bit 1: RHS tight (<= rhs), Bit 2: LHS tight (>= lhs, i.e. -row <= -lhs)
            for r1 in range(m):
                s1 = row_ptr[r1]
                e1 = row_ptr[r1 + 1]
                if e1 - s1 < 2 or e1 - s1 > 48:
                    continue
                act = 0.0
                for k in range(s1, e1):
                    act += col_val[k] * x_lp[col_idx[k]]
                rhs_r = rrhs[r1]
                lhs_r = rlhs[r1]
                if not isinf(rhs_r):
                    slack = rhs_r - act
                    if slack <= 1e-3 * (1.0 + fabs(rhs_r)):
                        tight_flags[r1] |= 1
                if not isinf(lhs_r):
                    slack = act - lhs_r
                    if slack <= 1e-3 * (1.0 + fabs(lhs_r)):
                        tight_flags[r1] |= 2

            for r1 in range(m):
                if pairs_tried >= max_pairs:
                    break
                if tight_flags[r1] == 0:
                    continue
                s1 = row_ptr[r1]
                e1 = row_ptr[r1 + 1]
                # Find an active continuous linking variable in r1
                for k in range(s1, e1):
                    if pairs_tried >= max_pairs:
                        break
                    v = col_idx[k]
                    if vtype[v] != VAR_CONTINUOUS:
                        continue
                    if (not isinf(node_lb[v])) and fabs(x_lp[v] - node_lb[v]) <= 1e-6:
                        continue
                    if (not isinf(node_ub[v])) and fabs(node_ub[v] - x_lp[v]) <= 1e-6:
                        continue
                    a1 = col_val[k]
                    if fabs(a1) <= 1e-9:
                        continue

                    # Scan partner rows containing continuous var v
                    for p in range(csc_ptr[v], csc_ptr[v + 1]):
                        if pairs_tried >= max_pairs:
                            break
                        r2 = csc_rows[p]
                        if r2 <= r1 or tight_flags[r2] == 0:
                            continue
                        s2 = row_ptr[r2]
                        e2 = row_ptr[r2 + 1]
                        a2 = 0.0
                        for q in range(s2, e2):
                            if col_idx[q] == v:
                                a2 = col_val[q]
                                break
                        if fabs(a2) <= 1e-9:
                            continue

                        # Try valid (dir1, dir2) sign combinations where mult > 0 cancels v
                        for d1_idx in range(2):
                            if d1_idx == 0:
                                if (tight_flags[r1] & 1) == 0:
                                    continue
                                dir1 = 1
                                b1 = rrhs[r1]
                            else:
                                if (tight_flags[r1] & 2) == 0:
                                    continue
                                dir1 = -1
                                b1 = -rlhs[r1]
                            for d2_idx in range(2):
                                if d2_idx == 0:
                                    if (tight_flags[r2] & 1) == 0:
                                        continue
                                    dir2 = 1
                                    b2 = rrhs[r2]
                                else:
                                    if (tight_flags[r2] & 2) == 0:
                                        continue
                                    dir2 = -1
                                    b2 = -rlhs[r2]
                                mult = -(dir1 * a1) / (dir2 * a2)
                                if mult <= 1e-3 or mult >= 1e3:
                                    continue

                                pairs_tried += 1
                                agg_len = 0
                                for q in range(s1, e1):
                                    c = col_idx[q]
                                    val = dir1 * col_val[q]
                                    if not self.in_nz[c]:
                                        self.in_nz[c] = 1
                                        self.nz_idx[agg_len] = c
                                        agg_len += 1
                                        self.dense_cut[c] = val
                                    else:
                                        self.dense_cut[c] += val
                                for q in range(s2, e2):
                                    c = col_idx[q]
                                    val = mult * dir2 * col_val[q]
                                    if not self.in_nz[c]:
                                        self.in_nz[c] = 1
                                        self.nz_idx[agg_len] = c
                                        agg_len += 1
                                        self.dense_cut[c] = val
                                    else:
                                        self.dense_cut[c] += val

                                # Compact nonzeros into local stack buffer before clearing dense_cut
                                agg_rhs = b1 + mult * b2
                                c = 0
                                for q in range(agg_len):
                                    if fabs(self.dense_cut[self.nz_idx[q]]) > 1e-12:
                                        if c < 200:
                                            agg_cols[c] = self.nz_idx[q]
                                            agg_vals[c] = self.dense_cut[self.nz_idx[q]]
                                        c += 1
                                self._clear_dense(agg_len)

                                if 2 <= c <= 200:
                                    self._try_mir_on_row(
                                        agg_cols, agg_vals, c, 1.0, agg_rhs,
                                        x_lp, node_lb, node_ub, min_efficacy, out
                                    )
                                if pairs_tried >= max_pairs:
                                    break
                            if pairs_tried >= max_pairs:
                                break
        finally:
            free(tight_flags)

    cdef void _try_mir_on_row(
        self,
        const int* cols,
        const double* vals,
        int length,
        double row_sign,
        double rhs,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        list out,
    ):
        cdef int k, s, t, j, js, trials, pass_idx, nz_count
        cdef double b_prime = rhs, a, frac, scale, b_hat, f0, floor_b, one_minus_f0, a_hat, fl, fj, alpha, cut_rhs
        cdef bint fin_lb, fin_ub, has_frac_int = False, dup
        cdef unsigned char complemented[200]
        cdef double tried_scales[6]
        cdef const signed char[::1] vtype = self.model.var_type

        for k in range(length):
            j = cols[k]
            fin_lb = not isinf(node_lb[j])
            fin_ub = not isinf(node_ub[j])
            if (not fin_lb) and (not fin_ub):
                return
            if fin_lb and fin_ub:
                complemented[k] = 1 if (node_ub[j] - x_lp[j]) < (x_lp[j] - node_lb[j]) else 0
            else:
                complemented[k] = 1 if (not fin_lb) else 0
            a = row_sign * vals[k]
            if complemented[k]:
                b_prime -= a * node_ub[j]
            else:
                b_prime -= a * node_lb[j]
            if vtype[j] != VAR_CONTINUOUS:
                frac = x_lp[j] - floor(x_lp[j])
                if 0.02 < frac < 0.98:
                    has_frac_int = True

        if not has_frac_int:
            return

        # Try up to 6 distinct integer scales: pass 0 = fractional integer vars, pass 1 = other integer vars
        trials = 0
        for pass_idx in range(2):
            if trials >= 6:
                break
            for s in range(length):
                if trials >= 6:
                    break
                js = cols[s]
                if vtype[js] == VAR_CONTINUOUS:
                    continue
                frac = x_lp[js] - floor(x_lp[js])
                if pass_idx == 0:
                    if frac <= 0.02 or frac >= 0.98:
                        continue
                else:
                    if 0.02 < frac < 0.98:
                        continue
                scale = fabs(vals[s])
                if scale < 1e-8:
                    continue
                dup = False
                for t in range(trials):
                    if fabs(tried_scales[t] - scale) <= 1e-9 * (1.0 + scale):
                        dup = True
                        break
                if dup:
                    continue
                tried_scales[trials] = scale
                trials += 1

                b_hat = b_prime / scale
                floor_b = floor(b_hat)
                f0 = b_hat - floor_b
                if f0 < 1e-4 or f0 > 1.0 - 1e-4:
                    continue
                one_minus_f0 = 1.0 - f0

                nz_count = 0
                cut_rhs = floor_b

                for k in range(length):
                    j = cols[k]
                    a = (row_sign * vals[k]) * (-1.0 if complemented[k] else 1.0)
                    a_hat = a / scale
                    if vtype[j] != VAR_CONTINUOUS:
                        fl = floor(a_hat)
                        fj = a_hat - fl
                        alpha = fl + ((fj - f0) / one_minus_f0 if fj > f0 else 0.0)
                    else:
                        alpha = (a_hat / one_minus_f0) if a_hat < 0.0 else 0.0
                    if fabs(alpha) <= 1e-13:
                        continue
                    if complemented[k]:
                        if not self.in_nz[j]:
                            self.in_nz[j] = 1
                            self.nz_idx[nz_count] = j
                            nz_count += 1
                            self.dense_cut[j] = -alpha
                        else:
                            self.dense_cut[j] -= alpha
                        cut_rhs -= alpha * node_ub[j]
                    else:
                        if not self.in_nz[j]:
                            self.in_nz[j] = 1
                            self.nz_idx[nz_count] = j
                            nz_count += 1
                            self.dense_cut[j] = alpha
                        else:
                            self.dense_cut[j] += alpha
                        cut_rhs += alpha * node_lb[j]

                cut = self._build_validated_cut(nz_count, cut_rhs, CutType.MIR, x_lp, min_efficacy)
                self._clear_dense(nz_count)
                if cut is not None:
                    out.append(cut)

    cdef void _generate_cover_cuts(
        self,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        list out,
    ):
        cdef int i, rlen
        cdef const double[::1] rlhs = self.model.row_lhs
        cdef const double[::1] rrhs = self.model.row_rhs
        cdef const int[::1] rcols
        cdef const double[::1] rvals

        for i in range(self.num_rows):
            cols_arr = self.model.row_col_idx[i]
            vals_arr = self.model.row_val[i]
            rlen = <int>cols_arr.shape[0]
            if rlen < 3 or rlen > 200:
                continue
            rcols = cols_arr
            rvals = vals_arr
            if not isinf(rrhs[i]):
                self._try_cover_on_row(&rcols[0], &rvals[0], rlen, 1.0, rrhs[i], x_lp, node_lb, node_ub, min_efficacy, out)
            if not isinf(rlhs[i]):
                self._try_cover_on_row(&rcols[0], &rvals[0], rlen, -1.0, -rlhs[i], x_lp, node_lb, node_ub, min_efficacy, out)

    cdef void _try_cover_on_row(
        self,
        const int* cols,
        const double* vals,
        int length,
        double row_sign,
        double rhs,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        list out,
    ):
        cdef int k, j, t, v, bin_count = 0, cover_size = 0, max_val, best_v, ak, nz_count, coeff
        cdef double cap = rhs, a, weight_sum = 0.0, lp_sum = 0.0, wk, limit, cut_rhs, c_val
        cdef int b_cols[200]
        cdef double b_weights[200]
        cdef unsigned char b_comp[200]
        cdef double b_val_lp[200]
        cdef unsigned char in_cover[200]
        cdef int lifted_coeff[200]
        cdef double min_w[61]
        cdef const signed char[::1] vtype = self.model.var_type

        for k in range(length):
            j = cols[k]
            a = row_sign * vals[k]
            if (
                vtype[j] == VAR_BINARY
                and node_lb[j] >= -1e-9
                and node_ub[j] <= 1.0 + 1e-9
                and (node_ub[j] - node_lb[j]) > 0.5
            ):
                if a > 1e-9:
                    b_cols[bin_count] = j
                    b_weights[bin_count] = a
                    b_comp[bin_count] = 0
                    b_val_lp[bin_count] = x_lp[j]
                    bin_count += 1
                elif a < -1e-9:
                    b_cols[bin_count] = j
                    b_weights[bin_count] = -a
                    b_comp[bin_count] = 1
                    b_val_lp[bin_count] = 1.0 - x_lp[j]
                    cap -= a
                    bin_count += 1
            else:
                if a > 0.0:
                    if isinf(node_lb[j]):
                        return
                    cap -= a * node_lb[j]
                elif a < 0.0:
                    if isinf(node_ub[j]):
                        return
                    cap -= a * node_ub[j]

        if bin_count < 3 or cap <= 1e-9:
            return

        order = sorted(range(bin_count), key=lambda idx: (1.0 - b_val_lp[idx]) / b_weights[idx])
        memset(in_cover, 0, bin_count)

        for t in range(bin_count):
            k = order[t]
            in_cover[k] = 1
            weight_sum += b_weights[k]
            lp_sum += b_val_lp[k]
            cover_size += 1
            if weight_sum > cap + 1e-9:
                break
        if weight_sum <= cap + 1e-9:
            return

        for t in range(bin_count - 1, -1, -1):
            k = order[t]
            if in_cover[k] and weight_sum - b_weights[k] > cap + 1e-9:
                in_cover[k] = 0
                weight_sum -= b_weights[k]
                lp_sum -= b_val_lp[k]
                cover_size -= 1

        if cover_size < 2 or lp_sum <= (cover_size - 1) + 1e-4:
            return

        memset(lifted_coeff, 0, bin_count * sizeof(int))
        for k in range(bin_count):
            if in_cover[k]:
                lifted_coeff[k] = 1

        max_val = cover_size - 1
        if max_val <= 60:
            for v in range(max_val + 1):
                min_w[v] = INFINITY
            min_w[0] = 0.0
            for k in range(bin_count):
                if in_cover[k]:
                    wk = b_weights[k]
                    for v in range(max_val, 0, -1):
                        if min_w[v - 1] + wk < min_w[v]:
                            min_w[v] = min_w[v - 1] + wk

            for t in range(bin_count):
                k = order[t]
                if in_cover[k]:
                    continue
                wk = b_weights[k]
                if wk > cap + 1e-9:
                    continue
                best_v = 0
                limit = cap - wk + 1e-9
                for v in range(max_val, -1, -1):
                    if min_w[v] <= limit:
                        best_v = v
                        break
                ak = max_val - best_v
                if ak > 0:
                    lifted_coeff[k] = ak
                    for v in range(max_val, ak - 1, -1):
                        if min_w[v - ak] + wk < min_w[v]:
                            min_w[v] = min_w[v - ak] + wk

        nz_count = 0
        cut_rhs = <double>max_val
        for k in range(bin_count):
            coeff = lifted_coeff[k]
            if coeff == 0:
                continue
            j = b_cols[k]
            c_val = -<double>coeff if b_comp[k] else <double>coeff
            if b_comp[k]:
                cut_rhs -= coeff
            if not self.in_nz[j]:
                self.in_nz[j] = 1
                self.nz_idx[nz_count] = j
                nz_count += 1
                self.dense_cut[j] = c_val
            else:
                self.dense_cut[j] += c_val

        cut = self._build_validated_cut(nz_count, cut_rhs, CutType.COVER, x_lp, min_efficacy)
        self._clear_dense(nz_count)
        if cut is not None:
            out.append(cut)

    cdef void _generate_clique_cuts(
        self,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        list out,
    ):
        cdef int j, s, tries, seed, cand, var, lit, nz_count
        cdef double x, total, cut_rhs, coeff
        cdef bint all_conflict, comp
        cdef const signed char[::1] vtype = self.model.var_type

        frac_lits = []
        for j in range(self.num_vars):
            if vtype[j] != VAR_BINARY or (node_ub[j] - node_lb[j]) < 0.5:
                continue
            x = x_lp[j]
            if 1e-4 < x < 1.0 - 1e-4:
                frac_lits.append(2 * j)
                frac_lits.append(2 * j + 1)
        if len(frac_lits) < 2:
            return

        frac_lits.sort(key=lambda l: (x_lp[l >> 1] if (l & 1) == 0 else (1.0 - x_lp[l >> 1])), reverse=True)
        tries = <int>len(frac_lits) if len(frac_lits) < 20 else 20

        for s in range(tries):
            seed = frac_lits[s]
            clique = [seed]
            total = x_lp[seed >> 1] if (seed & 1) == 0 else (1.0 - x_lp[seed >> 1])

            nb = list(self.conflict_graph.get_neighbors(seed))
            nb.sort(key=lambda l: (x_lp[l >> 1] if (l & 1) == 0 else (1.0 - x_lp[l >> 1])), reverse=True)

            for cand in nb:
                var = cand >> 1
                if (node_ub[var] - node_lb[var]) < 0.5:
                    continue
                val_c = x_lp[var] if (cand & 1) == 0 else (1.0 - x_lp[var])
                if val_c <= 1e-6:
                    continue
                all_conflict = True
                for existing in clique:
                    if not self.conflict_graph.are_conflicting(cand, existing):
                        all_conflict = False
                        break
                if all_conflict:
                    clique.append(cand)
                    total += val_c

            if len(clique) >= 2 and total > 1.0 + 1e-4:
                nz_count = 0
                cut_rhs = 1.0
                for lit in clique:
                    var = lit >> 1
                    comp = (lit & 1) == 1
                    coeff = -1.0 if comp else 1.0
                    if comp:
                        cut_rhs -= 1.0
                    if not self.in_nz[var]:
                        self.in_nz[var] = 1
                        self.nz_idx[nz_count] = var
                        nz_count += 1
                        self.dense_cut[var] = coeff
                    else:
                        self.dense_cut[var] += coeff
                cut = self._build_validated_cut(nz_count, cut_rhs, CutType.CLIQUE, x_lp, min_efficacy)
                self._clear_dense(nz_count)
                if cut is not None:
                    out.append(cut)

    cdef void _generate_flow_cover_cuts(
        self,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        list out,
    ):
        cdef int i, rlen
        cdef const double[::1] rlhs = self.model.row_lhs
        cdef const double[::1] rrhs = self.model.row_rhs
        cdef const int[::1] rcols
        cdef const double[::1] rvals

        for i in range(self.num_rows):
            cols_arr = self.model.row_col_idx[i]
            vals_arr = self.model.row_val[i]
            rlen = <int>cols_arr.shape[0]
            if rlen < 3 or rlen > 150:
                continue
            rcols = cols_arr
            rvals = vals_arr
            if not isinf(rrhs[i]):
                self._try_flow_cover_on_row(&rcols[0], &rvals[0], rlen, 1.0, rrhs[i], x_lp, node_lb, node_ub, min_efficacy, out)
            if not isinf(rlhs[i]):
                self._try_flow_cover_on_row(&rcols[0], &rvals[0], rlen, -1.0, -rlhs[i], x_lp, node_lb, node_ub, min_efficacy, out)

    cdef void _try_flow_cover_on_row(
        self,
        const int* cols,
        const double* vals,
        int length,
        double row_sign,
        double rhs,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        list out,
    ):
        """Generalized minimal Flow Cover (C+ / N-): keeps nonnegative outflow terms (a < 0) on LHS even if ub = +inf."""
        cdef int k, j, z, nz_count, idx_pos
        cdef double a, adj_rhs = rhs, m_sum = 0.0, mj, lam, coeff_z, cut_rhs

        flow_idx = []
        neg_terms = []
        for k in range(length):
            j = cols[k]
            a = row_sign * vals[k]
            vub = self.vub_map.get(j)
            if (
                a > 1e-9
                and vub is not None
                and node_lb[j] >= -1e-9
                and node_lb[vub.bin_var] >= -1e-9
                and node_ub[vub.bin_var] <= 1.0 + 1e-9
            ):
                flow_idx.append(k)
            elif a < -1e-9:
                if node_lb[j] >= -1e-9:
                    # Outflow term a * x_j <= 0: keep directly on LHS (valid even when node_ub[j] == +inf)
                    neg_terms.append(k)
                elif not isinf(node_ub[j]):
                    adj_rhs -= a * node_ub[j]
                elif vub is not None and node_ub[vub.bin_var] <= 1.0 + 1e-9:
                    adj_rhs -= a * vub.coeff
                else:
                    return
            else:
                if a > 0.0:
                    if isinf(node_lb[j]):
                        return
                    adj_rhs -= a * node_lb[j]

        if len(flow_idx) < 2 or adj_rhs <= 1e-9:
            return

        flow_idx.sort(key=lambda idx: x_lp[self.vub_map[cols[idx]].bin_var], reverse=True)

        cover = []
        for k in flow_idx:
            j = cols[k]
            a = row_sign * vals[k]
            mj = a * self.vub_map[j].coeff
            cover.append(k)
            m_sum += mj
            if m_sum > adj_rhs + 1e-6:
                break

        if m_sum <= adj_rhs + 1e-6:
            return

        # Minimalize cover so m_j >= lam holds for every j in C+ (soundness guarantee)
        for idx_pos in range(len(cover) - 1, -1, -1):
            k = cover[idx_pos]
            j = cols[k]
            a = row_sign * vals[k]
            mj = a * self.vub_map[j].coeff
            if m_sum - mj > adj_rhs + 1e-6:
                cover.pop(idx_pos)
                m_sum -= mj

        lam = m_sum - adj_rhs
        if lam <= 1e-6 or len(cover) < 2:
            return

        nz_count = 0
        cut_rhs = adj_rhs
        for k in cover:
            j = cols[k]
            a = row_sign * vals[k]
            vub = self.vub_map[j]
            mj = a * vub.coeff
            coeff_z = (mj - lam) if mj > lam else 0.0
            if not self.in_nz[j]:
                self.in_nz[j] = 1
                self.nz_idx[nz_count] = j
                nz_count += 1
                self.dense_cut[j] = a
            else:
                self.dense_cut[j] += a
            if coeff_z > 1e-12:
                z = vub.bin_var
                if not self.in_nz[z]:
                    self.in_nz[z] = 1
                    self.nz_idx[nz_count] = z
                    nz_count += 1
                    self.dense_cut[z] = -coeff_z
                else:
                    self.dense_cut[z] -= coeff_z
                cut_rhs -= coeff_z

        for k in neg_terms:
            j = cols[k]
            a = row_sign * vals[k]
            if not self.in_nz[j]:
                self.in_nz[j] = 1
                self.nz_idx[nz_count] = j
                nz_count += 1
                self.dense_cut[j] = a
            else:
                self.dense_cut[j] += a

        cut = self._build_validated_cut(nz_count, cut_rhs, CutType.FLOW_COVER, x_lp, min_efficacy)
        self._clear_dense(nz_count)
        if cut is not None:
            out.append(cut)

    cdef double _score_cut(self, cut, double obj_norm):
        cdef const int[::1] cols = cut.cols
        cdef const double[::1] vals = cut.vals
        cdef const double[::1] obj = self.model.obj
        cdef const signed char[::1] vtype = self.model.var_type
        cdef int k, clen = <int>cols.shape[0], int_cnt = 0, j
        cdef double dot = 0.0, obj_par = 0.0, int_support

        if obj_norm > 1e-12:
            for k in range(clen):
                j = cols[k]
                dot += vals[k] * obj[j]
                if vtype[j] != VAR_CONTINUOUS:
                    int_cnt += 1
            obj_par = fabs(dot) / obj_norm
        else:
            for k in range(clen):
                if vtype[cols[k]] != VAR_CONTINUOUS:
                    int_cnt += 1

        int_support = (<double>int_cnt) / (clen if clen > 1 else 1)
        return (<double>cut.efficacy) + 0.1 * obj_par + 0.05 * int_support

    cdef list _select_and_filter(self, list candidates, int max_cuts, double min_efficacy):
        cdef int max_allowed_density, max_gmi_nnz, k, clen
        cdef double obj_norm, cos_val, max_par = self.config.max_cut_parallelism
        cdef const int[::1] ca
        cdef const double[::1] va
        cdef const int[::1] cb
        cdef const double[::1] vb
        cdef bint too_parallel

        if not candidates:
            return []

        max_allowed_density = <int>(0.35 * self.num_vars)
        if max_allowed_density < 50:
            max_allowed_density = 50

        max_gmi_nnz = <int>(0.25 * self.num_vars)
        if max_gmi_nnz < 30:
            max_gmi_nnz = 30
        elif max_gmi_nnz > 80:
            max_gmi_nnz = 80

        filtered = []
        for c in candidates:
            if c.efficacy < min_efficacy:
                continue
            clen = <int>len(c.cols)
            if c.cut_type == CutType.GMI:
                if clen > 120 or (clen > max_gmi_nnz and c.efficacy < 0.25):
                    continue
            elif clen > max_allowed_density and c.efficacy < 0.05:
                continue
            filtered.append(c)
        if not filtered:
            return []

        obj_norm = float(np.linalg.norm(self.model.obj)) if self.num_vars > 0 else 0.0
        filtered.sort(key=lambda c: self._score_cut(c, obj_norm), reverse=True)

        accepted = []
        for c in filtered:
            if len(accepted) >= max_cuts:
                break
            ca = c.cols
            va = c.vals
            too_parallel = False
            for acc in accepted:
                cb = acc.cols
                vb = acc.vals
                cos_val = fabs(_dot_normalized_cuts(&ca[0], &va[0], <int>ca.shape[0], &cb[0], &vb[0], <int>cb.shape[0]))
                if cos_val > max_par:
                    too_parallel = True
                    break
            if not too_parallel:
                accepted.append(c)

        return accepted
