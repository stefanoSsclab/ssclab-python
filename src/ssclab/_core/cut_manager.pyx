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


class _LotSizingRow:
    __slots__ = ("row_idx", "s_next", "vub_cols", "vub_coeffs", "pos_cols", "pos_coeffs", "demand")

    def __init__(self, int row_idx, int s_next, list vub_cols, list vub_coeffs, list pos_cols, list pos_coeffs, double demand):
        self.row_idx = row_idx
        self.s_next = s_next
        self.vub_cols = vub_cols
        self.vub_coeffs = vub_coeffs
        self.pos_cols = pos_cols
        self.pos_coeffs = pos_coeffs
        self.demand = demand


class _LotSizingChain:
    __slots__ = ("rows", "link_stock")

    def __init__(self, list rows, list link_stock):
        self.rows = rows
        self.link_stock = link_stock


cdef class CutManager:
    """Generates, validates, scores, and filters GMI, MIR, Cover, Clique, Flow Cover, and Lot-Sizing cuts."""

    cdef object model
    cdef object config
    cdef object conflict_graph
    cdef object vub_map
    cdef object stats
    cdef list lot_sizing_chains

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
        self.lot_sizing_chains = []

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
            if self.vub_map:
                self.lot_sizing_chains = self._detect_lot_sizing_chains()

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
                if self.lot_sizing_chains:
                    self._generate_lot_sizing_cuts(&x_arr[0], &lb_arr[0], &ub_arr[0], min_efficacy, candidates)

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
        cdef bint has_vubs = bool(self.vub_map)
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
                if has_vubs:
                    self._try_vub_mir_on_row(&rcols[0], &rvals[0], rlen, 1.0, rrhs[i], x_lp, node_lb, node_ub, min_efficacy, out)
            if not isinf(rlhs[i]):
                self._try_mir_on_row(&rcols[0], &rvals[0], rlen, -1.0, -rlhs[i], x_lp, node_lb, node_ub, min_efficacy, out)
                if has_vubs:
                    self._try_vub_mir_on_row(&rcols[0], &rvals[0], rlen, -1.0, -rlhs[i], x_lp, node_lb, node_ub, min_efficacy, out)

        if is_root and self.num_rows >= 2 and self.num_vars > 0:
            self._generate_aggregated_mir_cuts(x_lp, node_lb, node_ub, min_efficacy, out)
            if has_vubs:
                self._generate_path_flow_mir_cuts(x_lp, node_lb, node_ub, min_efficacy, out)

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
                                    if self.vub_map:
                                        self._try_vub_mir_on_row(
                                            agg_cols, agg_vals, c, 1.0, agg_rhs,
                                            x_lp, node_lb, node_ub, min_efficacy, out
                                        )
                                if pairs_tried >= max_pairs:
                                    break
                            if pairs_tried >= max_pairs:
                                break
        finally:
            free(tight_flags)

    cdef void _generate_path_flow_mir_cuts(
        self,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        list out,
    ):
        """Multi-row flow/inventory path aggregation + VUB-MIR / Flow Cover at root."""
        cdef int m = self.num_rows
        cdef int n = self.num_vars
        if m < 2 or m > 3000 or n <= 0 or not self.vub_map:
            return

        cdef const double[::1] rlhs = self.model.row_lhs
        cdef const double[::1] rrhs = self.model.row_rhs
        cdef const signed char[::1] vtype = self.model.var_type
        csr_row_ptr_arr, csr_col_idx_arr, csr_val_arr = self.model.get_csr_arrays()
        csc_col_ptr_arr, csc_col_rows_arr = self.model.get_propagation_csc(m, 48)
        if csr_col_idx_arr.shape[0] == 0 or csc_col_rows_arr.shape[0] == 0:
            return

        cdef const int[::1] row_ptr = csr_row_ptr_arr
        cdef const int[::1] col_idx = csr_col_idx_arr
        cdef const double[::1] col_val = csr_val_arr
        cdef const int[::1] csc_ptr = csc_col_ptr_arr
        cdef const int[::1] csc_rows = csc_col_rows_arr

        cdef unsigned char* is_vub_row = <unsigned char*>calloc(m, sizeof(unsigned char))
        cdef unsigned char* tight_flags = <unsigned char*>calloc(m, sizeof(unsigned char))
        cdef double* agg_dense = <double*>calloc(n, sizeof(double))
        cdef int* agg_idx = <int*>malloc(n * sizeof(int))
        cdef unsigned char* agg_in = <unsigned char*>calloc(n, sizeof(unsigned char))
        cdef int* row_stamp = <int*>calloc(m, sizeof(int))
        if (
            is_vub_row == NULL or tight_flags == NULL or agg_dense == NULL
            or agg_idx == NULL or agg_in == NULL or row_stamp == NULL
        ):
            if is_vub_row != NULL: free(is_vub_row)
            if tight_flags != NULL: free(tight_flags)
            if agg_dense != NULL: free(agg_dense)
            if agg_idx != NULL: free(agg_idx)
            if agg_in != NULL: free(agg_in)
            if row_stamp != NULL: free(row_stamp)
            return

        cdef int r1, r2, s1, e1, s2, e2, k, p, q, t, step, pass_sign
        cdef int cnt, clean, col, j, link_var, chosen_r2, cur_stamp = 0
        cdef int total_steps = 0, max_total_steps = 5000, max_path_len = 12
        cdef bint b0, b1
        cdef double act, slack, s1_val, agg_rhs, a, prio, best_prio
        cdef double a1, raw_a2, s2_val, b2_val, mult, chosen_s2, chosen_b2, chosen_mult, add_v, val
        cdef int a_cols[64]
        cdef double a_vals[64]

        try:
            for r1 in range(m):
                s1 = row_ptr[r1]
                e1 = row_ptr[r1 + 1]
                if e1 - s1 < 2 or e1 - s1 > 48:
                    continue
                if e1 - s1 == 2:
                    b0 = (vtype[col_idx[s1]] == VAR_BINARY)
                    b1 = (vtype[col_idx[s1 + 1]] == VAR_BINARY)
                    if b0 != b1:
                        is_vub_row[r1] = 1
                        continue
                act = 0.0
                for k in range(s1, e1):
                    act += col_val[k] * x_lp[col_idx[k]]
                if not isinf(rrhs[r1]):
                    slack = rrhs[r1] - act
                    if slack >= -1e-4 * (1.0 + fabs(rrhs[r1])) and slack <= 1e-3 * (1.0 + fabs(rrhs[r1])):
                        tight_flags[r1] |= 1
                if not isinf(rlhs[r1]):
                    slack = act - rlhs[r1]
                    if slack >= -1e-4 * (1.0 + fabs(rlhs[r1])) and slack <= 1e-3 * (1.0 + fabs(rlhs[r1])):
                        tight_flags[r1] |= 2

            for r1 in range(m):
                if total_steps >= max_total_steps:
                    break
                if is_vub_row[r1] or tight_flags[r1] == 0:
                    continue
                s1 = row_ptr[r1]
                e1 = row_ptr[r1 + 1]

                for pass_sign in range(2):
                    if total_steps >= max_total_steps:
                        break
                    if pass_sign == 0:
                        if (tight_flags[r1] & 1) == 0:
                            continue
                        s1_val = 1.0
                        agg_rhs = rrhs[r1]
                    else:
                        if (tight_flags[r1] & 2) == 0:
                            continue
                        s1_val = -1.0
                        agg_rhs = -rlhs[r1]

                    cur_stamp += 1
                    row_stamp[r1] = cur_stamp
                    cnt = 0
                    for k in range(s1, e1):
                        col = col_idx[k]
                        agg_in[col] = 1
                        agg_idx[cnt] = col
                        cnt += 1
                        agg_dense[col] = s1_val * col_val[k]

                    for step in range(max_path_len):
                        if total_steps >= max_total_steps:
                            break
                        link_var = -1
                        best_prio = -1.0
                        for p in range(cnt):
                            j = agg_idx[p]
                            if vtype[j] != VAR_CONTINUOUS:
                                continue
                            a = agg_dense[j]
                            if a >= -1e-9:
                                continue
                            if j not in self.vub_map:
                                prio = 100.0 + fabs(x_lp[j])
                            elif isinf(node_lb[j]) or x_lp[j] > node_lb[j] + 1e-5:
                                prio = 1.0 + x_lp[j]
                            else:
                                continue
                            if prio > best_prio:
                                best_prio = prio
                                link_var = j
                        if link_var < 0:
                            break

                        a1 = agg_dense[link_var]
                        chosen_r2 = -1
                        chosen_s2 = 0.0
                        chosen_b2 = 0.0
                        chosen_mult = 0.0
                        for t in range(csc_ptr[link_var], csc_ptr[link_var + 1]):
                            r2 = csc_rows[t]
                            if r2 >= m or is_vub_row[r2] or row_stamp[r2] == cur_stamp or tight_flags[r2] == 0:
                                continue
                            s2 = row_ptr[r2]
                            e2 = row_ptr[r2 + 1]
                            raw_a2 = 0.0
                            for q in range(s2, e2):
                                if col_idx[q] == link_var:
                                    raw_a2 = col_val[q]
                                    break
                            if fabs(raw_a2) <= 1e-9:
                                continue
                            if a1 * raw_a2 < 0.0:
                                if (tight_flags[r2] & 1) == 0:
                                    continue
                                s2_val = 1.0
                                b2_val = rrhs[r2]
                            else:
                                if (tight_flags[r2] & 2) == 0:
                                    continue
                                s2_val = -1.0
                                b2_val = -rlhs[r2]
                            mult = -a1 / (s2_val * raw_a2)
                            if 1e-3 <= mult <= 1e3:
                                chosen_r2 = r2
                                chosen_s2 = s2_val
                                chosen_b2 = b2_val
                                chosen_mult = mult
                                break
                        if chosen_r2 < 0:
                            break

                        row_stamp[chosen_r2] = cur_stamp
                        s2 = row_ptr[chosen_r2]
                        e2 = row_ptr[chosen_r2 + 1]
                        for q in range(s2, e2):
                            col = col_idx[q]
                            add_v = chosen_mult * chosen_s2 * col_val[q]
                            if not agg_in[col]:
                                agg_in[col] = 1
                                agg_idx[cnt] = col
                                cnt += 1
                                agg_dense[col] = add_v
                            else:
                                agg_dense[col] += add_v
                        agg_rhs += chosen_mult * chosen_b2

                        clean = 0
                        for p in range(cnt):
                            if fabs(agg_dense[agg_idx[p]]) > 1e-11:
                                clean += 1
                        if clean < 2 or clean > 64:
                            break

                        q = 0
                        for p in range(cnt):
                            col = agg_idx[p]
                            val = agg_dense[col]
                            if fabs(val) > 1e-11:
                                a_cols[q] = col
                                a_vals[q] = val
                                q += 1
                        total_steps += 1
                        self._try_vub_mir_on_row(a_cols, a_vals, clean, 1.0, agg_rhs, x_lp, node_lb, node_ub, min_efficacy, out)
                        self._try_reverse_flow_cover_on_row(a_cols, a_vals, clean, 1.0, agg_rhs, x_lp, node_lb, node_ub, min_efficacy, out)
                        self._try_flow_cover_on_row(a_cols, a_vals, clean, 1.0, agg_rhs, x_lp, node_lb, node_ub, min_efficacy, out)

                    for p in range(cnt):
                        col = agg_idx[p]
                        agg_dense[col] = 0.0
                        agg_in[col] = 0
        finally:
            free(is_vub_row)
            free(tight_flags)
            free(agg_dense)
            free(agg_idx)
            free(agg_in)
            free(row_stamp)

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

    cdef void _try_vub_mir_on_row(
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
        """Exact Marchand-Wolsey bound-substitution c-MIR using VUBs (x_j = c_j * z_j - s_j, s_j >= 0)."""
        cdef int k, p, t, j, z, pos, pass_idx, trials, nz_count
        cdef int int_count = 0, cont_count = 0, vub_sub_count = 0
        cdef double a, b_prime = rhs, c_eff, s_lb, s_ub, s_vub, az, max_neg_scale = 0.0
        cdef double sc, frac, scale, b_hat, floor_b, f0, one_minus_f0, a_sh, a_hat, fl, fj, alpha, alpha_s, cz, cx, cut_rhs
        cdef bint any_vub = False, use_vub, fin_lb, fin_ub, comp, has_frac_int = False, is_frac, dup
        cdef const signed char[::1] vtype = self.model.var_type

        cdef int int_cols[200]
        cdef double int_vals[200]
        cdef unsigned char int_comp[200]
        cdef double int_shifted_a[200]

        cdef int cont_cols[200]
        cdef double cont_vals[200]
        cdef unsigned char cont_comp[200]

        cdef int vub_cont_col[200]
        cdef int vub_bin_col[200]
        cdef double vub_coeff[200]
        cdef double vub_slack_a[200]
        cdef double tried_scales[8]

        if length <= 0 or length > 200:
            return

        for k in range(length):
            j = cols[k]
            if vtype[j] == VAR_CONTINUOUS and j in self.vub_map:
                any_vub = True
                break
        if not any_vub:
            return

        for k in range(length):
            j = cols[k]
            a = row_sign * vals[k]
            if fabs(a) <= 1e-13:
                continue
            if vtype[j] != VAR_CONTINUOUS:
                pos = -1
                for p in range(int_count):
                    if int_cols[p] == j:
                        pos = p
                        break
                if pos >= 0:
                    int_vals[pos] += a
                else:
                    int_cols[int_count] = j
                    int_vals[int_count] = a
                    int_count += 1
                continue

            vub = self.vub_map.get(j)
            use_vub = False
            c_eff = 0.0
            if (
                vub is not None
                and fabs(<double>vub.constant) <= 1e-9
                and <double>vub.coeff > 1e-12
                and node_lb[j] >= -1e-9
                and node_lb[<int>vub.bin_var] >= -1e-9
                and node_ub[<int>vub.bin_var] <= 1.0 + 1e-9
            ):
                c_eff = <double>vub.coeff
                if (not isinf(node_ub[j])) and node_ub[j] < c_eff:
                    c_eff = node_ub[j]
                if c_eff > 1e-12:
                    s_lb = x_lp[j] - node_lb[j]
                    s_ub = INFINITY if isinf(node_ub[j]) else (node_ub[j] - x_lp[j])
                    s_vub = c_eff * x_lp[<int>vub.bin_var] - x_lp[j]
                    if s_vub < 0.0:
                        s_vub = 0.0
                    if a < 0.0:
                        if s_vub <= s_lb + 1e-6 and s_vub <= s_ub + 1e-6:
                            use_vub = True
                    else:
                        if s_vub < s_lb - 1e-6 and s_vub < s_ub - 1e-6:
                            use_vub = True

            if use_vub:
                z = <int>vub.bin_var
                az = a * c_eff
                pos = -1
                for p in range(int_count):
                    if int_cols[p] == z:
                        pos = p
                        break
                if pos >= 0:
                    int_vals[pos] += az
                else:
                    int_cols[int_count] = z
                    int_vals[int_count] = az
                    int_count += 1
                vub_cont_col[vub_sub_count] = j
                vub_bin_col[vub_sub_count] = z
                vub_coeff[vub_sub_count] = c_eff
                vub_slack_a[vub_sub_count] = -a
                vub_sub_count += 1
            else:
                fin_lb = not isinf(node_lb[j])
                fin_ub = not isinf(node_ub[j])
                if (not fin_lb) and (not fin_ub):
                    return
                if fin_lb and fin_ub:
                    comp = (node_ub[j] - x_lp[j]) < (x_lp[j] - node_lb[j])
                else:
                    comp = not fin_lb
                if comp:
                    b_prime -= a * node_ub[j]
                else:
                    b_prime -= a * node_lb[j]
                cont_cols[cont_count] = j
                cont_vals[cont_count] = -a if comp else a
                cont_comp[cont_count] = 1 if comp else 0
                cont_count += 1

        if vub_sub_count == 0 or int_count == 0:
            return

        for p in range(int_count):
            j = int_cols[p]
            a = int_vals[p]
            if fabs(a) <= 1e-13:
                int_shifted_a[p] = 0.0
                int_comp[p] = 0
                continue
            fin_lb = not isinf(node_lb[j])
            fin_ub = not isinf(node_ub[j])
            if (not fin_lb) and (not fin_ub):
                return
            if fin_lb and fin_ub:
                comp = (node_ub[j] - x_lp[j]) < (x_lp[j] - node_lb[j])
            else:
                comp = not fin_lb
            int_comp[p] = 1 if comp else 0
            if comp:
                b_prime -= a * node_ub[j]
                int_shifted_a[p] = -a
            else:
                b_prime -= a * node_lb[j]
                int_shifted_a[p] = a
            if int_shifted_a[p] < -1e-12 and -int_shifted_a[p] > max_neg_scale:
                max_neg_scale = -int_shifted_a[p]
            frac = x_lp[j] - floor(x_lp[j])
            if 1e-5 < frac < 1.0 - 1e-5:
                has_frac_int = True

        if not has_frac_int:
            return

        trials = 0
        if b_prime < -1e-7 and max_neg_scale > 1e-8:
            tried_scales[trials] = max_neg_scale
            trials += 1

        for pass_idx in range(2):
            if trials >= 8:
                break
            for p in range(int_count):
                if trials >= 8:
                    break
                sc = fabs(int_shifted_a[p])
                if sc < 1e-8:
                    continue
                j = int_cols[p]
                frac = x_lp[j] - floor(x_lp[j])
                is_frac = (1e-5 < frac < 1.0 - 1e-5)
                if (pass_idx == 0) != is_frac:
                    continue
                dup = False
                for t in range(trials):
                    if fabs(tried_scales[t] - sc) <= 1e-9 * sc:
                        dup = True
                        break
                if not dup:
                    tried_scales[trials] = sc
                    trials += 1

        for t in range(trials):
            scale = tried_scales[t]
            b_hat = b_prime / scale
            floor_b = floor(b_hat)
            f0 = b_hat - floor_b
            if f0 < 1e-6 or f0 > 1.0 - 1e-6:
                continue
            one_minus_f0 = 1.0 - f0

            nz_count = 0
            cut_rhs = floor_b

            # 1) Integer/binary terms
            for p in range(int_count):
                a_sh = int_shifted_a[p]
                if fabs(a_sh) <= 1e-13:
                    continue
                a_hat = a_sh / scale
                fl = floor(a_hat)
                fj = a_hat - fl
                alpha = fl + ((fj - f0) / one_minus_f0 if fj > f0 else 0.0)
                if fabs(alpha) <= 1e-13:
                    continue
                j = int_cols[p]
                if int_comp[p]:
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

            # 2) Non-VUB continuous terms
            for p in range(cont_count):
                a_hat = cont_vals[p] / scale
                if a_hat >= 0.0:
                    continue
                alpha = a_hat / one_minus_f0
                if fabs(alpha) <= 1e-13:
                    continue
                j = cont_cols[p]
                if cont_comp[p]:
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

            # 3) VUB slack terms s_j = c_j * z_j - x_j >= 0
            for p in range(vub_sub_count):
                a_hat = vub_slack_a[p] / scale
                if a_hat >= 0.0:
                    continue
                alpha_s = a_hat / one_minus_f0
                if fabs(alpha_s) <= 1e-13:
                    continue
                z = vub_bin_col[p]
                cz = alpha_s * vub_coeff[p]
                if not self.in_nz[z]:
                    self.in_nz[z] = 1
                    self.nz_idx[nz_count] = z
                    nz_count += 1
                    self.dense_cut[z] = cz
                else:
                    self.dense_cut[z] += cz
                j = vub_cont_col[p]
                cx = -alpha_s
                if not self.in_nz[j]:
                    self.in_nz[j] = 1
                    self.nz_idx[nz_count] = j
                    nz_count += 1
                    self.dense_cut[j] = cx
                else:
                    self.dense_cut[j] += cx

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
            if rlen < 2 or rlen > 150:
                continue
            rcols = cols_arr
            rvals = vals_arr
            if not isinf(rrhs[i]):
                self._try_flow_cover_on_row(&rcols[0], &rvals[0], rlen, 1.0, rrhs[i], x_lp, node_lb, node_ub, min_efficacy, out)
                self._try_reverse_flow_cover_on_row(&rcols[0], &rvals[0], rlen, 1.0, rrhs[i], x_lp, node_lb, node_ub, min_efficacy, out)
            if not isinf(rlhs[i]):
                self._try_flow_cover_on_row(&rcols[0], &rvals[0], rlen, -1.0, -rlhs[i], x_lp, node_lb, node_ub, min_efficacy, out)
                self._try_reverse_flow_cover_on_row(&rcols[0], &rvals[0], rlen, -1.0, -rlhs[i], x_lp, node_lb, node_ub, min_efficacy, out)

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
        """Generalized minimal Flow Cover (C+ / N-) + single-arc Big-M flow covers."""
        cdef int k, j, z, nz_count, idx_pos, single_emitted = 0, nk, nj
        cdef double a, adj_rhs = rhs, m_sum = 0.0, mj, lam, coeff_z, cut_rhs, u_eff, neg_lp_sum = 0.0, lhs_check, na

        flow_idx = []
        neg_terms = []
        for k in range(length):
            j = cols[k]
            a = row_sign * vals[k]
            vub = self.vub_map.get(j)
            if (
                a > 1e-9
                and vub is not None
                and fabs(<double>vub.constant) <= 1e-9
                and node_lb[j] >= -1e-9
                and node_lb[<int>vub.bin_var] >= -1e-9
                and node_ub[<int>vub.bin_var] <= 1.0 + 1e-9
            ):
                flow_idx.append(k)
            elif a > 0.0:
                if isinf(node_lb[j]):
                    return
                adj_rhs -= a * node_lb[j]
            elif a < 0.0:
                if node_lb[j] >= -1e-9:
                    neg_terms.append(k)
                elif not isinf(node_ub[j]):
                    adj_rhs -= a * node_ub[j]
                elif vub is not None and node_ub[<int>vub.bin_var] <= 1.0 + 1e-9:
                    adj_rhs -= a * (<double>vub.coeff)
                else:
                    return

        if not flow_idx or adj_rhs <= 1e-9:
            return

        # Single-arc Big-M flow covers: a_j * x_j - adj_rhs * z_j + sum_{N-} a_k x_k <= 0
        for nk in neg_terms:
            neg_lp_sum += (row_sign * vals[nk]) * x_lp[cols[nk]]

        for k in flow_idx:
            if single_emitted >= 4:
                break
            j = cols[k]
            a = row_sign * vals[k]
            vub = self.vub_map[j]
            u_eff = <double>vub.coeff
            if (not isinf(node_ub[j])) and node_ub[j] < u_eff:
                u_eff = node_ub[j]
            mj = a * u_eff
            if mj > adj_rhs + 1e-6:
                z = <int>vub.bin_var
                lhs_check = a * x_lp[j] - adj_rhs * x_lp[z] + neg_lp_sum
                if lhs_check > 1e-4 * (1.0 + adj_rhs):
                    nz_count = 0
                    self.in_nz[j] = 1
                    self.nz_idx[nz_count] = j
                    nz_count += 1
                    self.dense_cut[j] = a
                    if not self.in_nz[z]:
                        self.in_nz[z] = 1
                        self.nz_idx[nz_count] = z
                        nz_count += 1
                        self.dense_cut[z] = -adj_rhs
                    else:
                        self.dense_cut[z] -= adj_rhs
                    for nk in neg_terms:
                        nj = cols[nk]
                        na = row_sign * vals[nk]
                        if not self.in_nz[nj]:
                            self.in_nz[nj] = 1
                            self.nz_idx[nz_count] = nj
                            nz_count += 1
                            self.dense_cut[nj] = na
                        else:
                            self.dense_cut[nj] += na
                    s_cut = self._build_validated_cut(nz_count, 0.0, CutType.FLOW_COVER, x_lp, min_efficacy)
                    self._clear_dense(nz_count)
                    if s_cut is not None:
                        out.append(s_cut)
                        single_emitted += 1

        if len(flow_idx) < 2:
            return

        flow_idx.sort(key=lambda idx: x_lp[<int>self.vub_map[cols[idx]].bin_var], reverse=True)

        cover = []
        for k in flow_idx:
            j = cols[k]
            a = row_sign * vals[k]
            vub = self.vub_map[j]
            u_eff = <double>vub.coeff
            if (not isinf(node_ub[j])) and node_ub[j] < u_eff:
                u_eff = node_ub[j]
            mj = a * u_eff
            cover.append(k)
            m_sum += mj
            if m_sum > adj_rhs + 1e-6:
                break

        lam = m_sum - adj_rhs
        if lam <= 1e-6:
            return

        # Minimalize cover so m_j >= lam holds for every j in C+ (soundness guarantee)
        for idx_pos in range(len(cover) - 1, -1, -1):
            if len(cover) <= 1:
                break
            k = cover[idx_pos]
            j = cols[k]
            a = row_sign * vals[k]
            vub = self.vub_map[j]
            u_eff = <double>vub.coeff
            if (not isinf(node_ub[j])) and node_ub[j] < u_eff:
                u_eff = node_ub[j]
            mj = a * u_eff
            if m_sum - mj > adj_rhs + 1e-6:
                cover.pop(idx_pos)
                m_sum -= mj

        lam = m_sum - adj_rhs
        if lam <= 1e-6:
            return

        nz_count = 0
        cut_rhs = adj_rhs
        for k in cover:
            j = cols[k]
            a = row_sign * vals[k]
            vub = self.vub_map[j]
            u_eff = <double>vub.coeff
            if (not isinf(node_ub[j])) and node_ub[j] < u_eff:
                u_eff = node_ub[j]
            mj = a * u_eff
            coeff_z = (mj - lam) if mj > lam else 0.0
            if not self.in_nz[j]:
                self.in_nz[j] = 1
                self.nz_idx[nz_count] = j
                nz_count += 1
                self.dense_cut[j] = a
            else:
                self.dense_cut[j] += a
            if coeff_z > 1e-12:
                z = <int>vub.bin_var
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

    cdef void _try_reverse_flow_cover_on_row(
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
        """Demand-side Reverse Flow Cover: Exact Mixed (l, S) Demand-Flow Cover + Pure-Binary Residual Capacity."""
        if rhs >= -1e-9 or length <= 0 or length > 200:
            return

        cdef int k, j, z, p, pos, start, t, peeled, bin_count = 0, emitted = 0, nz_count
        cdef int mix_vub_chosen = 0, mix_nz = 0
        cdef double a, pos_a, u_eff, cap, mix_demand = -rhs, demand = -rhs, cap_add, mu, c_val, cand_z
        cdef bint mix_ok = True, use_bin
        cdef const signed char[::1] vtype = self.model.var_type
        cdef int bin_vars[200]
        cdef double bin_cap[200]

        # 1) Exact Mixed (l, S) / Demand-Flow Cover (works even with non-VUB continuous vars with ub == +inf)
        for k in range(length):
            j = cols[k]
            a = row_sign * vals[k]
            if a > 1e-12:
                if isinf(node_lb[j]):
                    mix_ok = False
                    break
                mix_demand += a * node_lb[j]
            elif a < -1e-12:
                if node_lb[j] < -1e-9:
                    mix_ok = False
                    break

        if mix_ok and mix_demand > 1e-6:
            for k in range(length):
                j = cols[k]
                a = row_sign * vals[k]
                if a >= -1e-12:
                    continue
                pos_a = -a
                vub = self.vub_map.get(j)
                use_bin = False
                cap = 0.0
                z = -1
                if (
                    vub is not None
                    and fabs(<double>vub.constant) <= 1e-9
                    and <double>vub.coeff > 1e-12
                    and node_lb[<int>vub.bin_var] >= -1e-9
                    and node_ub[<int>vub.bin_var] <= 1.0 + 1e-9
                ):
                    u_eff = <double>vub.coeff
                    if (not isinf(node_ub[j])) and node_ub[j] < u_eff:
                        u_eff = node_ub[j]
                    if u_eff > 1e-12:
                        cap = pos_a * u_eff
                        if mix_demand < cap:
                            cap = mix_demand
                        z = <int>vub.bin_var
                        if cap * x_lp[z] <= pos_a * x_lp[j] - 1e-9:
                            use_bin = True
                if use_bin:
                    mix_vub_chosen += 1
                    if not self.in_nz[z]:
                        self.in_nz[z] = 1
                        self.nz_idx[mix_nz] = z
                        mix_nz += 1
                        self.dense_cut[z] = -cap
                    else:
                        cand_z = self.dense_cut[z] - cap
                        self.dense_cut[z] = -mix_demand if cand_z < -mix_demand else cand_z
                else:
                    if not self.in_nz[j]:
                        self.in_nz[j] = 1
                        self.nz_idx[mix_nz] = j
                        mix_nz += 1
                        self.dense_cut[j] = -pos_a
                    else:
                        self.dense_cut[j] -= pos_a
            if mix_vub_chosen > 0 and mix_nz > 0:
                mix_cut = self._build_validated_cut(mix_nz, -mix_demand, CutType.FLOW_COVER, x_lp, min_efficacy)
                self._clear_dense(mix_nz)
                if mix_cut is not None:
                    out.append(mix_cut)
            else:
                self._clear_dense(mix_nz)

        # 2) Pure-binary residual capacity inequalities with peeling of near-1 binaries
        for k in range(length):
            j = cols[k]
            a = row_sign * vals[k]
            if a > 1e-12:
                if isinf(node_lb[j]):
                    return
                demand += a * node_lb[j]
            elif a < -1e-12:
                pos_a = -a
                vub = self.vub_map.get(j)
                if (
                    vub is not None
                    and fabs(<double>vub.constant) <= 1e-9
                    and <double>vub.coeff > 1e-12
                    and node_lb[j] >= -1e-9
                    and node_lb[<int>vub.bin_var] >= -1e-9
                    and node_ub[<int>vub.bin_var] <= 1.0 + 1e-9
                ):
                    u_eff = <double>vub.coeff
                    if (not isinf(node_ub[j])) and node_ub[j] < u_eff:
                        u_eff = node_ub[j]
                    if u_eff <= 1e-12:
                        continue
                    z = <int>vub.bin_var
                    cap_add = pos_a * u_eff
                    pos = -1
                    for p in range(bin_count):
                        if bin_vars[p] == z:
                            pos = p
                            break
                    if pos >= 0:
                        bin_cap[pos] += cap_add
                    else:
                        bin_vars[bin_count] = z
                        bin_cap[bin_count] = cap_add
                        bin_count += 1
                elif vtype[j] == VAR_BINARY and node_lb[j] >= -1e-9 and node_ub[j] <= 1.0 + 1e-9:
                    pos = -1
                    for p in range(bin_count):
                        if bin_vars[p] == j:
                            pos = p
                            break
                    if pos >= 0:
                        bin_cap[pos] += pos_a
                    else:
                        bin_vars[bin_count] = j
                        bin_cap[bin_count] = pos_a
                        bin_count += 1
                elif not isinf(node_ub[j]):
                    demand -= pos_a * node_ub[j]
                else:
                    return

        if bin_count == 0 or demand <= 1e-6:
            return

        order = sorted(range(bin_count), key=lambda idx: x_lp[bin_vars[idx]], reverse=True)
        mu = demand
        for start in range(bin_count):
            if emitted >= 2:
                break
            if start > 0:
                peeled = order[start - 1]
                if x_lp[bin_vars[peeled]] < 0.5:
                    break
                mu -= bin_cap[peeled]
                if mu <= 1e-6:
                    break
            nz_count = 0
            for t in range(start, bin_count):
                p = order[t]
                z = bin_vars[p]
                c_val = bin_cap[p] if bin_cap[p] < mu else mu
                if c_val > 1e-12:
                    self.in_nz[z] = 1
                    self.nz_idx[nz_count] = z
                    nz_count += 1
                    self.dense_cut[z] = -c_val
            cut = self._build_validated_cut(nz_count, -mu, CutType.FLOW_COVER, x_lp, min_efficacy)
            self._clear_dense(nz_count)
            if cut is not None:
                out.append(cut)
                emitted += 1

    cdef list _detect_lot_sizing_chains(self):
        """Detect multi-period lot-sizing / inventory balance chains linked via unique stock variables."""
        cdef int m = self.num_rows
        cdef int n = self.num_vars
        if m < 2 or n <= 0:
            return []

        cdef const signed char[::1] vtype = self.model.var_type
        cdef const double[::1] lb = self.model.lb
        cdef const double[::1] rlhs = self.model.row_lhs
        cdef const double[::1] rrhs = self.model.row_rhs
        cdef const int[::1] rcols
        cdef const double[::1] rvals

        cdef list candidates = [None] * m
        cdef list producer_row = [-1] * n
        cdef int i, k, rlen, side, j, s_next, pr, cur, s_var
        cdef double sgn, d, a
        cdef bint ok

        for i in range(m):
            cols_arr = self.model.row_col_idx[i]
            vals_arr = self.model.row_val[i]
            rlen = <int>cols_arr.shape[0]
            if rlen < 2 or rlen > 12:
                continue
            rcols = cols_arr
            rvals = vals_arr
            parsed = None
            for side in range(2):
                if parsed is not None:
                    break
                if side == 0:
                    if isinf(rlhs[i]):
                        continue
                    sgn = 1.0
                    d = rlhs[i]
                else:
                    if isinf(rrhs[i]):
                        continue
                    sgn = -1.0
                    d = -rrhs[i]
                if d < -1e-9:
                    continue
                s_next = -1
                v_cols = []
                v_coeffs = []
                p_cols = []
                p_coeffs = []
                ok = True
                for k in range(rlen):
                    j = rcols[k]
                    a = sgn * rvals[k]
                    if fabs(a) <= 1e-13:
                        continue
                    if vtype[j] != VAR_CONTINUOUS or lb[j] < -1e-9:
                        ok = False
                        break
                    vub = self.vub_map.get(j)
                    if a > 1e-12:
                        if vub is not None and fabs(<double>vub.constant) <= 1e-9 and <double>vub.coeff > 1e-12:
                            v_cols.append(j)
                            v_coeffs.append(a)
                        else:
                            p_cols.append(j)
                            p_coeffs.append(a)
                    elif a < -1e-12:
                        if vub is None and fabs(a + 1.0) <= 1e-9 and s_next < 0:
                            s_next = j
                        else:
                            ok = False
                            break
                if ok and v_cols and (s_next >= 0 or p_cols):
                    parsed = _LotSizingRow(i, s_next, v_cols, v_coeffs, p_cols, p_coeffs, d if d > 0.0 else 0.0)
            if parsed is not None:
                candidates[i] = parsed
                if parsed.s_next >= 0:
                    s_var = parsed.s_next
                    producer_row[s_var] = i if producer_row[s_var] == -1 else -2

        cdef list next_row = [-1] * m
        cdef list prev_row = [-1] * m
        cdef list link_in_stock = [-1] * m

        for i in range(m):
            row = candidates[i]
            if row is None:
                continue
            for k in range(len(row.pos_cols)):
                if fabs(<double>row.pos_coeffs[k] - 1.0) <= 1e-9:
                    s_var = <int>row.pos_cols[k]
                    pr = <int>producer_row[s_var]
                    if pr >= 0 and pr != i and next_row[pr] == -1:
                        next_row[pr] = i
                        prev_row[i] = pr
                        link_in_stock[i] = s_var
                        break

        cdef list chains = []
        cdef list visited = [False] * m
        for i in range(m):
            if candidates[i] is None or visited[i] or prev_row[i] != -1:
                continue
            ch_rows = []
            ch_links = []
            cur = i
            while cur >= 0 and (not visited[cur]) and len(ch_rows) < 48:
                visited[cur] = True
                ch_rows.append(candidates[cur])
                ch_links.append(link_in_stock[cur])
                cur = <int>next_row[cur]
            if len(ch_rows) >= 2:
                chains.append(_LotSizingChain(ch_rows, ch_links))
        return chains

    cdef void _generate_lot_sizing_cuts(
        self,
        const double* x_lp,
        const double* node_lb,
        const double* node_ub,
        double min_efficacy,
        list out,
    ):
        """Exact polynomial-time separation of Barany-Van Roy-Wolsey (l, S) lot-sizing cuts."""
        cdef int L, b, a, k, p, nz_count, used_bin, cancelled_stock, col, xj, z
        cdef double acc, d_ab, lhs_lp, coeff, d_kb, cx, u_eff, cap
        cdef bint valid_interval, use_bin
        cdef double suf[48]

        for chain in self.lot_sizing_chains:
            rows = chain.rows
            link_stock = chain.link_stock
            L = <int>len(rows)
            if L > 48:
                L = 48
            for b in range(L):
                acc = 0.0
                for k in range(b, -1, -1):
                    acc += <double>rows[k].demand
                    suf[k] = acc
                for a in range(b + 1):
                    d_ab = suf[a]
                    if d_ab <= 1e-6:
                        continue
                    nz_count = 0
                    lhs_lp = 0.0
                    used_bin = 0
                    valid_interval = True

                    for k in range(a, b + 1):
                        if not valid_interval:
                            break
                        rk = rows[k]
                        cancelled_stock = (<int>link_stock[k]) if k > a else -1

                        for p in range(len(rk.pos_cols)):
                            col = <int>rk.pos_cols[p]
                            if col == cancelled_stock:
                                continue
                            if node_lb[col] < -1e-9:
                                valid_interval = False
                                break
                            coeff = <double>rk.pos_coeffs[p]
                            lhs_lp += coeff * x_lp[col]
                            if not self.in_nz[col]:
                                self.in_nz[col] = 1
                                self.nz_idx[nz_count] = col
                                nz_count += 1
                                self.dense_cut[col] = -coeff
                            else:
                                self.dense_cut[col] -= coeff
                        if not valid_interval:
                            break

                        d_kb = suf[k]
                        for p in range(len(rk.vub_cols)):
                            xj = <int>rk.vub_cols[p]
                            if node_lb[xj] < -1e-9:
                                valid_interval = False
                                break
                            cx = <double>rk.vub_coeffs[p]
                            vub = self.vub_map.get(xj)
                            use_bin = False
                            cap = 0.0
                            z = -1
                            if (
                                vub is not None
                                and node_lb[<int>vub.bin_var] >= -1e-9
                                and node_ub[<int>vub.bin_var] <= 1.0 + 1e-9
                            ):
                                u_eff = <double>vub.coeff
                                if (not isinf(node_ub[xj])) and node_ub[xj] < u_eff:
                                    u_eff = node_ub[xj]
                                if u_eff > 1e-12:
                                    cap = cx * u_eff
                                    if d_kb < cap:
                                        cap = d_kb
                                    z = <int>vub.bin_var
                                    if cap * x_lp[z] < cx * x_lp[xj] - 1e-9:
                                        use_bin = True
                            if use_bin:
                                used_bin += 1
                                lhs_lp += cap * x_lp[z]
                                if not self.in_nz[z]:
                                    self.in_nz[z] = 1
                                    self.nz_idx[nz_count] = z
                                    nz_count += 1
                                    self.dense_cut[z] = -cap
                                else:
                                    self.dense_cut[z] -= cap
                            else:
                                lhs_lp += cx * x_lp[xj]
                                if not self.in_nz[xj]:
                                    self.in_nz[xj] = 1
                                    self.nz_idx[nz_count] = xj
                                    nz_count += 1
                                    self.dense_cut[xj] = -cx
                                else:
                                    self.dense_cut[xj] -= cx

                    if valid_interval and used_bin > 0 and d_ab - lhs_lp > 1e-4 and nz_count > 0:
                        cut = self._build_validated_cut(nz_count, -d_ab, CutType.FLOW_COVER, x_lp, min_efficacy)
                        self._clear_dense(nz_count)
                        if cut is not None:
                            out.append(cut)
                    else:
                        self._clear_dense(nz_count)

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
        cdef int max_allowed_density, max_gmi_nnz, max_gmi_hard_nnz, clen, dense_gmi_accepted = 0, scaled_v
        cdef double obj_norm, cos_val, max_par = self.config.max_cut_parallelism
        cdef const int[::1] ca
        cdef const double[::1] va
        cdef const int[::1] cb
        cdef const double[::1] vb
        cdef bint too_parallel, has_non_gmi = False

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

        for c in candidates:
            if c.cut_type != CutType.GMI and c.efficacy >= min_efficacy:
                has_non_gmi = True
                break

        if self.num_rows <= 150:
            if has_non_gmi:
                scaled_v = <int>(0.65 * self.num_vars)
                if scaled_v > 500:
                    scaled_v = 500
                max_gmi_hard_nnz = scaled_v if scaled_v > 120 else 120
            else:
                max_gmi_hard_nnz = self.num_vars
        else:
            max_gmi_hard_nnz = 120

        filtered = []
        for c in candidates:
            if c.efficacy < min_efficacy:
                continue
            clen = <int>len(c.cols)
            if c.cut_type == CutType.GMI:
                if clen > max_gmi_hard_nnz:
                    continue
                if clen > max_gmi_nnz and c.efficacy < 0.25 and (has_non_gmi or self.num_rows > 150):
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
            clen = <int>len(c.cols)
            if c.cut_type == CutType.GMI and clen > 120 and dense_gmi_accepted >= 8:
                continue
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
                if c.cut_type == CutType.GMI and clen > 120:
                    dense_gmi_accepted += 1

        return accepted
