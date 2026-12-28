# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Bounded-variable Revised Dual Simplex engine in Cython.

Features:
- Sparse LU factorization + PFI eta updates
- Dual Steepest Edge (DSE) pricing (Forrest-Goldfarb update)
- Harris two-pass ratio test + Bound-Flipping Ratio Test (BFRT)
- Maros bounded Dual Phase 1 for unbounded/free dual infeasibility
- Cost perturbation anti-degeneracy with exact unperturbed cleanup
- Warm-start from BasisSnapshot (with hot-LU reuse)
- Dynamic cut addition / truncation and Strong Branching probing
"""

from enum import Enum
from libc.math cimport fabs, isinf, isnan, INFINITY, NAN
from libc.stdlib cimport calloc, free, malloc, realloc
from libc.string cimport memcpy, memset
import numpy as np

from ssclab.config import BasisSnapshot
from ssclab._core.sparse_matrix cimport SparseMatrix
from ssclab._core.sparse_lu cimport SparseLU


cdef signed char ST_BASIC = 0
cdef signed char ST_AT_LOWER = 1
cdef signed char ST_AT_UPPER = 2
cdef signed char ST_FIXED = 3
cdef signed char ST_FREE = 4


class LpStatus(Enum):
    OPTIMAL = 0
    INFEASIBLE = 1
    UNBOUNDED = 2
    ITERATION_LIMIT = 3
    NUMERICAL_ERROR = 4


_CODE_TO_STATUS = {
    LP_OPTIMAL: LpStatus.OPTIMAL,
    LP_INFEASIBLE: LpStatus.INFEASIBLE,
    LP_UNBOUNDED: LpStatus.UNBOUNDED,
    LP_ITERATION_LIMIT: LpStatus.ITERATION_LIMIT,
    LP_NUMERICAL_ERROR: LpStatus.NUMERICAL_ERROR,
}


class LpResult:
    """Result container returned by DualSimplexSolver solve routines."""

    __slots__ = (
        "status",
        "obj_val",
        "primal_values",
        "basis",
        "iterations",
        "dual_values",
        "reduced_costs",
    )

    def __init__(
        self,
        status,
        double obj_val,
        primal_values,
        basis,
        int iterations,
        dual_values=None,
        reduced_costs=None,
    ):
        self.status = status
        self.obj_val = obj_val
        self.primal_values = primal_values
        self.basis = basis
        self.iterations = iterations
        self.dual_values = dual_values
        self.reduced_costs = reduced_costs


cdef class DualSimplexSolver:
    """Bounded-variable Revised Dual Simplex solver."""

    def __cinit__(self, model, config):
        cdef int i, j
        cdef const double[::1] obj_view
        cdef const double[::1] lb_view
        cdef const double[::1] ub_view
        cdef const double[::1] rlhs_view
        cdef const double[::1] rrhs_view

        self.model = model
        self.config = config
        self.n = <int>model.num_vars
        self.orig_num_rows = <int>model.num_rows
        self.base_m = self.orig_num_rows if self.orig_num_rows > 1 else 1
        self.m = self.base_m
        self.total_cols = self.n + self.m
        self.obj_offset = <double>model.obj_offset

        self.primal_tol = <double>config.primal_tol
        self.dual_tol = <double>config.dual_tol
        self.pivot_tol = <double>config.pivot_tol
        self.zero_tol = <double>config.zero_tol

        self.row_cap = 0
        self.col_cap = 0
        self.cost = NULL
        self.orig_cost = NULL
        self.lb = NULL
        self.ub = NULL
        self.saved_node_lb = NULL
        self.saved_node_ub = NULL
        self.basis = NULL
        self.var_status = NULL
        self.xB = NULL
        self.pi = NULL
        self.dj = NULL
        self.dse_weight = NULL
        self.rho_work = NULL
        self.ftran_work = NULL
        self.tau_work = NULL
        self.rhs_work = NULL
        self.alpha_work = NULL
        self.flip_rhs_work = NULL
        self.cand_col = NULL
        self.cand_ratio = NULL
        self.cand_abs_alpha = NULL
        self.cand_order = NULL
        self.tmp_sort_order = NULL

        self.sb_row_cap = 0
        self.sb_col_cap = 0
        self.sb_saved_basis = NULL
        self.sb_saved_status = NULL
        self.sb_saved_dse = NULL
        self.sb_saved_pi = NULL
        self.sb_saved_dj = NULL
        self.sb_saved_xb = NULL
        self.sb_saved_lb = NULL
        self.sb_saved_ub = NULL

        self.model_obj = NULL
        self.model_lb = NULL
        self.model_ub = NULL
        self.model_row_lhs = NULL
        self.model_row_rhs = NULL

        self.has_hot_lu = False
        self.perturbed = False

        self.matrix = model.to_sparse_matrix()
        self.lu = SparseLU()

        if self.n > 0:
            self.model_obj = <double*>malloc(self.n * sizeof(double))
            self.model_lb = <double*>malloc(self.n * sizeof(double))
            self.model_ub = <double*>malloc(self.n * sizeof(double))
            self.saved_node_lb = <double*>malloc(self.n * sizeof(double))
            self.saved_node_ub = <double*>malloc(self.n * sizeof(double))
            if (
                self.model_obj == NULL
                or self.model_lb == NULL
                or self.model_ub == NULL
                or self.saved_node_lb == NULL
                or self.saved_node_ub == NULL
            ):
                raise MemoryError("Failed to allocate model structural arrays")
            obj_view = model.obj
            lb_view = model.lb
            ub_view = model.ub
            memcpy(self.model_obj, &obj_view[0], self.n * sizeof(double))
            memcpy(self.model_lb, &lb_view[0], self.n * sizeof(double))
            memcpy(self.model_ub, &ub_view[0], self.n * sizeof(double))

        self.model_row_lhs = <double*>malloc(self.base_m * sizeof(double))
        self.model_row_rhs = <double*>malloc(self.base_m * sizeof(double))
        if self.model_row_lhs == NULL or self.model_row_rhs == NULL:
            raise MemoryError("Failed to allocate model row bound arrays")
        if self.orig_num_rows == 0:
            self.model_row_lhs[0] = 0.0
            self.model_row_rhs[0] = 0.0
        else:
            rlhs_view = model.row_lhs
            rrhs_view = model.row_rhs
            memcpy(self.model_row_lhs, &rlhs_view[0], self.orig_num_rows * sizeof(double))
            memcpy(self.model_row_rhs, &rrhs_view[0], self.orig_num_rows * sizeof(double))

        if self._allocate_capacity(self.m + 64) != 0:
            raise MemoryError("Failed to allocate DualSimplexSolver buffers")

        for j in range(self.n):
            self.orig_cost[j] = self.model_obj[j]
            self.cost[j] = self.model_obj[j]
            self.lb[j] = self.model_lb[j]
            self.ub[j] = self.model_ub[j]
            self.saved_node_lb[j] = self.model_lb[j]
            self.saved_node_ub[j] = self.model_ub[j]

        for i in range(self.base_m):
            self.orig_cost[self.n + i] = 0.0
            self.cost[self.n + i] = 0.0
            self.lb[self.n + i] = self.model_row_lhs[i]
            self.ub[self.n + i] = self.model_row_rhs[i]

        self._init_all_logical_basis_c()

    def __dealloc__(self):
        if self.model_obj != NULL: free(self.model_obj)
        if self.model_lb != NULL: free(self.model_lb)
        if self.model_ub != NULL: free(self.model_ub)
        if self.model_row_lhs != NULL: free(self.model_row_lhs)
        if self.model_row_rhs != NULL: free(self.model_row_rhs)

        if self.cost != NULL: free(self.cost)
        if self.orig_cost != NULL: free(self.orig_cost)
        if self.lb != NULL: free(self.lb)
        if self.ub != NULL: free(self.ub)
        if self.saved_node_lb != NULL: free(self.saved_node_lb)
        if self.saved_node_ub != NULL: free(self.saved_node_ub)

        if self.basis != NULL: free(self.basis)
        if self.var_status != NULL: free(self.var_status)
        if self.xB != NULL: free(self.xB)
        if self.pi != NULL: free(self.pi)
        if self.dj != NULL: free(self.dj)
        if self.dse_weight != NULL: free(self.dse_weight)

        if self.rho_work != NULL: free(self.rho_work)
        if self.ftran_work != NULL: free(self.ftran_work)
        if self.tau_work != NULL: free(self.tau_work)
        if self.rhs_work != NULL: free(self.rhs_work)
        if self.alpha_work != NULL: free(self.alpha_work)
        if self.flip_rhs_work != NULL: free(self.flip_rhs_work)

        if self.cand_col != NULL: free(self.cand_col)
        if self.cand_ratio != NULL: free(self.cand_ratio)
        if self.cand_abs_alpha != NULL: free(self.cand_abs_alpha)
        if self.cand_order != NULL: free(self.cand_order)
        if self.tmp_sort_order != NULL: free(self.tmp_sort_order)

        if self.sb_saved_basis != NULL: free(self.sb_saved_basis)
        if self.sb_saved_status != NULL: free(self.sb_saved_status)
        if self.sb_saved_dse != NULL: free(self.sb_saved_dse)
        if self.sb_saved_pi != NULL: free(self.sb_saved_pi)
        if self.sb_saved_dj != NULL: free(self.sb_saved_dj)
        if self.sb_saved_xb != NULL: free(self.sb_saved_xb)
        if self.sb_saved_lb != NULL: free(self.sb_saved_lb)
        if self.sb_saved_ub != NULL: free(self.sb_saved_ub)

    cdef int _allocate_capacity(self, int req_row_cap) noexcept nogil:
        cdef int new_row_cap, new_col_cap
        if self.row_cap >= req_row_cap:
            return 0
        new_row_cap = 64 if self.row_cap == 0 else self.row_cap * 2
        if req_row_cap > new_row_cap:
            new_row_cap = req_row_cap
        new_col_cap = self.n + new_row_cap

        self.cost = <double*>realloc(self.cost, new_col_cap * sizeof(double))
        self.orig_cost = <double*>realloc(self.orig_cost, new_col_cap * sizeof(double))
        self.lb = <double*>realloc(self.lb, new_col_cap * sizeof(double))
        self.ub = <double*>realloc(self.ub, new_col_cap * sizeof(double))
        self.basis = <int*>realloc(self.basis, new_row_cap * sizeof(int))
        self.var_status = <signed char*>realloc(self.var_status, new_col_cap * sizeof(signed char))
        self.xB = <double*>realloc(self.xB, new_row_cap * sizeof(double))
        self.pi = <double*>realloc(self.pi, new_row_cap * sizeof(double))
        self.dj = <double*>realloc(self.dj, new_col_cap * sizeof(double))
        self.dse_weight = <double*>realloc(self.dse_weight, new_row_cap * sizeof(double))

        if self.rho_work != NULL: free(self.rho_work)
        if self.ftran_work != NULL: free(self.ftran_work)
        if self.tau_work != NULL: free(self.tau_work)
        if self.rhs_work != NULL: free(self.rhs_work)
        if self.flip_rhs_work != NULL: free(self.flip_rhs_work)
        if self.alpha_work != NULL: free(self.alpha_work)
        if self.cand_col != NULL: free(self.cand_col)
        if self.cand_ratio != NULL: free(self.cand_ratio)
        if self.cand_abs_alpha != NULL: free(self.cand_abs_alpha)
        if self.cand_order != NULL: free(self.cand_order)
        if self.tmp_sort_order != NULL: free(self.tmp_sort_order)

        self.rho_work = <double*>calloc(new_row_cap, sizeof(double))
        self.ftran_work = <double*>calloc(new_row_cap, sizeof(double))
        self.tau_work = <double*>calloc(new_row_cap, sizeof(double))
        self.rhs_work = <double*>calloc(new_row_cap, sizeof(double))
        self.flip_rhs_work = <double*>calloc(new_row_cap, sizeof(double))
        self.alpha_work = <double*>calloc(new_col_cap, sizeof(double))
        self.cand_col = <int*>calloc(new_col_cap, sizeof(int))
        self.cand_ratio = <double*>calloc(new_col_cap, sizeof(double))
        self.cand_abs_alpha = <double*>calloc(new_col_cap, sizeof(double))
        self.cand_order = <int*>calloc(new_col_cap, sizeof(int))
        self.tmp_sort_order = <int*>calloc(new_col_cap, sizeof(int))

        if (
            self.cost == NULL or self.orig_cost == NULL or self.lb == NULL or self.ub == NULL
            or self.basis == NULL or self.var_status == NULL or self.xB == NULL
            or self.pi == NULL or self.dj == NULL or self.dse_weight == NULL
            or self.rho_work == NULL or self.ftran_work == NULL or self.tau_work == NULL
            or self.rhs_work == NULL or self.flip_rhs_work == NULL or self.alpha_work == NULL
            or self.cand_col == NULL or self.cand_ratio == NULL or self.cand_abs_alpha == NULL
            or self.cand_order == NULL or self.tmp_sort_order == NULL
        ):
            return -1

        self.row_cap = new_row_cap
        self.col_cap = new_col_cap
        return 0

    cdef int _ensure_sb_buffers(self) noexcept nogil:
        cdef int rcap, ccap
        if self.sb_row_cap < self.m:
            rcap = self.m + 32
            self.sb_saved_basis = <int*>realloc(self.sb_saved_basis, rcap * sizeof(int))
            self.sb_saved_dse = <double*>realloc(self.sb_saved_dse, rcap * sizeof(double))
            self.sb_saved_pi = <double*>realloc(self.sb_saved_pi, rcap * sizeof(double))
            self.sb_saved_xb = <double*>realloc(self.sb_saved_xb, rcap * sizeof(double))
            if (
                self.sb_saved_basis == NULL
                or self.sb_saved_dse == NULL
                or self.sb_saved_pi == NULL
                or self.sb_saved_xb == NULL
            ):
                return -1
            self.sb_row_cap = rcap
        if self.sb_col_cap < self.total_cols:
            ccap = self.total_cols + 32
            self.sb_saved_status = <signed char*>realloc(self.sb_saved_status, ccap * sizeof(signed char))
            self.sb_saved_dj = <double*>realloc(self.sb_saved_dj, ccap * sizeof(double))
            if self.sb_saved_status == NULL or self.sb_saved_dj == NULL:
                return -1
            self.sb_col_cap = ccap
        if self.n > 0 and self.sb_saved_lb == NULL:
            self.sb_saved_lb = <double*>malloc(self.n * sizeof(double))
            self.sb_saved_ub = <double*>malloc(self.n * sizeof(double))
            if self.sb_saved_lb == NULL or self.sb_saved_ub == NULL:
                return -1
        return 0

    @property
    def num_rows(self) -> int:
        return self.m

    @property
    def base_num_rows(self) -> int:
        return self.base_m

    @property
    def num_structural_vars(self) -> int:
        return self.n

    def get_basic_var(self, int row_pos) -> int:
        return self.basis[row_pos]

    def get_basic_value(self, int row_pos) -> float:
        return self.xB[row_pos]

    def get_var_status(self, int col) -> int:
        return self.var_status[col]

    def get_reduced_cost(self, int col) -> float:
        return self.dj[col]

    def get_col_lb(self, int col) -> float:
        return self.lb[col]

    def get_col_ub(self, int col) -> float:
        return self.ub[col]

    def get_dual_value(self, int row) -> float:
        return self.pi[row]

    def capture_basis(self):
        basis_arr = np.empty(self.m, dtype=np.int32)
        status_arr = np.empty(self.total_cols, dtype=np.int8)
        cdef int[::1] bv
        cdef signed char[::1] sv
        if self.m > 0:
            bv = basis_arr
            memcpy(&bv[0], self.basis, self.m * sizeof(int))
        if self.total_cols > 0:
            sv = status_arr
            memcpy(&sv[0], self.var_status, self.total_cols * sizeof(signed char))
        return BasisSnapshot(basis_arr, status_arr, self.m, False)

    cdef void _init_all_logical_basis_c(self) noexcept nogil:
        cdef int i, j
        for j in range(self.n):
            self.var_status[j] = self._choose_initial_nonbasic_status(j, self.orig_cost[j])
        for i in range(self.m):
            self.basis[i] = self.n + i
            self.var_status[self.n + i] = ST_BASIC
            self.dse_weight[i] = 1.0
        self.has_hot_lu = False

    def init_all_logical_basis(self) -> None:
        self._init_all_logical_basis_c()

    cdef signed char _choose_initial_nonbasic_status(self, int j, double rc) noexcept nogil:
        cdef double lo = self.lb[j]
        cdef double hi = self.ub[j]
        if (not isinf(lo)) and (not isinf(hi)):
            if fabs(hi - lo) <= self.zero_tol:
                return ST_FIXED
            return ST_AT_LOWER if rc >= -self.dual_tol else ST_AT_UPPER
        if not isinf(lo):
            return ST_AT_LOWER
        if not isinf(hi):
            return ST_AT_UPPER
        return ST_FREE

    cdef inline double _get_nonbasic_or_zero(self, int j) noexcept nogil:
        cdef signed char st = self.var_status[j]
        if st == ST_AT_LOWER or st == ST_FIXED:
            return self.lb[j]
        if st == ST_AT_UPPER:
            return self.ub[j]
        return 0.0

    cdef double _get_current_var_value_c(self, int col) noexcept nogil:
        cdef int i
        cdef signed char st = self.var_status[col]
        if st == ST_AT_LOWER or st == ST_FIXED:
            return self.lb[col]
        if st == ST_AT_UPPER:
            return self.ub[col]
        if st == ST_FREE:
            return 0.0
        for i in range(self.m):
            if self.basis[i] == col:
                return self.xB[i]
        return 0.0

    def get_current_var_value(self, int col) -> float:
        return self._get_current_var_value_c(col)

    def _build_lp_result(self, int status_code, int total_iter):
        cdef int i, j, col
        cdef double obj
        cdef double[::1] xv
        cdef double[::1] dv
        cdef double[::1] rv

        status = _CODE_TO_STATUS[status_code]
        if status_code != LP_OPTIMAL:
            obj_v = INFINITY if status_code == LP_INFEASIBLE else (
                -INFINITY if status_code == LP_UNBOUNDED else NAN
            )
            snap = self.capture_basis() if status_code == LP_ITERATION_LIMIT else None
            return LpResult(status, obj_v, None, snap, total_iter)

        x_arr = np.empty(self.n, dtype=np.float64)
        if self.n > 0:
            xv = x_arr
            for j in range(self.n):
                xv[j] = self._get_nonbasic_or_zero(j)
            for i in range(self.m):
                col = self.basis[i]
                if col < self.n:
                    xv[col] = self.xB[i]
            obj = self.obj_offset
            for j in range(self.n):
                obj += self.orig_cost[j] * xv[j]
        else:
            obj = self.obj_offset

        if self.orig_num_rows > 0:
            dual_arr = np.empty(self.orig_num_rows, dtype=np.float64)
            dv = dual_arr
            memcpy(&dv[0], self.pi, self.orig_num_rows * sizeof(double))
        else:
            dual_arr = np.empty(0, dtype=np.float64)

        red_arr = np.empty(self.n, dtype=np.float64)
        if self.n > 0:
            rv = red_arr
            memcpy(&rv[0], self.dj, self.n * sizeof(double))

        return LpResult(status, obj, x_arr, self.capture_basis(), total_iter, dual_arr, red_arr)

    def solve_initial(self, int max_iter):
        cdef int j, total_iter = 0, status_code
        if self.n > 0:
            memcpy(self.lb, self.model_lb, self.n * sizeof(double))
            memcpy(self.ub, self.model_ub, self.n * sizeof(double))
            memcpy(self.saved_node_lb, self.model_lb, self.n * sizeof(double))
            memcpy(self.saved_node_ub, self.model_ub, self.n * sizeof(double))
            for j in range(self.n):
                if self.lb[j] > self.ub[j] + self.primal_tol:
                    return LpResult(LpStatus.INFEASIBLE, INFINITY, None, None, 0)

        with nogil:
            self._init_all_logical_basis_c()
            status_code = self._solve_internal_c(max_iter, True, &total_iter)

        return self._build_lp_result(status_code, total_iter)

    def solve_feasible_only(self, int max_iter):
        cdef int j, total_iter = 0, status_code
        cdef double true_obj
        cdef const double[::1] xv

        if self.n > 0:
            memcpy(self.lb, self.model_lb, self.n * sizeof(double))
            memcpy(self.ub, self.model_ub, self.n * sizeof(double))
            memcpy(self.saved_node_lb, self.model_lb, self.n * sizeof(double))
            memcpy(self.saved_node_ub, self.model_ub, self.n * sizeof(double))
            for j in range(self.n):
                if self.lb[j] > self.ub[j] + self.primal_tol:
                    return LpResult(LpStatus.INFEASIBLE, INFINITY, None, None, 0)

        with nogil:
            memset(self.orig_cost, 0, self.total_cols * sizeof(double))
            memset(self.cost, 0, self.total_cols * sizeof(double))
            self._init_all_logical_basis_c()
            status_code = self._solve_internal_c(max_iter, True, &total_iter)

        res = self._build_lp_result(status_code, total_iter)

        # Restore original objective costs
        if self.n > 0:
            memcpy(self.orig_cost, self.model_obj, self.n * sizeof(double))
        memset(self.orig_cost + self.n, 0, self.m * sizeof(double))
        memcpy(self.cost, self.orig_cost, self.total_cols * sizeof(double))

        if res.status == LpStatus.OPTIMAL and res.primal_values is not None:
            true_obj = self.obj_offset
            if self.n > 0:
                xv = res.primal_values
                for j in range(self.n):
                    true_obj += self.model_obj[j] * xv[j]
            return LpResult(LpStatus.OPTIMAL, true_obj, res.primal_values, res.basis, res.iterations)
        return res

    def warm_start_solve(self, snap, node_lb, node_ub, int max_iter, bint reuse_hot_lu=True):
        cdef int i, j, total_iter = 0, status_code
        cdef bint same_basis = False
        cdef const double[::1] nlb_v
        cdef const double[::1] nub_v
        cdef const int[::1] snap_b
        cdef const signed char[::1] snap_st

        if snap is not None and snap.num_rows != self.m:
            if self.base_m <= snap.num_rows < self.m:
                self.truncate_cuts(snap.num_rows)
            else:
                snap = None

        if self.n > 0:
            nlb_v = node_lb
            nub_v = node_ub
            memcpy(self.lb, &nlb_v[0], self.n * sizeof(double))
            memcpy(self.ub, &nub_v[0], self.n * sizeof(double))
            memcpy(self.saved_node_lb, &nlb_v[0], self.n * sizeof(double))
            memcpy(self.saved_node_ub, &nub_v[0], self.n * sizeof(double))
            for j in range(self.n):
                if self.lb[j] > self.ub[j] + self.primal_tol:
                    return LpResult(LpStatus.INFEASIBLE, INFINITY, None, None, 0)

        if snap is not None:
            snap_b = snap.basis
            snap_st = snap.var_status
            same_basis = self.has_hot_lu and (not self.lu.needs_refactor_c())
            if same_basis:
                for i in range(self.m):
                    if self.basis[i] != snap_b[i]:
                        same_basis = False
                        break
            if self.m > 0:
                memcpy(self.basis, &snap_b[0], self.m * sizeof(int))
            if self.total_cols > 0:
                memcpy(self.var_status, &snap_st[0], self.total_cols * sizeof(signed char))
            for j in range(self.total_cols):
                if self.var_status[j] != ST_BASIC:
                    if (not isinf(self.lb[j])) and (not isinf(self.ub[j])) and fabs(self.ub[j] - self.lb[j]) <= self.zero_tol:
                        self.var_status[j] = ST_FIXED
                    elif self.var_status[j] == ST_FIXED and fabs(self.ub[j] - self.lb[j]) > self.zero_tol:
                        if not isinf(self.lb[j]):
                            self.var_status[j] = ST_AT_LOWER
                        elif not isinf(self.ub[j]):
                            self.var_status[j] = ST_AT_UPPER
                        else:
                            self.var_status[j] = ST_FREE
                    elif self.var_status[j] == ST_AT_LOWER and isinf(self.lb[j]):
                        self.var_status[j] = ST_AT_UPPER if not isinf(self.ub[j]) else ST_FREE
                    elif self.var_status[j] == ST_AT_UPPER and isinf(self.ub[j]):
                        self.var_status[j] = ST_AT_LOWER if not isinf(self.lb[j]) else ST_FREE
                    elif self.var_status[j] == ST_FREE:
                        if not isinf(self.lb[j]):
                            self.var_status[j] = ST_AT_LOWER
                        elif not isinf(self.ub[j]):
                            self.var_status[j] = ST_AT_UPPER
        else:
            self._init_all_logical_basis_c()

        cdef bint need_refactor = not (reuse_hot_lu and same_basis)
        with nogil:
            status_code = self._solve_internal_c(max_iter, need_refactor, &total_iter)
        return self._build_lp_result(status_code, total_iter)

    def update_objective(self, const double[::1] new_obj) -> None:
        if self.n > 0:
            memcpy(self.orig_cost, &new_obj[0], self.n * sizeof(double))
            memcpy(self.cost, &new_obj[0], self.n * sizeof(double))
        self.perturbed = False

    def add_cuts_and_reoptimize(self, cuts, int max_iter):
        cdef int row_idx, logical_col, new_m, clen, total_iter = 0, status_code
        cdef const int[::1] cols_v
        cdef const double[::1] vals_v

        if not cuts:
            with nogil:
                status_code = self._solve_internal_c(max_iter, not self.has_hot_lu, &total_iter)
            return self._build_lp_result(status_code, total_iter)

        new_m = self.m + <int>len(cuts)
        if self._allocate_capacity(new_m + 32) != 0:
            raise MemoryError("Failed to grow DualSimplexSolver buffers for cuts")

        for cut in cuts:
            cols_arr = np.ascontiguousarray(cut.cols, dtype=np.int32)
            vals_arr = np.ascontiguousarray(cut.vals, dtype=np.float64)
            clen = <int>cols_arr.shape[0]
            if clen > 0:
                cols_v = cols_arr
                vals_v = vals_arr
                row_idx = self.matrix.append_row_c(&cols_v[0], &vals_v[0], clen)
            else:
                row_idx = self.matrix.append_row_c(NULL, NULL, 0)
            if row_idx < 0:
                raise MemoryError("Failed to append cut row to SparseMatrix")

            logical_col = self.n + row_idx
            self.orig_cost[logical_col] = 0.0
            self.cost[logical_col] = 0.0
            self.lb[logical_col] = -INFINITY
            self.ub[logical_col] = <double>cut.rhs

            self.basis[row_idx] = logical_col
            self.var_status[logical_col] = ST_BASIC
            self.pi[row_idx] = 0.0
            self.dse_weight[row_idx] = 1.0
            self.xB[row_idx] = 0.0

        self.m = new_m
        self.total_cols = self.n + self.m
        self.has_hot_lu = False

        with nogil:
            status_code = self._solve_internal_c(max_iter, True, &total_iter)
        return self._build_lp_result(status_code, total_iter)

    cdef void truncate_cuts_c(self, int target_m) noexcept nogil:
        cdef int i, j, col
        cdef unsigned char* used = NULL
        if target_m < self.base_m or target_m >= self.m:
            return
        self.matrix.truncate_rows_c(target_m)
        self.m = target_m
        self.total_cols = self.n + self.m

        used = <unsigned char*>calloc(self.total_cols, sizeof(unsigned char))
        if used == NULL:
            self._init_all_logical_basis_c()
            return
        for i in range(self.m):
            col = self.basis[i]
            if col >= self.total_cols or used[col]:
                free(used)
                self._init_all_logical_basis_c()
                return
            used[col] = 1
        for j in range(self.total_cols):
            self.var_status[j] = self._choose_initial_nonbasic_status(j, self.orig_cost[j])
        for i in range(self.m):
            self.var_status[self.basis[i]] = ST_BASIC
        self.has_hot_lu = False
        free(used)

    def truncate_cuts(self, int target_m) -> None:
        with nogil:
            self.truncate_cuts_c(target_m)

    cdef int warm_start_solve_c(
        self,
        const int* snap_basis,
        const signed char* snap_status,
        int snap_m,
        const double* node_lb,
        const double* node_ub,
        int max_iter,
        bint reuse_hot_lu,
        double* out_obj,
        double* out_x,
        double* out_rc,
        int* out_iters,
    ) noexcept nogil:
        cdef int i, j, col, total_iter = 0, status_code
        cdef bint same_basis = False, need_refactor
        cdef double obj

        if snap_basis != NULL and snap_m != self.m:
            if self.base_m <= snap_m < self.m:
                self.truncate_cuts_c(snap_m)
            else:
                snap_basis = NULL
                snap_status = NULL

        if self.n > 0:
            memcpy(self.lb, node_lb, self.n * sizeof(double))
            memcpy(self.ub, node_ub, self.n * sizeof(double))
            memcpy(self.saved_node_lb, node_lb, self.n * sizeof(double))
            memcpy(self.saved_node_ub, node_ub, self.n * sizeof(double))
            for j in range(self.n):
                if self.lb[j] > self.ub[j] + self.primal_tol:
                    out_iters[0] = 0
                    out_obj[0] = INFINITY
                    return LP_INFEASIBLE

        if snap_basis != NULL and snap_status != NULL:
            same_basis = self.has_hot_lu and (not self.lu.needs_refactor_c())
            if snap_basis != self.basis:
                if same_basis:
                    for i in range(self.m):
                        if self.basis[i] != snap_basis[i]:
                            same_basis = False
                            break
                if self.m > 0:
                    memcpy(self.basis, snap_basis, self.m * sizeof(int))
            if snap_status != self.var_status and self.total_cols > 0:
                memcpy(self.var_status, snap_status, self.total_cols * sizeof(signed char))
            for j in range(self.total_cols):
                if self.var_status[j] != ST_BASIC:
                    if (not isinf(self.lb[j])) and (not isinf(self.ub[j])) and fabs(self.ub[j] - self.lb[j]) <= self.zero_tol:
                        self.var_status[j] = ST_FIXED
                    elif self.var_status[j] == ST_FIXED and fabs(self.ub[j] - self.lb[j]) > self.zero_tol:
                        if not isinf(self.lb[j]):
                            self.var_status[j] = ST_AT_LOWER
                        elif not isinf(self.ub[j]):
                            self.var_status[j] = ST_AT_UPPER
                        else:
                            self.var_status[j] = ST_FREE
                    elif self.var_status[j] == ST_AT_LOWER and isinf(self.lb[j]):
                        self.var_status[j] = ST_AT_UPPER if not isinf(self.ub[j]) else ST_FREE
                    elif self.var_status[j] == ST_AT_UPPER and isinf(self.ub[j]):
                        self.var_status[j] = ST_AT_LOWER if not isinf(self.lb[j]) else ST_FREE
                    elif self.var_status[j] == ST_FREE:
                        if not isinf(self.lb[j]):
                            self.var_status[j] = ST_AT_LOWER
                        elif not isinf(self.ub[j]):
                            self.var_status[j] = ST_AT_UPPER
        else:
            self._init_all_logical_basis_c()

        need_refactor = not (reuse_hot_lu and same_basis)
        status_code = self._solve_internal_c(max_iter, need_refactor, &total_iter)
        out_iters[0] = total_iter

        if status_code == LP_OPTIMAL:
            if out_x != NULL and self.n > 0:
                for j in range(self.n):
                    out_x[j] = self._get_nonbasic_or_zero(j)
                for i in range(self.m):
                    col = self.basis[i]
                    if col < self.n:
                        out_x[col] = self.xB[i]
                obj = self.obj_offset
                for j in range(self.n):
                    obj += self.orig_cost[j] * out_x[j]
                out_obj[0] = obj
            else:
                out_obj[0] = self.obj_offset
            if out_rc != NULL and self.n > 0:
                memcpy(out_rc, self.dj, self.n * sizeof(double))
        elif status_code == LP_INFEASIBLE:
            out_obj[0] = INFINITY
        elif status_code == LP_UNBOUNDED:
            out_obj[0] = -INFINITY
        else:
            out_obj[0] = NAN

        return status_code

    cdef int strong_branch_probe_c(
        self,
        int var_idx,
        double new_lb,
        double new_ub,
        int iter_limit,
        double* out_obj,
        int* out_iters,
    ) noexcept nogil:
        cdef int i, j, col, total_iter = 0, status_code, prev_etas
        cdef long long prev_refactors
        cdef bint was_hot
        cdef double obj

        if new_lb > new_ub + self.primal_tol:
            out_iters[0] = 0
            out_obj[0] = INFINITY
            return LP_INFEASIBLE

        if self._ensure_sb_buffers() != 0:
            out_iters[0] = 0
            out_obj[0] = NAN
            return LP_NUMERICAL_ERROR

        memcpy(self.sb_saved_basis, self.basis, self.m * sizeof(int))
        memcpy(self.sb_saved_status, self.var_status, self.total_cols * sizeof(signed char))
        memcpy(self.sb_saved_dse, self.dse_weight, self.m * sizeof(double))
        memcpy(self.sb_saved_pi, self.pi, self.m * sizeof(double))
        memcpy(self.sb_saved_dj, self.dj, self.total_cols * sizeof(double))
        memcpy(self.sb_saved_xb, self.xB, self.m * sizeof(double))
        if self.n > 0:
            memcpy(self.sb_saved_lb, self.lb, self.n * sizeof(double))
            memcpy(self.sb_saved_ub, self.ub, self.n * sizeof(double))
        was_hot = self.has_hot_lu
        prev_refactors = self.lu.refactor_count
        prev_etas = self.lu.eta_count

        self.lb[var_idx] = new_lb
        self.ub[var_idx] = new_ub
        self.saved_node_lb[var_idx] = new_lb
        self.saved_node_ub[var_idx] = new_ub
        if self.var_status[var_idx] != ST_BASIC:
            if (not isinf(new_lb)) and (not isinf(new_ub)) and fabs(new_ub - new_lb) <= self.zero_tol:
                self.var_status[var_idx] = ST_FIXED
            elif self.var_status[var_idx] == ST_AT_LOWER and isinf(new_lb):
                self.var_status[var_idx] = ST_AT_UPPER
            elif self.var_status[var_idx] == ST_AT_UPPER and isinf(new_ub):
                self.var_status[var_idx] = ST_AT_LOWER
            elif self.var_status[var_idx] == ST_FREE:
                if not isinf(new_lb):
                    self.var_status[var_idx] = ST_AT_LOWER
                elif not isinf(new_ub):
                    self.var_status[var_idx] = ST_AT_UPPER

        status_code = self._solve_internal_c(iter_limit, not self.has_hot_lu, &total_iter)
        out_iters[0] = total_iter
        if self.perturbed:
            memcpy(self.cost, self.orig_cost, self.total_cols * sizeof(double))
            self.perturbed = False

        if status_code == LP_OPTIMAL:
            obj = self.obj_offset
            for j in range(self.n):
                if self.var_status[j] != ST_BASIC:
                    obj += self.orig_cost[j] * self._get_nonbasic_or_zero(j)
            for i in range(self.m):
                col = self.basis[i]
                if col < self.n:
                    obj += self.orig_cost[col] * self.xB[i]
            out_obj[0] = obj
        elif status_code == LP_INFEASIBLE:
            out_obj[0] = INFINITY
        else:
            out_obj[0] = NAN

        # Restore exact previous state (O(1) eta rollback preserves hot LU when no refactor occurred)
        memcpy(self.basis, self.sb_saved_basis, self.m * sizeof(int))
        memcpy(self.var_status, self.sb_saved_status, self.total_cols * sizeof(signed char))
        memcpy(self.dse_weight, self.sb_saved_dse, self.m * sizeof(double))
        memcpy(self.pi, self.sb_saved_pi, self.m * sizeof(double))
        memcpy(self.dj, self.sb_saved_dj, self.total_cols * sizeof(double))
        memcpy(self.xB, self.sb_saved_xb, self.m * sizeof(double))
        if self.n > 0:
            memcpy(self.lb, self.sb_saved_lb, self.n * sizeof(double))
            memcpy(self.ub, self.sb_saved_ub, self.n * sizeof(double))
            memcpy(self.saved_node_lb, self.sb_saved_lb, self.n * sizeof(double))
            memcpy(self.saved_node_ub, self.sb_saved_ub, self.n * sizeof(double))
        if was_hot and self.lu.refactor_count == prev_refactors and self.lu.eta_count >= prev_etas:
            if self.lu.eta_count > prev_etas:
                self.lu.truncate_etas_c(prev_etas)
            self.has_hot_lu = True
        else:
            self.has_hot_lu = False
        return status_code

    def strong_branch_probe(self, int var_idx, double new_lb, double new_ub, int iter_limit):
        cdef int total_iter = 0, status_code, prev_etas
        cdef long long prev_refactors
        cdef bint was_hot

        if new_lb > new_ub + self.primal_tol:
            return LpResult(LpStatus.INFEASIBLE, INFINITY, None, None, 0)

        if self._ensure_sb_buffers() != 0:
            raise MemoryError("Failed to allocate strong branching buffers")

        memcpy(self.sb_saved_basis, self.basis, self.m * sizeof(int))
        memcpy(self.sb_saved_status, self.var_status, self.total_cols * sizeof(signed char))
        memcpy(self.sb_saved_dse, self.dse_weight, self.m * sizeof(double))
        memcpy(self.sb_saved_pi, self.pi, self.m * sizeof(double))
        memcpy(self.sb_saved_dj, self.dj, self.total_cols * sizeof(double))
        memcpy(self.sb_saved_xb, self.xB, self.m * sizeof(double))
        if self.n > 0:
            memcpy(self.sb_saved_lb, self.lb, self.n * sizeof(double))
            memcpy(self.sb_saved_ub, self.ub, self.n * sizeof(double))
        was_hot = self.has_hot_lu
        prev_refactors = self.lu.refactor_count
        prev_etas = self.lu.eta_count

        self.lb[var_idx] = new_lb
        self.ub[var_idx] = new_ub
        self.saved_node_lb[var_idx] = new_lb
        self.saved_node_ub[var_idx] = new_ub
        if self.var_status[var_idx] != ST_BASIC:
            if (not isinf(new_lb)) and (not isinf(new_ub)) and fabs(new_ub - new_lb) <= self.zero_tol:
                self.var_status[var_idx] = ST_FIXED
            elif self.var_status[var_idx] == ST_AT_LOWER and isinf(new_lb):
                self.var_status[var_idx] = ST_AT_UPPER
            elif self.var_status[var_idx] == ST_AT_UPPER and isinf(new_ub):
                self.var_status[var_idx] = ST_AT_LOWER
            elif self.var_status[var_idx] == ST_FREE:
                if not isinf(new_lb):
                    self.var_status[var_idx] = ST_AT_LOWER
                elif not isinf(new_ub):
                    self.var_status[var_idx] = ST_AT_UPPER

        with nogil:
            status_code = self._solve_internal_c(iter_limit, not self.has_hot_lu, &total_iter)
            if self.perturbed:
                memcpy(self.cost, self.orig_cost, self.total_cols * sizeof(double))
                self.perturbed = False

        res = self._build_lp_result(status_code, total_iter)

        # Restore exact previous state (O(1) eta rollback preserves hot LU when no refactor occurred)
        memcpy(self.basis, self.sb_saved_basis, self.m * sizeof(int))
        memcpy(self.var_status, self.sb_saved_status, self.total_cols * sizeof(signed char))
        memcpy(self.dse_weight, self.sb_saved_dse, self.m * sizeof(double))
        memcpy(self.pi, self.sb_saved_pi, self.m * sizeof(double))
        memcpy(self.dj, self.sb_saved_dj, self.total_cols * sizeof(double))
        memcpy(self.xB, self.sb_saved_xb, self.m * sizeof(double))
        if self.n > 0:
            memcpy(self.lb, self.sb_saved_lb, self.n * sizeof(double))
            memcpy(self.ub, self.sb_saved_ub, self.n * sizeof(double))
            memcpy(self.saved_node_lb, self.sb_saved_lb, self.n * sizeof(double))
            memcpy(self.saved_node_ub, self.sb_saved_ub, self.n * sizeof(double))
        if was_hot and self.lu.refactor_count == prev_refactors and self.lu.eta_count >= prev_etas:
            if self.lu.eta_count > prev_etas:
                self.lu.truncate_etas_c(prev_etas)
            self.has_hot_lu = True
        else:
            self.has_hot_lu = False
        return res

    cdef void extract_tableau_row_c(self, int basic_row_pos, double* alpha_out) noexcept nogil:
        if not self.has_hot_lu:
            self._refactorize_and_compute_state(True)
        memset(self.rho_work, 0, self.m * sizeof(double))
        self.rho_work[basic_row_pos] = 1.0
        self.lu.btran_c(self.rho_work)
        self.matrix.compute_pivot_row_c(self.rho_work, alpha_out)

    def extract_tableau_row(self, int basic_row_pos, double[::1] alpha_out=None):
        if alpha_out is None:
            out_arr = np.empty(self.total_cols, dtype=np.float64)
            alpha_out = out_arr
        else:
            out_arr = None
        if alpha_out.shape[0] < self.total_cols:
            raise ValueError("alpha_out buffer smaller than total_cols")
        if self.total_cols > 0:
            with nogil:
                self.extract_tableau_row_c(basic_row_pos, &alpha_out[0])
        return out_arr if out_arr is not None else np.asarray(alpha_out)

    cdef int _solve_internal_c(self, int max_iter, bint need_refactor, int* total_iter_out) noexcept nogil:
        cdef int i, j, total_iter = 0, iter_step = 0, cleanup_iter = 0
        cdef int p1_status, feas_check, status, p1, rem
        cdef bint any_dual_infeas, still_dual_infeas
        cdef signed char st
        cdef double max_pi, ap, d_check_tol

        memcpy(self.cost, self.orig_cost, self.total_cols * sizeof(double))
        self.perturbed = False

        if need_refactor or (not self.has_hot_lu):
            if not self._refactorize_and_compute_state(True):
                total_iter_out[0] = 0
                return LP_NUMERICAL_ERROR
        else:
            self._compute_duals_and_reduced_costs()
            self._compute_basic_values()

        any_dual_infeas = self._enforce_dual_feasibility_by_flipping()

        if any_dual_infeas:
            p1_status = self._run_dual_phase_one(max_iter - total_iter)
            if p1_status == LP_ITERATION_LIMIT:
                total_iter_out[0] = total_iter
                return LP_ITERATION_LIMIT
            if p1_status == LP_UNBOUNDED:
                feas_check = self._check_primal_feasibility_with_zero_cost(max_iter)
                total_iter_out[0] = total_iter
                if feas_check == LP_INFEASIBLE:
                    return LP_INFEASIBLE
                if feas_check == LP_OPTIMAL:
                    return LP_UNBOUNDED
                return feas_check
            if p1_status != LP_OPTIMAL:
                total_iter_out[0] = total_iter
                return p1_status

            if self.n > 0:
                memcpy(self.lb, self.saved_node_lb, self.n * sizeof(double))
                memcpy(self.ub, self.saved_node_ub, self.n * sizeof(double))
            if self.orig_num_rows > 0:
                for i in range(self.base_m):
                    self.lb[self.n + i] = self.model_row_lhs[i]
                    self.ub[self.n + i] = self.model_row_rhs[i]
            self._restore_statuses_after_phase_one()
            self._compute_basic_values()

        # Dual Phase 2
        status = self._run_dual_loop(max_iter - total_iter, False, &iter_step)
        total_iter += iter_step

        if self.perturbed and status == LP_OPTIMAL:
            self.perturbed = False
            memcpy(self.cost, self.orig_cost, self.total_cols * sizeof(double))
            if not self._refactorize_and_compute_state(False):
                total_iter_out[0] = total_iter
                return LP_NUMERICAL_ERROR
            still_dual_infeas = self._enforce_dual_feasibility_by_flipping()
            if still_dual_infeas:
                rem = max_iter - total_iter
                if rem < 200:
                    rem = 200
                p1 = self._run_dual_phase_one(rem)
                if p1 == LP_UNBOUNDED:
                    feas_check = self._check_primal_feasibility_with_zero_cost(rem)
                    total_iter_out[0] = total_iter
                    if feas_check == LP_INFEASIBLE:
                        return LP_INFEASIBLE
                    if feas_check == LP_OPTIMAL:
                        return LP_UNBOUNDED
                    return feas_check
                elif p1 != LP_OPTIMAL:
                    total_iter_out[0] = total_iter
                    return p1
                if self.n > 0:
                    memcpy(self.lb, self.saved_node_lb, self.n * sizeof(double))
                    memcpy(self.ub, self.saved_node_ub, self.n * sizeof(double))
                self._restore_statuses_after_phase_one()
                self._compute_basic_values()
            rem = max_iter - total_iter
            if rem < 200:
                rem = 200
            if rem > (4 * self.m if 4 * self.m > 500 else 500):
                rem = 4 * self.m if 4 * self.m > 500 else 500
            status = self._run_dual_loop(rem, True, &cleanup_iter)
            total_iter += cleanup_iter

        if status == LP_OPTIMAL:
            if self.lu.singular:
                total_iter_out[0] = total_iter
                return LP_NUMERICAL_ERROR
            self._compute_duals_and_reduced_costs()
            max_pi = 0.0
            for i in range(self.m):
                ap = fabs(self.pi[i])
                if ap > max_pi:
                    max_pi = ap
            for j in range(self.total_cols):
                st = self.var_status[j]
                if st == ST_BASIC or st == ST_FIXED:
                    continue
                d_check_tol = 1e-4 * (1.0 + fabs(self.orig_cost[j])) + 1e-10 * max_pi
                if (
                    (st == ST_AT_LOWER and self.dj[j] < -d_check_tol)
                    or (st == ST_AT_UPPER and self.dj[j] > d_check_tol)
                    or (st == ST_FREE and fabs(self.dj[j]) > d_check_tol)
                ):
                    total_iter_out[0] = total_iter
                    return LP_NUMERICAL_ERROR

        total_iter_out[0] = total_iter
        return status

    cdef bint _enforce_dual_feasibility_by_flipping(self) noexcept nogil:
        cdef int j
        cdef bint any_infeas = False, flipped = False
        cdef signed char st
        cdef double d, d_tol = self.dual_tol
        cdef bint finite_lb, finite_ub

        for j in range(self.total_cols):
            st = self.var_status[j]
            if st == ST_BASIC or st == ST_FIXED:
                continue
            d = self.dj[j]
            finite_lb = not isinf(self.lb[j])
            finite_ub = not isinf(self.ub[j])
            if st == ST_AT_LOWER and d < -d_tol:
                if finite_ub:
                    self.var_status[j] = ST_AT_UPPER
                    flipped = True
                else:
                    any_infeas = True
            elif st == ST_AT_UPPER and d > d_tol:
                if finite_lb:
                    self.var_status[j] = ST_AT_LOWER
                    flipped = True
                else:
                    any_infeas = True
            elif st == ST_FREE and fabs(d) > d_tol:
                any_infeas = True

        if flipped and (not any_infeas):
            self._compute_basic_values()
        return any_infeas

    cdef int _run_dual_phase_one(self, int max_iter) noexcept nogil:
        cdef int i, j, iter_out = 0, cleanup_iter = 0, p1, rem
        cdef bint f_lb, f_ub, was_perturbed = self.perturbed
        cdef signed char st
        cdef double p1_obj
        cdef double* true_lb = <double*>malloc(self.total_cols * sizeof(double))
        cdef double* true_ub = <double*>malloc(self.total_cols * sizeof(double))
        cdef double* saved_cost = <double*>malloc(self.total_cols * sizeof(double))
        if true_lb == NULL or true_ub == NULL or saved_cost == NULL:
            if true_lb != NULL: free(true_lb)
            if true_ub != NULL: free(true_ub)
            if saved_cost != NULL: free(saved_cost)
            return LP_NUMERICAL_ERROR

        memcpy(true_lb, self.lb, self.total_cols * sizeof(double))
        memcpy(true_ub, self.ub, self.total_cols * sizeof(double))
        memcpy(saved_cost, self.cost, self.total_cols * sizeof(double))
        self.perturbed = False

        for j in range(self.total_cols):
            f_lb = not isinf(true_lb[j])
            f_ub = not isinf(true_ub[j])
            if f_lb and f_ub:
                self.lb[j] = 0.0
                self.ub[j] = 0.0
                if self.var_status[j] != ST_BASIC:
                    self.var_status[j] = ST_FIXED
            elif f_lb:
                self.lb[j] = 0.0
                self.ub[j] = 1.0
                if self.var_status[j] != ST_BASIC:
                    self.var_status[j] = ST_AT_LOWER if self.dj[j] >= -self.dual_tol else ST_AT_UPPER
            elif f_ub:
                self.lb[j] = -1.0
                self.ub[j] = 0.0
                if self.var_status[j] != ST_BASIC:
                    self.var_status[j] = ST_AT_UPPER if self.dj[j] <= self.dual_tol else ST_AT_LOWER
            else:
                self.lb[j] = -1.0
                self.ub[j] = 1.0
                if self.var_status[j] != ST_BASIC:
                    self.var_status[j] = ST_AT_LOWER if self.dj[j] >= 0.0 else ST_AT_UPPER

        self._compute_basic_values()
        # Allow anti-cycling cost perturbation during Dual Phase 1
        p1 = self._run_dual_loop(max_iter, False, &iter_out)

        if self.perturbed and p1 == LP_OPTIMAL:
            memcpy(self.cost, saved_cost, self.total_cols * sizeof(double))
            self.perturbed = False
            if not self._refactorize_and_compute_state(False):
                memcpy(self.cost, saved_cost, self.total_cols * sizeof(double))
                self.perturbed = was_perturbed
                memcpy(self.lb, true_lb, self.total_cols * sizeof(double))
                memcpy(self.ub, true_ub, self.total_cols * sizeof(double))
                free(true_lb)
                free(true_ub)
                free(saved_cost)
                return LP_NUMERICAL_ERROR
            for j in range(self.total_cols):
                st = self.var_status[j]
                if st == ST_BASIC or st == ST_FIXED:
                    continue
                if st == ST_AT_LOWER and self.dj[j] < -self.dual_tol:
                    self.var_status[j] = ST_AT_UPPER
                elif st == ST_AT_UPPER and self.dj[j] > self.dual_tol:
                    self.var_status[j] = ST_AT_LOWER
            self._compute_basic_values()
            rem = max_iter - iter_out
            if rem < 200:
                rem = 200
            if rem > (4 * self.m if 4 * self.m > 500 else 500):
                rem = 4 * self.m if 4 * self.m > 500 else 500
            p1 = self._run_dual_loop(rem, True, &cleanup_iter)

        memcpy(self.cost, saved_cost, self.total_cols * sizeof(double))
        self.perturbed = was_perturbed

        p1_obj = 0.0
        for i in range(self.m):
            p1_obj += self.cost[self.basis[i]] * self.xB[i]
        for j in range(self.total_cols):
            if self.var_status[j] != ST_BASIC:
                p1_obj += self.cost[j] * self._get_nonbasic_or_zero(j)

        memcpy(self.lb, true_lb, self.total_cols * sizeof(double))
        memcpy(self.ub, true_ub, self.total_cols * sizeof(double))
        free(true_lb)
        free(true_ub)
        free(saved_cost)

        if p1 != LP_OPTIMAL:
            return p1
        if p1_obj < -10.0 * self.dual_tol:
            return LP_UNBOUNDED
        return LP_OPTIMAL

    cdef void _restore_statuses_after_phase_one(self) noexcept nogil:
        cdef int j
        cdef bint f_lb, f_ub
        for j in range(self.total_cols):
            if self.var_status[j] == ST_BASIC:
                continue
            f_lb = not isinf(self.lb[j])
            f_ub = not isinf(self.ub[j])
            if f_lb and f_ub:
                if fabs(self.ub[j] - self.lb[j]) <= self.zero_tol:
                    self.var_status[j] = ST_FIXED
                else:
                    self.var_status[j] = ST_AT_LOWER if self.dj[j] >= 0.0 else ST_AT_UPPER
            elif f_lb:
                self.var_status[j] = ST_AT_LOWER
            elif f_ub:
                self.var_status[j] = ST_AT_UPPER
            else:
                self.var_status[j] = ST_FREE

    cdef int _check_primal_feasibility_with_zero_cost(self, int max_iter) noexcept nogil:
        cdef int iter_out = 0, st
        cdef double* saved_c = <double*>malloc(self.total_cols * sizeof(double))
        if saved_c == NULL:
            return LP_NUMERICAL_ERROR
        memcpy(saved_c, self.cost, self.total_cols * sizeof(double))
        memset(self.cost, 0, self.total_cols * sizeof(double))
        self._init_all_logical_basis_c()
        if not self._refactorize_and_compute_state(True):
            memcpy(self.cost, saved_c, self.total_cols * sizeof(double))
            free(saved_c)
            self.has_hot_lu = False
            return LP_NUMERICAL_ERROR
        st = self._run_dual_loop(max_iter, True, &iter_out)
        memcpy(self.cost, saved_c, self.total_cols * sizeof(double))
        free(saved_c)
        self.has_hot_lu = False
        return st

    cdef int _run_dual_loop(self, int max_iter, bint disable_perturbation, int* iter_out) noexcept nogil:
        cdef int it = 0, degen_count = 0, perturb_level = 0, i, j, k, idx, col, leave_row, best_bland_col, min_col
        cdef int cand_count, num_flips, enter_idx, enter_col, leave_col, f_col, ghost_rejections
        cdef signed char st
        cdef bint recheck_infeas, can_flip, ftran_ineligible, use_bland
        cdef double p_tol = self.primal_tol
        cdef double d_tol = self.dual_tol
        cdef double piv_tol = self.pivot_tol
        cdef double best_score, leave_infeas, leave_delta, val, lo, hi, infeas, delta, w, score
        cdef double rho_norm_sq, a, s, s_ftran, abs_a, r, remaining_infeas, theta_stop, rng, slope_red
        cdef double best_abs_alpha, d_abs, relaxed_ratio, pivot_alpha, pivot_ftran, piv_tol_rel
        cdef double abs_pa, abs_pf, max_p, theta, delta_x, target_leave_val, delta_leave, delta_enter
        cdef double enter_old_val, enter_new_val, dual_shift, w_leave, inv_piv, inv_piv_sq, di, ratio, nw

        while it < max_iter:
            use_bland = (disable_perturbation and degen_count >= 40) or (perturb_level >= 3 and degen_count >= 80)

            # 1. Pricing: DSE normally, or exact Bland's rule on persistent unperturbed degeneracy
            leave_row = -1
            best_score = 0.0
            best_bland_col = 2147483647
            leave_infeas = 0.0
            leave_delta = 0.0

            for i in range(self.m):
                col = self.basis[i]
                val = self.xB[i]
                lo = self.lb[col]
                hi = self.ub[col]
                infeas = 0.0
                delta = 0.0
                if (not isinf(lo)) and val < lo - p_tol:
                    infeas = lo - val
                    delta = 1.0
                elif (not isinf(hi)) and val > hi + p_tol:
                    infeas = val - hi
                    delta = -1.0
                if infeas > 0.0:
                    if use_bland:
                        if col < best_bland_col:
                            best_bland_col = col
                            leave_row = i
                            leave_infeas = infeas
                            leave_delta = delta
                    else:
                        w = self.dse_weight[i]
                        if w < 1e-6:
                            w = 1e-6
                        score = (infeas * infeas) / w
                        if score > best_score:
                            best_score = score
                            leave_row = i
                            leave_infeas = infeas
                            leave_delta = delta

            if leave_row < 0:
                if self.lu.eta_count > 0:
                    if not self._refactorize_and_compute_state(False):
                        iter_out[0] = it
                        return LP_NUMERICAL_ERROR
                    recheck_infeas = False
                    for i in range(self.m):
                        col = self.basis[i]
                        if ((not isinf(self.lb[col])) and self.xB[i] < self.lb[col] - p_tol) or (
                            (not isinf(self.ub[col])) and self.xB[i] > self.ub[col] + p_tol
                        ):
                            recheck_infeas = True
                            break
                    if recheck_infeas:
                        continue
                iter_out[0] = it
                return LP_OPTIMAL

            # 2. BTRAN e_leave_row -> rho, update DSE weight, compute pivot row alpha
            memset(self.rho_work, 0, self.m * sizeof(double))
            self.rho_work[leave_row] = 1.0
            self.lu.btran_c(self.rho_work)

            rho_norm_sq = 0.0
            for i in range(self.m):
                rho_norm_sq += self.rho_work[i] * self.rho_work[i]
            self.dse_weight[leave_row] = rho_norm_sq if rho_norm_sq > 1e-6 else 1e-6

            self.matrix.compute_pivot_row_c(self.rho_work, self.alpha_work)

            # 3-5. Collect eligible nonbasics, BFRT+Harris selection, FTRAN stability check
            # (with up to 4 ghost-pivot rejections if BTRAN disagrees with FTRAN on a fresh LU)
            ghost_rejections = 0
            while True:
                cand_count = 0
                for j in range(self.total_cols):
                    st = self.var_status[j]
                    if st == ST_BASIC or st == ST_FIXED:
                        continue
                    a = self.alpha_work[j]
                    s = leave_delta * a
                    if st == ST_AT_LOWER:
                        if s < -piv_tol:
                            abs_a = -s
                            r = (self.dj[j] if self.dj[j] > 0.0 else 0.0) / abs_a
                            self.cand_col[cand_count] = j
                            self.cand_ratio[cand_count] = r
                            self.cand_abs_alpha[cand_count] = abs_a
                            self.cand_order[cand_count] = cand_count
                            cand_count += 1
                    elif st == ST_AT_UPPER:
                        if s > piv_tol:
                            abs_a = s
                            r = (-self.dj[j] if -self.dj[j] > 0.0 else 0.0) / abs_a
                            self.cand_col[cand_count] = j
                            self.cand_ratio[cand_count] = r
                            self.cand_abs_alpha[cand_count] = abs_a
                            self.cand_order[cand_count] = cand_count
                            cand_count += 1
                    elif st == ST_FREE:
                        abs_a = fabs(s)
                        if abs_a > piv_tol:
                            self.cand_col[cand_count] = j
                            self.cand_ratio[cand_count] = 0.0
                            self.cand_abs_alpha[cand_count] = abs_a
                            self.cand_order[cand_count] = cand_count
                            cand_count += 1

                if cand_count == 0:
                    if self.lu.eta_count > 0:
                        if not self._refactorize_and_compute_state(False):
                            iter_out[0] = it
                            return LP_NUMERICAL_ERROR
                        cand_count = -1
                        break
                    iter_out[0] = it
                    if self.lu.singular or ghost_rejections > 0:
                        return LP_NUMERICAL_ERROR
                    return LP_INFEASIBLE

                # 4. BFRT + Harris two-pass selection (or Bland's rule on persistent degeneracy)
                self._sort_candidates_by_ratio(cand_count)

                remaining_infeas = leave_infeas
                num_flips = 0
                theta_stop = self.cand_ratio[self.cand_order[0]]

                if use_bland:
                    enter_idx = self.cand_order[0]
                    min_col = self.cand_col[enter_idx]
                    for k in range(1, cand_count):
                        idx = self.cand_order[k]
                        if self.cand_ratio[idx] <= theta_stop + 1e-12:
                            if self.cand_col[idx] < min_col:
                                min_col = self.cand_col[idx]
                                enter_idx = idx
                        else:
                            break
                else:
                    for k in range(cand_count):
                        idx = self.cand_order[k]
                        col = self.cand_col[idx]
                        theta_stop = self.cand_ratio[idx]

                        can_flip = (
                            self.var_status[col] != ST_FREE
                            and (not isinf(self.lb[col]))
                            and (not isinf(self.ub[col]))
                            and num_flips < 20
                        )
                        if can_flip:
                            rng = self.ub[col] - self.lb[col]
                            slope_red = self.cand_abs_alpha[idx] * rng
                            if remaining_infeas - slope_red > p_tol:
                                remaining_infeas -= slope_red
                                num_flips += 1
                                continue
                        break

                    if num_flips >= cand_count:
                        if self.lu.eta_count > 0:
                            if not self._refactorize_and_compute_state(False):
                                iter_out[0] = it
                                return LP_NUMERICAL_ERROR
                            cand_count = -1
                            break
                        iter_out[0] = it
                        if self.lu.singular or ghost_rejections > 0:
                            return LP_NUMERICAL_ERROR
                        return LP_INFEASIBLE

                    enter_idx = self.cand_order[num_flips]
                    best_abs_alpha = self.cand_abs_alpha[enter_idx]
                    for k in range(num_flips + 1, cand_count):
                        idx = self.cand_order[k]
                        col = self.cand_col[idx]
                        if self.var_status[col] == ST_FREE:
                            d_abs = 0.0
                        elif self.var_status[col] == ST_AT_LOWER:
                            d_abs = self.dj[col]
                        else:
                            d_abs = -self.dj[col]
                        relaxed_ratio = ((d_abs - d_tol) if (d_abs - d_tol) > 0.0 else 0.0) / self.cand_abs_alpha[idx]
                        if relaxed_ratio <= theta_stop + 1e-12:
                            if self.cand_abs_alpha[idx] > best_abs_alpha:
                                best_abs_alpha = self.cand_abs_alpha[idx]
                                enter_idx = idx
                        elif self.cand_ratio[idx] > theta_stop + d_tol / piv_tol:
                            break

                enter_col = self.cand_col[enter_idx]
                pivot_alpha = self.alpha_work[enter_col]

                # 5. FTRAN entering column
                self.matrix.extract_col_c(enter_col, self.ftran_work)
                self.lu.ftran_c(self.ftran_work)
                pivot_ftran = self.ftran_work[leave_row]

                abs_pa = fabs(pivot_alpha)
                abs_pf = fabs(pivot_ftran)
                max_p = abs_pa if abs_pa > abs_pf else abs_pf
                piv_tol_rel = 1e-5 * max_p
                if piv_tol_rel < 1e-8:
                    piv_tol_rel = 1e-8
                s_ftran = leave_delta * pivot_ftran
                ftran_ineligible = (
                    (self.var_status[enter_col] == ST_AT_LOWER and s_ftran > -piv_tol)
                    or (self.var_status[enter_col] == ST_AT_UPPER and s_ftran < piv_tol)
                    or (self.var_status[enter_col] == ST_FREE and fabs(s_ftran) < piv_tol)
                )
                if ftran_ineligible or fabs(pivot_ftran - pivot_alpha) > piv_tol_rel:
                    if self.lu.eta_count > 0:
                        if not self._refactorize_and_compute_state(False):
                            iter_out[0] = it
                            return LP_NUMERICAL_ERROR
                        cand_count = -1
                        break
                    if ftran_ineligible:
                        if ghost_rejections < 4:
                            self.alpha_work[enter_col] = 0.0
                            ghost_rejections += 1
                            continue
                        iter_out[0] = it
                        return LP_NUMERICAL_ERROR
                break

            if cand_count < 0:
                continue

            # Dual step theta >= 0
            if self.var_status[enter_col] == ST_FREE:
                theta = 0.0
            elif self.var_status[enter_col] == ST_AT_LOWER:
                theta = self.dj[enter_col] / abs_pa
                if theta < 0.0:
                    theta = 0.0
            else:
                theta = -self.dj[enter_col] / abs_pa
                if theta < 0.0:
                    theta = 0.0

            # Apply BFRT flips
            if num_flips > 0:
                memset(self.flip_rhs_work, 0, self.m * sizeof(double))
                for k in range(num_flips):
                    f_col = self.cand_col[self.cand_order[k]]
                    rng = self.ub[f_col] - self.lb[f_col]
                    if self.var_status[f_col] == ST_AT_LOWER:
                        delta_x = rng
                        self.var_status[f_col] = ST_AT_UPPER
                    else:
                        delta_x = -rng
                        self.var_status[f_col] = ST_AT_LOWER
                    self.matrix.axpy_col_c(f_col, delta_x, self.flip_rhs_work)
                self.lu.ftran_c(self.flip_rhs_work)
                for i in range(self.m):
                    self.xB[i] -= self.flip_rhs_work[i]

            # 6. tau = B^-1 rho for exact DSE update
            memcpy(self.tau_work, self.rho_work, self.m * sizeof(double))
            self.lu.ftran_c(self.tau_work)

            # Update primal basic values xB
            leave_col = self.basis[leave_row]
            target_leave_val = self.lb[leave_col] if leave_delta > 0.0 else self.ub[leave_col]
            delta_leave = target_leave_val - self.xB[leave_row]
            delta_enter = -delta_leave / pivot_ftran

            enter_old_val = self._get_nonbasic_or_zero(enter_col)
            enter_new_val = enter_old_val + delta_enter

            for i in range(self.m):
                if i != leave_row:
                    self.xB[i] -= self.ftran_work[i] * delta_enter
            self.xB[leave_row] = enter_new_val

            # Update duals pi and reduced costs dj
            dual_shift = leave_delta * theta
            if dual_shift != 0.0:
                for i in range(self.m):
                    self.pi[i] -= dual_shift * self.rho_work[i]
                for j in range(self.total_cols):
                    if self.var_status[j] != ST_BASIC:
                        self.dj[j] += dual_shift * self.alpha_work[j]
            self.dj[leave_col] = dual_shift
            self.dj[enter_col] = 0.0

            # Update DSE weights (Forrest-Goldfarb)
            w_leave = self.dse_weight[leave_row]
            inv_piv = 1.0 / pivot_ftran
            inv_piv_sq = inv_piv * inv_piv
            for i in range(self.m):
                if i == leave_row:
                    nw = w_leave * inv_piv_sq
                    self.dse_weight[i] = nw if nw > 1e-6 else 1e-6
                else:
                    di = self.ftran_work[i]
                    if di != 0.0:
                        ratio = di * inv_piv
                        nw = self.dse_weight[i] - 2.0 * ratio * self.tau_work[i] + ratio * ratio * w_leave
                        self.dse_weight[i] = nw if nw > 1e-4 else 1e-4

            # Update basis and statuses
            self.basis[leave_row] = enter_col
            self.var_status[enter_col] = ST_BASIC
            if (not isinf(self.lb[leave_col])) and (not isinf(self.ub[leave_col])) and fabs(self.ub[leave_col] - self.lb[leave_col]) <= self.zero_tol:
                self.var_status[leave_col] = ST_FIXED
            else:
                self.var_status[leave_col] = ST_AT_LOWER if leave_delta > 0.0 else ST_AT_UPPER

            # Record eta update
            if self.lu.update_c(leave_row, self.ftran_work, pivot_ftran) != 0:
                iter_out[0] = it
                return LP_NUMERICAL_ERROR

            # Degeneracy detection (any zero dual step theta <= 1e-13, including BFRT zero-step flips)
            if theta <= 1e-13:
                degen_count += 1
                if not disable_perturbation:
                    if perturb_level == 0 and degen_count >= 25:
                        self._apply_cost_perturbation(1e-7, 1)
                        perturb_level = 1
                        degen_count = 0
                    elif perturb_level == 1 and degen_count >= 60:
                        self._apply_cost_perturbation(1e-6, 2)
                        perturb_level = 2
                        degen_count = 0
                    elif perturb_level == 2 and degen_count >= 100:
                        self._apply_cost_perturbation(1e-5, 3)
                        perturb_level = 3
                        degen_count = 0
            else:
                degen_count = 0

            it += 1
            if self.lu.needs_refactor_c():
                if not self._refactorize_and_compute_state(False):
                    iter_out[0] = it
                    return LP_NUMERICAL_ERROR

        iter_out[0] = it
        return LP_ITERATION_LIMIT

    cdef void _apply_cost_perturbation(self, double base_scale, int seed) noexcept nogil:
        cdef int j
        cdef unsigned int h
        cdef signed char st
        cdef double jitter, mag
        self.perturbed = True
        for j in range(self.total_cols):
            st = self.var_status[j]
            if st == ST_BASIC or st == ST_FIXED or st == ST_FREE:
                continue
            h = (<unsigned int>(j + 1) * 2654435761U + <unsigned int>seed * 1013904223U) & 0xFFFFU
            jitter = 0.5 + (<double>h / 65535.0)
            mag = base_scale * (1.0 + fabs(self.cost[j])) * jitter
            if st == ST_AT_LOWER:
                self.cost[j] += mag
                self.dj[j] += mag
            elif st == ST_AT_UPPER:
                self.cost[j] -= mag
                self.dj[j] -= mag

    cdef void _sort_candidates_by_ratio(self, int count) noexcept nogil:
        cdef int i, j, key
        cdef double key_r
        if count <= 1:
            return
        if count <= 32:
            for i in range(1, count):
                key = self.cand_order[i]
                key_r = self.cand_ratio[key]
                j = i - 1
                while j >= 0 and self.cand_ratio[self.cand_order[j]] > key_r:
                    self.cand_order[j + 1] = self.cand_order[j]
                    j -= 1
                self.cand_order[j + 1] = key
            return
        self._merge_sort_candidates(0, count)

    cdef void _merge_sort_candidates(self, int start, int end) noexcept nogil:
        cdef int i, j, k, mid, key
        cdef double key_r
        if end - start <= 16:
            for i in range(start + 1, end):
                key = self.cand_order[i]
                key_r = self.cand_ratio[key]
                j = i - 1
                while j >= start and self.cand_ratio[self.cand_order[j]] > key_r:
                    self.cand_order[j + 1] = self.cand_order[j]
                    j -= 1
                self.cand_order[j + 1] = key
            return
        mid = (start + end) >> 1
        self._merge_sort_candidates(start, mid)
        self._merge_sort_candidates(mid, end)
        memcpy(self.tmp_sort_order + start, self.cand_order + start, (end - start) * sizeof(int))
        i = start
        j = mid
        k = start
        while i < mid and j < end:
            if self.cand_ratio[self.tmp_sort_order[i]] <= self.cand_ratio[self.tmp_sort_order[j]]:
                self.cand_order[k] = self.tmp_sort_order[i]
                i += 1
            else:
                self.cand_order[k] = self.tmp_sort_order[j]
                j += 1
            k += 1
        while i < mid:
            self.cand_order[k] = self.tmp_sort_order[i]
            i += 1
            k += 1
        while j < end:
            self.cand_order[k] = self.tmp_sort_order[j]
            j += 1
            k += 1

    cdef bint _refactorize_and_compute_state(self, bint allow_repair) noexcept nogil:
        cdef int i
        cdef bint ok = self.lu.factorize_c(self.matrix, self.basis, self.m)
        if not ok:
            if not allow_repair:
                self.has_hot_lu = False
                return False
            self._repair_singular_basis()
            ok = self.lu.factorize_c(self.matrix, self.basis, self.m)
            if not ok:
                self._init_all_logical_basis_c()
                ok = self.lu.factorize_c(self.matrix, self.basis, self.m)
                if not ok:
                    self.has_hot_lu = False
                    return False
        self.has_hot_lu = not self.lu.singular
        if not self.has_hot_lu:
            return False
        self._compute_duals_and_reduced_costs()
        self._compute_basic_values()
        for i in range(self.m):
            if self.dse_weight[i] < 1e-4 or isnan(self.dse_weight[i]) or isinf(self.dse_weight[i]):
                self.dse_weight[i] = 1.0
        return True

    cdef void _repair_singular_basis(self) noexcept nogil:
        cdef int i, s, pos, old_col, next_row, sing_cnt = self.lu.singular_count
        cdef bint is_sing
        cdef unsigned char* basic_present = <unsigned char*>calloc(self.total_cols, sizeof(unsigned char))
        cdef unsigned char* row_covered = <unsigned char*>calloc(self.m, sizeof(unsigned char))
        if basic_present == NULL or row_covered == NULL:
            if basic_present != NULL: free(basic_present)
            if row_covered != NULL: free(row_covered)
            self._init_all_logical_basis_c()
            return

        for i in range(self.m):
            if 0 <= self.basis[i] < self.total_cols:
                basic_present[self.basis[i]] = 1

        for i in range(self.m):
            is_sing = False
            for s in range(sing_cnt):
                if self.lu.singular_positions[s] == i:
                    is_sing = True
                    break
            if (not is_sing) and self.basis[i] >= self.n:
                row_covered[self.basis[i] - self.n] = 1

        next_row = 0
        for s in range(sing_cnt):
            pos = self.lu.singular_positions[s]
            old_col = self.basis[pos]
            while next_row < self.m and (row_covered[next_row] or basic_present[self.n + next_row]):
                next_row += 1
            if next_row < self.m:
                basic_present[old_col] = 0
                self.var_status[old_col] = self._choose_initial_nonbasic_status(old_col, self.orig_cost[old_col])
                self.basis[pos] = self.n + next_row
                self.var_status[self.n + next_row] = ST_BASIC
                basic_present[self.n + next_row] = 1
                row_covered[next_row] = 1
                self.dse_weight[pos] = 1.0
            else:
                free(basic_present)
                free(row_covered)
                self._init_all_logical_basis_c()
                return

        free(basic_present)
        free(row_covered)

    cdef void _compute_duals_and_reduced_costs(self) noexcept nogil:
        cdef int i, j
        for i in range(self.m):
            self.pi[i] = self.cost[self.basis[i]]
        self.lu.btran_c(self.pi)
        for j in range(self.total_cols):
            if self.var_status[j] == ST_BASIC:
                self.dj[j] = 0.0
            else:
                self.dj[j] = self.cost[j] - self.matrix.dot_col_c(j, self.pi)

    cdef void _compute_basic_values(self) noexcept nogil:
        cdef int j
        cdef signed char st
        cdef double val
        memset(self.rhs_work, 0, self.m * sizeof(double))
        for j in range(self.total_cols):
            st = self.var_status[j]
            if st == ST_BASIC or st == ST_FREE:
                continue
            val = self.ub[j] if st == ST_AT_UPPER else self.lb[j]
            if val != 0.0 and (not isinf(val)):
                self.matrix.axpy_col_c(j, -val, self.rhs_work)
        self.lu.ftran_c(self.rhs_work)
        memcpy(self.xB, self.rhs_work, self.m * sizeof(double))
