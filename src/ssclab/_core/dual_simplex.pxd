# cython: language_level=3

from ssclab._core.sparse_matrix cimport SparseMatrix
from ssclab._core.sparse_lu cimport SparseLU


cdef enum LpStatusCode:
    LP_OPTIMAL = 0
    LP_INFEASIBLE = 1
    LP_UNBOUNDED = 2
    LP_ITERATION_LIMIT = 3
    LP_NUMERICAL_ERROR = 4


cdef class DualSimplexSolver:
    cdef object model
    cdef object config
    cdef public SparseMatrix matrix
    cdef public SparseLU lu

    cdef int n
    cdef int base_m
    cdef int orig_num_rows
    cdef int m
    cdef int total_cols
    cdef double obj_offset

    # Cached config tolerances for nogil access
    cdef double primal_tol
    cdef double dual_tol
    cdef double pivot_tol
    cdef double zero_tol

    # Allocated capacities
    cdef int row_cap
    cdef int col_cap

    # Base model arrays copied into C buffers for nogil
    cdef double* model_obj
    cdef double* model_lb
    cdef double* model_ub
    cdef double* model_row_lhs
    cdef double* model_row_rhs

    # Working solver arrays
    cdef double* cost
    cdef double* orig_cost
    cdef double* lb
    cdef double* ub
    cdef double* saved_node_lb
    cdef double* saved_node_ub

    cdef int* basis
    cdef signed char* var_status
    cdef double* xB
    cdef double* pi
    cdef double* dj
    cdef double* dse_weight

    cdef bint has_hot_lu
    cdef bint perturbed

    # Reusable work arrays
    cdef double* rho_work
    cdef double* ftran_work
    cdef double* tau_work
    cdef double* rhs_work
    cdef double* alpha_work
    cdef double* flip_rhs_work

    cdef int* cand_col
    cdef double* cand_ratio
    cdef double* cand_abs_alpha
    cdef int* cand_order
    cdef int* tmp_sort_order

    # Strong branching saved state buffers
    cdef int sb_row_cap
    cdef int sb_col_cap
    cdef int* sb_saved_basis
    cdef signed char* sb_saved_status
    cdef double* sb_saved_dse
    cdef double* sb_saved_pi
    cdef double* sb_saved_dj
    cdef double* sb_saved_xb
    cdef double* sb_saved_lb
    cdef double* sb_saved_ub

    cdef int _allocate_capacity(self, int req_row_cap) noexcept nogil
    cdef int _ensure_sb_buffers(self) noexcept nogil
    cdef void _init_all_logical_basis_c(self) noexcept nogil
    cdef signed char _choose_initial_nonbasic_status(self, int j, double rc) noexcept nogil
    cdef double _get_nonbasic_or_zero(self, int j) noexcept nogil
    cdef double _get_current_var_value_c(self, int col) noexcept nogil
    cdef bint _enforce_dual_feasibility_by_flipping(self) noexcept nogil
    cdef int _run_dual_phase_one(self, int max_iter) noexcept nogil
    cdef void _restore_statuses_after_phase_one(self) noexcept nogil
    cdef int _check_primal_feasibility_with_zero_cost(self, int max_iter) noexcept nogil
    cdef int _run_dual_loop(self, int max_iter, bint disable_perturbation, int* iter_out) noexcept nogil
    cdef void _apply_cost_perturbation(self, double base_scale, int seed) noexcept nogil
    cdef void _sort_candidates_by_ratio(self, int count) noexcept nogil
    cdef void _merge_sort_candidates(self, int start, int end) noexcept nogil
    cdef bint _refactorize_and_compute_state(self, bint allow_repair) noexcept nogil
    cdef void _repair_singular_basis(self) noexcept nogil
    cdef void _compute_duals_and_reduced_costs(self) noexcept nogil
    cdef void _compute_basic_values(self) noexcept nogil
    cdef int _solve_internal_c(self, int max_iter, bint need_refactor, int* total_iter_out) noexcept nogil
    cdef void extract_tableau_row_c(self, int basic_row_pos, double* alpha_out) noexcept nogil
    cdef void truncate_cuts_c(self, int target_m) noexcept nogil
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
    ) noexcept nogil
    cdef int strong_branch_probe_c(
        self,
        int var_idx,
        double new_lb,
        double new_ub,
        int iter_limit,
        double* out_obj,
        int* out_iters,
    ) noexcept nogil
