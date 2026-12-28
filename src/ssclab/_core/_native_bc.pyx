# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Native C++17 nogil Branch-and-Cut tree, queue, pseudo-cost table, and worker engine."""

from libc.math cimport ceil, fabs, floor, isinf, isfinite, rint, INFINITY
from libc.stdint cimport int64_t, uint8_t
from libc.stdlib cimport malloc, free
from libcpp cimport bool as cpp_bool
from libcpp.deque cimport deque as cpp_deque

import numpy as np
cimport numpy as cnp

from ssclab._core.dual_simplex cimport (
    DualSimplexSolver,
    LP_OPTIMAL,
    LP_INFEASIBLE,
    LP_UNBOUNDED,
    LP_ITERATION_LIMIT,
    LP_NUMERICAL_ERROR,
)
from ssclab._core._milp_kernels cimport (
    NodePropagator,
    is_discrete_feasible_c,
    try_rounding_c,
)


cdef extern from "<atomic>" namespace "std" nogil:
    cdef cppclass atomic_int64 "std::atomic<int64_t>":
        pass


cdef extern from "_native_tree.hpp" namespace "ssclab_native" nogil:
    cdef cppclass BoundDeltaNode:
        BoundDeltaNode* parent
        int var_idx
        double lb
        double ub
        BoundDeltaNode(BoundDeltaNode* p, int v, double l, double u) except +

    void retain_delta(BoundDeltaNode* d) noexcept
    void release_delta(BoundDeltaNode* d) noexcept
    void materialize_delta_bounds(
        const BoundDeltaNode* head,
        const double* root_lb,
        const double* root_ub,
        double* out_lb,
        double* out_ub,
        int n,
    ) noexcept

    cdef cppclass BasisSnap:
        int num_rows
        int total_cols
        int* basis
        signed char* var_status

    BasisSnap* create_basis_snap(const int* b, const signed char* st, int m, int tc, atomic_int64* mc) except +
    void retain_basis(BasisSnap* s) noexcept
    void release_basis(BasisSnap* s) noexcept

    cdef cppclass NativeSearchNode:
        int64_t id
        BoundDeltaNode* bounds
        BasisSnap* basis
        double parent_bound
        double estimate
        int depth
        int branch_var
        cpp_bool branch_up
        double branch_frac
        NativeSearchNode(
            int64_t node_id,
            BoundDeltaNode* bnd,
            BasisSnap* bas,
            double p_bnd,
            double est,
            int dep,
            int b_var,
            cpp_bool b_up,
            double b_frac,
            atomic_int64* mc,
        ) except +

    void retain_node(NativeSearchNode* nd) noexcept
    void release_node(NativeSearchNode* nd) noexcept

    cdef cppclass NativeNodeQueue:
        NativeNodeQueue(cpp_bool just_take_feasible, int base_estimate_period, cpp_bool dynamic_adaptation) except +
        int64_t next_id() noexcept
        cpp_bool should_drop_basis() noexcept
        cpp_bool is_memory_saving_mode() noexcept
        cpp_bool is_stop_requested() noexcept
        cpp_bool get_has_incumbent() noexcept
        double get_global_cutoff() noexcept
        double get_incumbent_internal_obj() noexcept
        int64_t get_incumbent_version() noexcept
        int get_live_nodes() noexcept
        int64_t get_approx_bytes() noexcept
        atomic_int64* mem_counter_ptr() noexcept
        void push_owned(NativeSearchNode* node) except +
        void update_cutoff(double new_cutoff, double new_inc_obj) except +
        void request_stop() except +
        void clear_on_abort() except +
        void mark_worker_finished() except +
        NativeSearchNode* pop_or_wait() except +

    cdef struct PcUpdate:
        int var_idx
        cpp_bool is_up
        double unit

    cdef cppclass NativePseudoCostTable:
        NativePseudoCostTable(int n) except +
        void init_from(
            const double* ds, const double* us,
            const int* dc, const int* uc,
            double gds, double gus, int gdc, int guc,
        ) except +
        cpp_bool is_var_reliable_fast(int var_idx, int rel_thresh) noexcept
        void record_sb_attempt(int var_idx) noexcept
        void record(int var_idx, cpp_bool is_up, double frac, double degradation) noexcept
        void record_batch(const PcUpdate* items, int count) noexcept
        int select_candidates(
            const double* x_lp,
            const double* node_lb,
            const double* node_ub,
            const signed char* var_type,
            const double* obj,
            int rel_thresh,
            double int_tol,
            cpp_bool allow_sb,
            int* best_var_out,
            double* best_ddeg_out,
            double* best_udeg_out,
            cpp_bool* need_sb_out,
            int* frac_vars_buf,
            double* score_by_var,
            double* ddeg_by_var,
            double* udeg_by_var,
            uint8_t* rel_by_var,
        ) noexcept

    cdef cppclass NativeSharedStats:
        NativeSharedStats() except +
        void seed(
            int64_t nodes, int64_t lp_s, int64_t s_it, int64_t lp_ns,
            int64_t p_b, int64_t p_i, int64_t sb_c, int64_t sb_i,
        ) noexcept
        int64_t add_nodes_explored(int64_t d) noexcept
        void add_lp_solve(int64_t iters, int64_t dt_ns) noexcept
        int64_t flush_worker_batch(
            int64_t d_nodes,
            int64_t d_lp_solves,
            int64_t d_iters,
            int64_t d_lp_ns,
            int64_t d_pruned_bnd,
            int64_t d_pruned_inf,
        ) noexcept
        void add_pruned_bound() noexcept
        void add_pruned_infeas() noexcept
        void add_strong_branch(int64_t calls, int64_t iters) noexcept
        void set_hit_max_simplex() noexcept
        cpp_bool get_hit_max_simplex() noexcept
        void record_unresolved(double parent_bound) except +
        double get_min_unresolved() except +
        void configure_rins(int64_t first_node, int64_t backoff) noexcept
        cpp_bool try_claim_rins(int64_t explored) noexcept
        void release_rins() noexcept
        int64_t get_nodes_explored() noexcept
        int64_t get_lp_solves() noexcept
        int64_t get_simplex_iterations() noexcept
        int64_t get_lp_time_nanos() noexcept
        int64_t get_pruned_bound() noexcept
        int64_t get_pruned_infeas() noexcept
        int64_t get_sb_calls() noexcept
        int64_t get_sb_iters() noexcept

    int64_t steady_now_ns() noexcept


cdef inline double _clamp_c(double v, double lo, double hi) noexcept nogil:
    if (not isinf(lo)) and v < lo:
        return lo
    if (not isinf(hi)) and v > hi:
        return hi
    return v


cdef inline BoundDeltaNode* _chain_delta_owned(
    BoundDeltaNode* cur_owned, int var_idx, double lb, double ub
) except NULL nogil:
    cdef BoundDeltaNode* nd = new BoundDeltaNode(cur_owned, var_idx, lb, ub)
    release_delta(cur_owned)
    return nd


cdef class NativeBCTree:
    """Shared C++17 nogil Branch-and-Cut tree engine invoked by all worker threads."""

    cdef NativeNodeQueue* queue
    cdef NativePseudoCostTable* pc
    cdef NativeSharedStats* stats

    # Keep Python references to all backing NumPy arrays alive for the lifetime of this engine
    cdef object _keep_refs

    # Tree (presolved + root cuts) model C pointers
    cdef int p_num_vars
    cdef const double* p_root_lb
    cdef const double* p_root_ub
    cdef const double* p_obj
    cdef const signed char* p_var_type
    cdef const unsigned char* p_is_semicont
    cdef const double* p_semi_lower
    cdef const int* p_up_locks
    cdef const int* p_down_locks

    # Original model + postsolve C pointers for zero-GIL try_rounding_c
    cdef int o_num_vars
    cdef int o_num_rows
    cdef const int* orig_to_presolved
    cdef const double* orig_fixed_values
    cdef const int* sub_elim
    cdef const int* sub_keep
    cdef const double* sub_alpha
    cdef const double* sub_beta
    cdef int sub_count
    cdef const double* o_lb
    cdef const double* o_ub
    cdef const signed char* o_var_type
    cdef const unsigned char* o_is_semicont
    cdef const double* o_semi_lower
    cdef const double* o_semi_upper
    cdef const int* o_csr_row_ptr
    cdef const int* o_csr_col_idx
    cdef const double* o_csr_val
    cdef const double* o_row_lhs
    cdef const double* o_row_rhs

    # Single-variable objective cutoff tightening metadata
    cdef int single_obj_var
    cdef double single_obj_coeff
    cdef double obj_offset
    cdef bint pure_integer_objective

    # Cached SolverConfig scalars for nogil loop
    cdef double primal_tol
    cdef double int_tol
    cdef double feas_check_tol
    cdef int64_t max_simplexes
    cdef int max_lp_iterations
    cdef bint enable_cuts
    cdef int max_cut_depth_tree
    cdef int max_cut_rounds_tree
    cdef bint enable_heuristics
    cdef bint enable_rins
    cdef bint enable_strong_branching
    cdef int reliability_threshold
    cdef int strong_branch_candidates_root
    cdef int strong_branch_candidates_tree
    cdef int strong_branch_iter_limit
    cdef int max_plunge_depth
    cdef bint enable_dynamic_adaptation
    cdef int64_t rounding_initial_mask_no_inc
    cdef int64_t rounding_initial_mask_with_inc
    cdef bint has_sos
    cdef bint has_semicont

    def __cinit__(self):
        self.queue = NULL
        self.pc = NULL
        self.stats = NULL

    def __init__(
        self,
        tree_model,
        original_model,
        post_map,
        config,
        int single_obj_var=-1,
        double single_obj_coeff=0.0,
        bint pure_integer_objective=False,
    ):
        cdef double[::1] p_lb_v, p_ub_v, p_obj_v, p_sl_v
        cdef signed char[::1] p_vt_v
        cdef unsigned char[::1] p_sc_v
        cdef int[::1] p_ul_v, p_dl_v

        cdef int[::1] o2p_v, se_v, sk_v
        cdef double[::1] ofix_v, sa_v, sb_v, o_lb_v, o_ub_v, o_sl_v, o_su_v, o_cv_v, o_lhs_v, o_rhs_v
        cdef signed char[::1] o_vt_v
        cdef unsigned char[::1] o_sc_v
        cdef int[::1] o_rp_v, o_ci_v

        self.p_num_vars = <int>tree_model.num_vars
        self.o_num_vars = <int>original_model.num_vars
        self.o_num_rows = <int>original_model.num_rows
        self.single_obj_var = single_obj_var
        self.single_obj_coeff = single_obj_coeff
        self.obj_offset = <double>tree_model.obj_offset
        self.pure_integer_objective = pure_integer_objective

        p_lb_arr = np.ascontiguousarray(tree_model.lb, dtype=np.float64)
        p_ub_arr = np.ascontiguousarray(tree_model.ub, dtype=np.float64)
        p_obj_arr = np.ascontiguousarray(tree_model.obj, dtype=np.float64)
        p_vt_arr = np.ascontiguousarray(tree_model.var_type, dtype=np.int8)
        p_sc_arr = np.ascontiguousarray(tree_model.is_semicont_u8, dtype=np.uint8)
        p_sl_arr = np.ascontiguousarray(tree_model.semi_lower, dtype=np.float64)
        ul_raw, dl_raw = tree_model.get_locks()
        p_ul_arr = np.ascontiguousarray(ul_raw, dtype=np.int32)
        p_dl_arr = np.ascontiguousarray(dl_raw, dtype=np.int32)

        o2p_arr = np.ascontiguousarray(post_map.orig_to_presolved, dtype=np.int32)
        ofix_arr = np.ascontiguousarray(post_map.orig_fixed_values, dtype=np.float64)
        se_arr = np.ascontiguousarray(post_map.sub_elim, dtype=np.int32)
        sk_arr = np.ascontiguousarray(post_map.sub_keep, dtype=np.int32)
        sa_arr = np.ascontiguousarray(post_map.sub_alpha, dtype=np.float64)
        sb_arr = np.ascontiguousarray(post_map.sub_beta, dtype=np.float64)
        o_lb_arr = np.ascontiguousarray(original_model.lb, dtype=np.float64)
        o_ub_arr = np.ascontiguousarray(original_model.ub, dtype=np.float64)
        o_vt_arr = np.ascontiguousarray(original_model.var_type, dtype=np.int8)
        o_sc_arr = np.ascontiguousarray(original_model.is_semicont_u8, dtype=np.uint8)
        o_sl_arr = np.ascontiguousarray(original_model.semi_lower, dtype=np.float64)
        o_su_arr = np.ascontiguousarray(original_model.semi_upper, dtype=np.float64)
        o_rp_raw, o_ci_raw, o_cv_raw = original_model.get_csr_arrays()
        o_rp_arr = np.ascontiguousarray(o_rp_raw, dtype=np.int32)
        o_ci_arr = np.ascontiguousarray(o_ci_raw, dtype=np.int32)
        o_cv_arr = np.ascontiguousarray(o_cv_raw, dtype=np.float64)
        o_lhs_arr = np.ascontiguousarray(original_model.row_lhs, dtype=np.float64)
        o_rhs_arr = np.ascontiguousarray(original_model.row_rhs, dtype=np.float64)

        self._keep_refs = (
            p_lb_arr, p_ub_arr, p_obj_arr, p_vt_arr, p_sc_arr, p_sl_arr, p_ul_arr, p_dl_arr,
            o2p_arr, ofix_arr, se_arr, sk_arr, sa_arr, sb_arr,
            o_lb_arr, o_ub_arr, o_vt_arr, o_sc_arr, o_sl_arr, o_su_arr,
            o_rp_arr, o_ci_arr, o_cv_arr, o_lhs_arr, o_rhs_arr,
        )

        p_lb_v = p_lb_arr
        p_ub_v = p_ub_arr
        p_obj_v = p_obj_arr
        p_vt_v = p_vt_arr
        p_sc_v = p_sc_arr
        p_sl_v = p_sl_arr
        p_ul_v = p_ul_arr
        p_dl_v = p_dl_arr

        self.p_root_lb = &p_lb_v[0] if self.p_num_vars > 0 else NULL
        self.p_root_ub = &p_ub_v[0] if self.p_num_vars > 0 else NULL
        self.p_obj = &p_obj_v[0] if self.p_num_vars > 0 else NULL
        self.p_var_type = &p_vt_v[0] if self.p_num_vars > 0 else NULL
        self.p_is_semicont = &p_sc_v[0] if self.p_num_vars > 0 else NULL
        self.p_semi_lower = &p_sl_v[0] if self.p_num_vars > 0 else NULL
        self.p_up_locks = &p_ul_v[0] if self.p_num_vars > 0 else NULL
        self.p_down_locks = &p_dl_v[0] if self.p_num_vars > 0 else NULL

        o2p_v = o2p_arr
        ofix_v = ofix_arr
        se_v = se_arr
        sk_v = sk_arr
        sa_v = sa_arr
        sb_v = sb_arr
        o_lb_v = o_lb_arr
        o_ub_v = o_ub_arr
        o_vt_v = o_vt_arr
        o_sc_v = o_sc_arr
        o_sl_v = o_sl_arr
        o_su_v = o_su_arr
        o_rp_v = o_rp_arr
        o_ci_v = o_ci_arr
        o_cv_v = o_cv_arr
        o_lhs_v = o_lhs_arr
        o_rhs_v = o_rhs_arr

        self.orig_to_presolved = &o2p_v[0] if self.o_num_vars > 0 else NULL
        self.orig_fixed_values = &ofix_v[0] if self.o_num_vars > 0 else NULL
        self.sub_count = <int>se_v.shape[0]
        self.sub_elim = &se_v[0] if self.sub_count > 0 else NULL
        self.sub_keep = &sk_v[0] if self.sub_count > 0 else NULL
        self.sub_alpha = &sa_v[0] if self.sub_count > 0 else NULL
        self.sub_beta = &sb_v[0] if self.sub_count > 0 else NULL
        self.o_lb = &o_lb_v[0] if self.o_num_vars > 0 else NULL
        self.o_ub = &o_ub_v[0] if self.o_num_vars > 0 else NULL
        self.o_var_type = &o_vt_v[0] if self.o_num_vars > 0 else NULL
        self.o_is_semicont = &o_sc_v[0] if self.o_num_vars > 0 else NULL
        self.o_semi_lower = &o_sl_v[0] if self.o_num_vars > 0 else NULL
        self.o_semi_upper = &o_su_v[0] if self.o_num_vars > 0 else NULL
        self.o_csr_row_ptr = &o_rp_v[0]
        self.o_csr_col_idx = &o_ci_v[0] if o_ci_v.shape[0] > 0 else NULL
        self.o_csr_val = &o_cv_v[0] if o_cv_v.shape[0] > 0 else NULL
        self.o_row_lhs = &o_lhs_v[0] if self.o_num_rows > 0 else NULL
        self.o_row_rhs = &o_rhs_v[0] if self.o_num_rows > 0 else NULL

        self.primal_tol = <double>config.primal_tol
        self.int_tol = <double>config.int_tol
        self.feas_check_tol = <double>config.feas_check_tol
        self.max_simplexes = <int64_t>config.max_simplexes
        self.max_lp_iterations = <int>config.max_lp_iterations
        self.enable_cuts = <bint>config.enable_cuts
        self.max_cut_depth_tree = <int>config.max_cut_depth_tree
        self.max_cut_rounds_tree = <int>config.max_cut_rounds_tree
        self.enable_heuristics = <bint>config.enable_heuristics
        self.enable_rins = <bint>config.enable_rins
        self.enable_strong_branching = <bint>config.enable_strong_branching
        self.reliability_threshold = <int>config.reliability_threshold
        self.strong_branch_candidates_root = <int>config.strong_branch_candidates_root
        self.strong_branch_candidates_tree = <int>config.strong_branch_candidates_tree
        self.strong_branch_iter_limit = <int>config.strong_branch_iter_limit
        self.max_plunge_depth = <int>config.max_plunge_depth
        self.enable_dynamic_adaptation = <bint>bool(config.enable_dynamic_adaptation)
        self.rounding_initial_mask_no_inc = <int64_t>max(0, int(config.rounding_initial_mask_no_inc))
        self.rounding_initial_mask_with_inc = <int64_t>max(0, int(config.rounding_initial_mask_with_inc))
        self.has_sos = bool(tree_model.sos_constraints)
        self.has_semicont = bool(np.any(p_sc_arr != 0))

        self.queue = new NativeNodeQueue(
            <cpp_bool>bool(config.just_take_feasible),
            <int>max(2, int(config.base_estimate_period)),
            <cpp_bool>bool(config.enable_dynamic_adaptation),
        )
        self.pc = new NativePseudoCostTable(self.p_num_vars)
        self.stats = new NativeSharedStats()
        self.stats.configure_rins(
            <int64_t>max(1, int(config.rins_first_node)),
            <int64_t>max(2, int(config.rins_backoff_factor)),
        )

    def __dealloc__(self):
        if self.queue != NULL:
            del self.queue
            self.queue = NULL
        if self.pc != NULL:
            del self.pc
            self.pc = NULL
        if self.stats != NULL:
            del self.stats
            self.stats = NULL

    def init_pseudo_costs(self, py_pc) -> None:
        cdef double[::1] ds = np.ascontiguousarray(py_pc._down_sum, dtype=np.float64)
        cdef double[::1] us = np.ascontiguousarray(py_pc._up_sum, dtype=np.float64)
        cdef int[::1] dc = np.ascontiguousarray(py_pc._down_count, dtype=np.int32)
        cdef int[::1] uc = np.ascontiguousarray(py_pc._up_count, dtype=np.int32)
        if self.p_num_vars > 0:
            self.pc.init_from(
                &ds[0], &us[0], &dc[0], &uc[0],
                <double>py_pc._global_down_sum,
                <double>py_pc._global_up_sum,
                <int>py_pc._global_down_count,
                <int>py_pc._global_up_count,
            )

    def init_stats(self, py_stats) -> None:
        self.stats.seed(
            <int64_t>py_stats.nodes_explored,
            <int64_t>py_stats.lp_solves,
            <int64_t>py_stats.simplex_iterations,
            <int64_t>py_stats.lp_time_nanos,
            <int64_t>py_stats.nodes_pruned_by_bound,
            <int64_t>py_stats.nodes_pruned_by_infeasibility,
            <int64_t>py_stats.strong_branch_calls,
            <int64_t>py_stats.strong_branch_iterations,
        )

    def sync_stats_to(self, py_stats) -> None:
        py_stats.nodes_explored = int(self.stats.get_nodes_explored())
        py_stats.lp_solves = int(self.stats.get_lp_solves())
        py_stats.simplex_iterations = int(self.stats.get_simplex_iterations())
        py_stats.lp_time_nanos = int(self.stats.get_lp_time_nanos())
        py_stats.nodes_pruned_by_bound = int(self.stats.get_pruned_bound())
        py_stats.nodes_pruned_by_infeasibility = int(self.stats.get_pruned_infeas())
        py_stats.strong_branch_calls = int(self.stats.get_sb_calls())
        py_stats.strong_branch_iterations = int(self.stats.get_sb_iters())

    def add_lp_stat(self, int64_t iters, int64_t dt_ns) -> None:
        self.stats.add_lp_solve(iters, dt_ns)

    def update_cutoff(self, double new_cutoff, double new_inc_obj=INFINITY) -> None:
        self.queue.update_cutoff(new_cutoff, new_inc_obj)

    def request_stop(self) -> None:
        self.queue.request_stop()

    def is_stop_requested(self) -> bool:
        return bool(self.queue.is_stop_requested())

    def clear_on_abort(self) -> None:
        self.queue.clear_on_abort()

    def hit_max_simplex(self) -> bool:
        return bool(self.stats.get_hit_max_simplex())

    def get_min_unresolved_bound(self) -> float:
        return float(self.stats.get_min_unresolved())

    def push_initial_node(
        self,
        list bound_deltas,
        object snap,
        double parent_bound,
        double estimate,
        int depth,
        int branch_var,
        bint branch_up,
        double branch_frac,
    ) -> None:
        cdef BoundDeltaNode* bnd = NULL
        cdef BasisSnap* bas = NULL
        cdef NativeSearchNode* nd = NULL
        cdef int[::1] b_v
        cdef signed char[::1] st_v
        cdef int m_rows, tc

        try:
            for item in bound_deltas:
                bnd = _chain_delta_owned(bnd, <int>item[0], <double>item[1], <double>item[2])

            if snap is not None:
                b_arr = np.ascontiguousarray(snap.basis, dtype=np.int32)
                st_arr = np.ascontiguousarray(snap.var_status, dtype=np.int8)
                m_rows = <int>b_arr.shape[0]
                tc = <int>st_arr.shape[0]
                b_v = b_arr
                st_v = st_arr
                bas = create_basis_snap(
                    &b_v[0] if m_rows > 0 else NULL,
                    &st_v[0] if tc > 0 else NULL,
                    m_rows,
                    tc,
                    self.queue.mem_counter_ptr(),
                )

            nd = new NativeSearchNode(
                self.queue.next_id(),
                bnd,
                bas,
                parent_bound,
                estimate,
                depth,
                branch_var,
                <cpp_bool>branch_up,
                branch_frac,
                self.queue.mem_counter_ptr(),
            )
            self.queue.push_owned(nd)
        finally:
            release_delta(bnd)
            release_basis(bas)

    def run_worker(
        self,
        DualSimplexSolver solver,
        NodePropagator prop,
        object cut_mgr,
        object cb_handler,
    ) -> None:
        cdef int n = self.p_num_vars
        cdef int on = self.o_num_vars
        cdef int base_tree_rows = solver.base_m
        cdef bint has_prop = prop is not None
        cdef bint has_cut_mgr = (cut_mgr is not None) and self.enable_cuts and (self.max_cut_rounds_tree > 0)

        # Per-worker reusable NumPy buffers (zero allocations inside the hot nogil loop)
        work_lb_arr = np.empty(n, dtype=np.float64)
        work_ub_arr = np.empty(n, dtype=np.float64)
        work_x_arr = np.empty(n, dtype=np.float64)
        work_rc_arr = np.empty(n, dtype=np.float64)
        cand_buf_arr = np.empty(n, dtype=np.float64)
        orig_cand_arr = np.empty(on, dtype=np.float64)

        cdef double[::1] work_lb_v = work_lb_arr
        cdef double[::1] work_ub_v = work_ub_arr
        cdef double[::1] work_x_v = work_x_arr
        cdef double[::1] work_rc_v = work_rc_arr
        cdef double[::1] cand_buf_v = cand_buf_arr
        cdef double[::1] orig_cand_v = orig_cand_arr

        cdef double* work_lb = &work_lb_v[0] if n > 0 else NULL
        cdef double* work_ub = &work_ub_v[0] if n > 0 else NULL
        cdef double* work_x = &work_x_v[0] if n > 0 else NULL
        cdef double* work_rc = &work_rc_v[0] if n > 0 else NULL
        cdef double* cand_buf = &cand_buf_v[0] if n > 0 else NULL
        cdef double* orig_cand = &orig_cand_v[0] if on > 0 else NULL

        cdef int scratch_sz = n if n > 0 else 1
        cdef int* frac_vars = <int*>malloc(<size_t>scratch_sz * sizeof(int))
        cdef double* score_by_var = <double*>malloc(<size_t>scratch_sz * sizeof(double))
        cdef double* ddeg_by_var = <double*>malloc(<size_t>scratch_sz * sizeof(double))
        cdef double* udeg_by_var = <double*>malloc(<size_t>scratch_sz * sizeof(double))
        cdef uint8_t* rel_by_var = <uint8_t*>malloc(<size_t>scratch_sz * sizeof(uint8_t))
        if (
            frac_vars == NULL
            or score_by_var == NULL
            or ddeg_by_var == NULL
            or udeg_by_var == NULL
            or rel_by_var == NULL
        ):
            if frac_vars != NULL:
                free(frac_vars)
            if score_by_var != NULL:
                free(score_by_var)
            if ddeg_by_var != NULL:
                free(ddeg_by_var)
            if udeg_by_var != NULL:
                free(udeg_by_var)
            if rel_by_var != NULL:
                free(rel_by_var)
            raise MemoryError("Failed to allocate native worker scratch buffers")

        cdef cpp_deque[NativeSearchNode*] local_dfs_stack
        cdef NativeSearchNode* current = NULL
        cdef NativeSearchNode* next_node = NULL
        cdef NativeSearchNode* primary_child = NULL
        cdef NativeSearchNode* secondary_child = NULL
        cdef NativeSearchNode* c1 = NULL
        cdef NativeSearchNode* c2 = NULL
        cdef BoundDeltaNode* cur_bounds = NULL
        cdef BoundDeltaNode* ch_bnd = NULL
        cdef BasisSnap* bas = NULL
        cdef BasisSnap* prim_bas = NULL
        cdef BasisSnap* sec_bas = NULL
        cdef BasisSnap* down_bas = NULL
        cdef BasisSnap* up_bas = NULL

        cdef bint worker_active = False
        cdef bint hot_lu_available = False
        cdef bint has_basis = False
        cdef bint can_hot_lu = False
        cdef bint mem_save = False
        cdef bint will_plunge = False
        cdef bint drop_sec_bas = False
        cdef bint has_down = False
        cdef bint has_up = False
        cdef bint has_prim = False
        cdef bint has_sec = False
        cdef bint need_prim_bas = False
        cdef bint need_sec_bas = False
        cdef bint prop_ok = True
        cdef bint lp_violated = False
        cdef bint checked_orig_cand = False
        cdef bint accepted = False
        cdef bint has_inc = False
        cdef bint run_round = False
        cdef bint branched_special = False
        cdef bint prefer_up = False
        cdef bint down_fathomed = False
        cdef bint up_fathomed = False
        cdef bint sb_pruned = False
        cdef bint sb_tightened = False
        cdef cpp_bool allow_sb = False
        cdef cpp_bool need_sb = False

        cdef int plunge_depth = 0
        cdef int64_t local_nodes = 0
        cdef int64_t loc_nodes = 0
        cdef int64_t loc_lp_solves = 0
        cdef int64_t loc_iters = 0
        cdef int64_t loc_lp_ns = 0
        cdef int64_t loc_pruned_bnd = 0
        cdef int64_t loc_pruned_inf = 0
        cdef int64_t cached_global_lp = self.stats.get_lp_solves()
        cdef int64_t flush_mask = 63 if self.max_simplexes >= 5000 else 0
        cdef int64_t explored = self.stats.get_nodes_explored()
        cdef PcUpdate pc_buf[32]
        cdef int pc_buf_len = 0
        cdef double pc_deg = 0.0
        cdef int64_t t0_ns = 0
        cdef int64_t dt_ns = 0
        cdef int warm_iter_cap = 0
        cdef int cold_iter_cap = 0
        cdef int lp_iters = 0
        cdef int lp_status = 0
        cdef int snap_m = 0
        cdef int prop_chg = 0
        cdef int rc_fixed = 0
        cdef int round_strat = 0
        cdef int k = 0
        cdef int j = 0
        cdef int sc_j = -1
        cdef int n_frac = 0
        cdef int best_var = -1
        cdef int max_sb_cands = 0
        cdef int sb_evaluated = 0
        cdef int non_improving = 0
        cdef int sb_calls_acc = 0
        cdef int sb_iters_acc = 0
        cdef int d_it = 0
        cdef int u_it = 0
        cdef int down_st = 0
        cdef int up_st = 0
        cdef int tight_var = -1
        cdef int c_cut_code = 0
        cdef int64_t c_cut_iters = 0
        cdef int64_t c_cut_dt = 0

        # Level B thread-local adaptation state (100% nogil, zero lock contention)
        cdef bint adaptive = self.enable_dynamic_adaptation
        cdef bint try_tree_cuts = False
        cdef bint pruned_by_cuts = False
        cdef bint cut_effective = False
        cdef int effective_max_cut_depth = self.max_cut_depth_tree
        cdef int64_t tree_cut_skip_mask = 0
        cdef int64_t tree_cut_checks = 0
        cdef int tree_cut_attempts = 0
        cdef double tree_cut_eff_ema = 0.25
        cdef int tree_cut_low_streak = 0
        cdef int cut_round = 0
        cdef double obj_before_cuts = 0.0
        cdef double prev_round_obj = 0.0
        cdef int64_t cap_mask = 0
        cdef int max_ext_depth = 0

        cdef int64_t last_seen_inc_ver = self.queue.get_incumbent_version()
        cdef int64_t last_cutoff_checked_ver = last_seen_inc_ver
        cdef int64_t cur_inc_ver = 0
        cdef int64_t ver_before = 0
        cdef double inc_obj_val = INFINITY
        cdef double cut_target = 0.0
        cdef double rhs_cut = 0.0
        cdef double new_obj_bnd = 0.0
        cdef bint proved_opt = False
        cdef bint solver_synced = False
        cdef BasisSnap* pre_cut_bas = NULL
        cdef int64_t rounding_mask_no_inc = self.rounding_initial_mask_no_inc
        cdef int64_t rounding_mask_with_inc = self.rounding_initial_mask_with_inc
        cdef int64_t active_round_mask = 0
        cdef int rounding_misses = 0
        cdef int fast_round_depth = 0
        cdef int miss_thresh = 0
        cdef bint round_improved = False

        cdef double cutoff = INFINITY
        cdef double obj_val = 0.0
        cdef double c_cut_obj = 0.0
        cdef double v = 0.0
        cdef double fl = 0.0
        cdef double cl = 0.0
        cdef double f_down = 0.0
        cdef double f_up = 0.0
        cdef double up_lb = 0.0
        cdef double lo_j = 0.0
        cdef double hi_j = 0.0
        cdef double best_ddeg = 0.0
        cdef double best_udeg = 0.0
        cdef double best_score = -1.0
        cdef double best_down_obj = 0.0
        cdef double best_up_obj = 0.0
        cdef double down_obj = 0.0
        cdef double up_obj = 0.0
        cdef double deg_down = 0.0
        cdef double deg_up = 0.0
        cdef double score = 0.0
        cdef double tight_lb = 0.0
        cdef double tight_ub = 0.0

        cdef const int* snap_b = NULL
        cdef const signed char* snap_st = NULL

        try:
            with nogil:
                while not self.queue.is_stop_requested():
                    current = self.queue.pop_or_wait()
                    if current == NULL:
                        break
                    worker_active = True
                    plunge_depth = 0
                    hot_lu_available = False

                    while (current != NULL or not local_dfs_stack.empty()) and not self.queue.is_stop_requested():
                        if current == NULL:
                            current = local_dfs_stack.back()
                            local_dfs_stack.pop_back()
                            hot_lu_available = False

                        if cached_global_lp + loc_lp_solves >= self.max_simplexes:
                            explored = self.stats.flush_worker_batch(
                                loc_nodes, loc_lp_solves, loc_iters, loc_lp_ns, loc_pruned_bnd, loc_pruned_inf
                            )
                            loc_nodes = 0
                            loc_lp_solves = 0
                            loc_iters = 0
                            loc_lp_ns = 0
                            loc_pruned_bnd = 0
                            loc_pruned_inf = 0
                            cached_global_lp = self.stats.get_lp_solves()
                            if cached_global_lp >= self.max_simplexes:
                                self.stats.set_hit_max_simplex()
                                self.queue.request_stop()
                                release_node(current)
                                current = NULL
                                break

                        cutoff = self.queue.get_global_cutoff()
                        if current.parent_bound >= cutoff - 1e-9:
                            loc_pruned_bnd += 1
                            release_node(current)
                            current = NULL
                            continue

                        # Materialize node bounds from compact C++ BoundDeltaNode chain
                        cur_bounds = current.bounds
                        retain_delta(cur_bounds)
                        materialize_delta_bounds(cur_bounds, self.p_root_lb, self.p_root_ub, work_lb, work_ub, n)

                        # Single-variable objective cutoff bound tightening (e.g. min-max / bottleneck MILP)
                        if self.single_obj_var >= 0 and self.single_obj_var < n and self.queue.get_has_incumbent():
                            inc_obj_val = self.queue.get_incumbent_internal_obj()
                            if isfinite(inc_obj_val):
                                cut_target = (rint(inc_obj_val) - 1.0) if self.pure_integer_objective else (inc_obj_val - 1e-9)
                                rhs_cut = cut_target - self.obj_offset
                                if self.single_obj_coeff < -1e-12:
                                    new_obj_bnd = rhs_cut / self.single_obj_coeff
                                    if self.p_var_type[self.single_obj_var] != 0:
                                        new_obj_bnd = ceil(new_obj_bnd - 1e-9) if self.pure_integer_objective else ceil(new_obj_bnd - 1e-6)
                                    if new_obj_bnd > work_lb[self.single_obj_var] + 1e-9:
                                        work_lb[self.single_obj_var] = new_obj_bnd
                                elif self.single_obj_coeff > 1e-12:
                                    new_obj_bnd = rhs_cut / self.single_obj_coeff
                                    if self.p_var_type[self.single_obj_var] != 0:
                                        new_obj_bnd = floor(new_obj_bnd + 1e-9) if self.pure_integer_objective else floor(new_obj_bnd + 1e-6)
                                    if new_obj_bnd < work_ub[self.single_obj_var] - 1e-9:
                                        work_ub[self.single_obj_var] = new_obj_bnd
                                if work_lb[self.single_obj_var] > work_ub[self.single_obj_var] + self.primal_tol:
                                    loc_pruned_bnd += 1
                                    release_delta(cur_bounds)
                                    cur_bounds = NULL
                                    release_node(current)
                                    current = NULL
                                    continue

                        # Pre-LP local domain propagation (FBBT/VUB + ConflictGraph)
                        if cur_bounds != NULL and has_prop:
                            prop_chg = 0
                            prop_ok = prop.propagate_single_c(cur_bounds.var_idx, work_lb, work_ub, &prop_chg)
                            if not prop_ok:
                                loc_pruned_inf += 1
                                release_delta(cur_bounds)
                                cur_bounds = NULL
                                release_node(current)
                                current = NULL
                                continue
                            if prop_chg > 0:
                                for k in range(prop_chg):
                                    cur_bounds = _chain_delta_owned(
                                        cur_bounds, prop.chg_var[k], prop.chg_lb[k], prop.chg_ub[k]
                                    )

                        if solver.m > base_tree_rows:
                            solver.truncate_cuts_c(base_tree_rows)
                            hot_lu_available = False

                        warm_iter_cap = 10 * solver.m
                        if warm_iter_cap < 5000:
                            warm_iter_cap = 5000
                        if warm_iter_cap > self.max_lp_iterations:
                            warm_iter_cap = self.max_lp_iterations

                        if current.basis != NULL:
                            snap_b = current.basis.basis
                            snap_st = current.basis.var_status
                            snap_m = current.basis.num_rows
                        elif hot_lu_available:
                            snap_b = solver.basis
                            snap_st = solver.var_status
                            snap_m = solver.m
                        else:
                            snap_b = NULL
                            snap_st = NULL
                            snap_m = 0

                        t0_ns = steady_now_ns()
                        lp_iters = 0
                        obj_val = 0.0
                        lp_status = solver.warm_start_solve_c(
                            snap_b, snap_st, snap_m, work_lb, work_ub, warm_iter_cap, hot_lu_available,
                            &obj_val, work_x, work_rc, &lp_iters,
                        )
                        dt_ns = steady_now_ns() - t0_ns
                        loc_lp_solves += 1
                        loc_iters += lp_iters
                        loc_lp_ns += dt_ns
                        loc_nodes += 1
                        local_nodes += 1
                        if (local_nodes & flush_mask) == 0:
                            explored = self.stats.flush_worker_batch(
                                loc_nodes, loc_lp_solves, loc_iters, loc_lp_ns, loc_pruned_bnd, loc_pruned_inf
                            )
                            loc_nodes = 0
                            loc_lp_solves = 0
                            loc_iters = 0
                            loc_lp_ns = 0
                            loc_pruned_bnd = 0
                            loc_pruned_inf = 0
                            cached_global_lp = self.stats.get_lp_solves()
                        else:
                            explored += 1
                        has_basis = (lp_status == LP_OPTIMAL)

                        # Retry once from clean all-logical basis if warm-start hit numerical trouble or stall
                        if lp_status != LP_OPTIMAL and lp_status != LP_INFEASIBLE and (snap_b != NULL or hot_lu_available):
                            cold_iter_cap = 20 * solver.m
                            if cold_iter_cap < 10000:
                                cold_iter_cap = 10000
                            if cold_iter_cap > self.max_lp_iterations:
                                cold_iter_cap = self.max_lp_iterations
                            t0_ns = steady_now_ns()
                            lp_iters = 0
                            lp_status = solver.warm_start_solve_c(
                                NULL, NULL, 0, work_lb, work_ub, cold_iter_cap, False,
                                &obj_val, work_x, work_rc, &lp_iters,
                            )
                            dt_ns = steady_now_ns() - t0_ns
                            loc_lp_solves += 1
                            loc_iters += lp_iters
                            loc_lp_ns += dt_ns
                            hot_lu_available = False
                            has_basis = (lp_status == LP_OPTIMAL)

                        # Rare LpSolver fallback (Ruiz scaling + zero-cost feasibility check)
                        if lp_status != LP_OPTIMAL and lp_status != LP_INFEASIBLE:
                            hot_lu_available = False
                            has_basis = False
                            with gil:
                                rec_st, rec_obj = cb_handler.recover_lp(
                                    work_lb_arr, work_ub_arr, current.parent_bound, work_x_arr
                                )
                                lp_status = <int>rec_st
                                obj_val = <double>rec_obj

                        if lp_status == LP_INFEASIBLE:
                            loc_pruned_inf += 1
                            release_delta(cur_bounds)
                            cur_bounds = NULL
                            release_node(current)
                            current = NULL
                            continue
                        if lp_status != LP_OPTIMAL:
                            self.stats.record_unresolved(current.parent_bound)
                            release_delta(cur_bounds)
                            cur_bounds = NULL
                            release_node(current)
                            current = NULL
                            continue

                        if current.branch_var >= 0 and current.branch_frac > 1e-6:
                            if self.pc.is_var_reliable_fast(current.branch_var, self.reliability_threshold):
                                pc_deg = obj_val - current.parent_bound
                                if pc_deg < 0.0:
                                    pc_deg = 0.0
                                pc_buf[pc_buf_len].var_idx = current.branch_var
                                pc_buf[pc_buf_len].is_up = current.branch_up
                                pc_buf[pc_buf_len].unit = pc_deg / current.branch_frac
                                pc_buf_len += 1
                                if pc_buf_len >= 32:
                                    self.pc.record_batch(pc_buf, pc_buf_len)
                                    pc_buf_len = 0
                            else:
                                self.pc.record(
                                    current.branch_var,
                                    current.branch_up,
                                    current.branch_frac,
                                    obj_val - current.parent_bound,
                                )

                        cutoff = self.queue.get_global_cutoff()
                        if obj_val >= cutoff - 1e-9:
                            loc_pruned_bnd += 1
                            release_delta(cur_bounds)
                            cur_bounds = NULL
                            release_node(current)
                            current = NULL
                            continue

                        # Shallow-depth tree cuts (with Level B EMA adaptation — skips GIL when ineffective!)
                        if pre_cut_bas != NULL:
                            release_basis(pre_cut_bas)
                            pre_cut_bas = NULL
                        solver_synced = has_basis
                        if has_cut_mgr and has_basis and self.max_cut_rounds_tree > 0:
                            if adaptive:
                                if current.depth <= effective_max_cut_depth:
                                    try_tree_cuts = ((tree_cut_checks & tree_cut_skip_mask) == 0)
                                    tree_cut_checks += 1
                                else:
                                    try_tree_cuts = False
                            else:
                                try_tree_cuts = (current.depth <= self.max_cut_depth_tree)

                            if try_tree_cuts:
                                if solver.m == base_tree_rows:
                                    pre_cut_bas = create_basis_snap(
                                        solver.basis, solver.var_status, solver.m, solver.total_cols,
                                        self.queue.mem_counter_ptr(),
                                    )
                                obj_before_cuts = obj_val
                                pruned_by_cuts = False
                                cut_effective = False
                                for cut_round in range(self.max_cut_rounds_tree):
                                    prev_round_obj = obj_val
                                    with gil:
                                        cut_code, cut_obj, cut_iters, cut_dt = cb_handler.try_tree_cuts(
                                            solver, cut_mgr, work_x_arr, work_lb_arr, work_ub_arr, work_rc_arr
                                        )
                                        c_cut_code = <int>cut_code
                                        c_cut_obj = <double>cut_obj
                                        c_cut_iters = <int64_t>cut_iters
                                        c_cut_dt = <int64_t>cut_dt
                                    if c_cut_code <= 0:
                                        break
                                    loc_lp_solves += 1
                                    loc_iters += c_cut_iters
                                    loc_lp_ns += c_cut_dt
                                    if c_cut_code == 1:
                                        loc_pruned_inf += 1
                                        pruned_by_cuts = True
                                        cut_effective = True
                                        break
                                    elif c_cut_code == 2:
                                        obj_val = c_cut_obj
                                        cutoff = self.queue.get_global_cutoff()
                                        if obj_val >= cutoff - 1e-9:
                                            loc_pruned_bnd += 1
                                            pruned_by_cuts = True
                                            cut_effective = True
                                            break
                                        if (obj_val - prev_round_obj) < 1e-5 * (1.0 + fabs(prev_round_obj)):
                                            break
                                    else:
                                        solver_synced = False
                                        break

                                if adaptive:
                                    if (not cut_effective) and (obj_val - obj_before_cuts) >= 1e-4 * (1.0 + fabs(obj_before_cuts)):
                                        cut_effective = True
                                    tree_cut_attempts += 1
                                    tree_cut_eff_ema = 0.8 * tree_cut_eff_ema + (0.2 if cut_effective else 0.0)
                                    if tree_cut_attempts >= 16 and (tree_cut_attempts & 7) == 0:
                                        if tree_cut_eff_ema < 0.05:
                                            tree_cut_low_streak += 1
                                            if effective_max_cut_depth > 1:
                                                effective_max_cut_depth -= 1
                                            cap_mask = 31 if tree_cut_low_streak >= 3 else 15
                                            tree_cut_skip_mask = (tree_cut_skip_mask << 1) | 1
                                            if tree_cut_skip_mask > cap_mask:
                                                tree_cut_skip_mask = cap_mask
                                        elif tree_cut_eff_ema > 0.35:
                                            tree_cut_low_streak = 0
                                            tree_cut_skip_mask = 0
                                            max_ext_depth = self.max_cut_depth_tree + 2
                                            if max_ext_depth > 10:
                                                max_ext_depth = 10
                                            if self.max_cut_depth_tree > 0 and effective_max_cut_depth < max_ext_depth:
                                                effective_max_cut_depth += 1

                                if pruned_by_cuts:
                                    release_delta(cur_bounds)
                                    cur_bounds = NULL
                                    release_node(current)
                                    current = NULL
                                    continue

                        # Fast nogil discrete feasibility check
                        checked_orig_cand = False
                        if self.has_sos or is_discrete_feasible_c(
                            work_x, self.p_var_type, self.p_is_semicont, self.p_semi_lower,
                            n, self.primal_tol, self.int_tol,
                        ):
                            checked_orig_cand = True
                            with gil:
                                accepted = <bint>cb_handler.try_integer_candidate(work_x_arr)
                            if accepted:
                                if (
                                    self.single_obj_var >= 0
                                    and not self.queue.is_stop_requested()
                                ):
                                    cur_inc_ver = self.queue.get_incumbent_version()
                                    if cur_inc_ver != last_cutoff_checked_ver:
                                        last_cutoff_checked_ver = cur_inc_ver
                                        with gil:
                                            proved_opt = <bint>cb_handler.try_global_cutoff_recut()
                                        if proved_opt:
                                            release_delta(cur_bounds)
                                            cur_bounds = NULL
                                            release_node(current)
                                            current = NULL
                                            break
                                release_delta(cur_bounds)
                                cur_bounds = NULL
                                release_node(current)
                                current = NULL
                                continue

                        # Throttled rounding heuristic (100% nogil, Level B adaptive backoff + reset on incumbent) + RINS
                        if self.enable_heuristics:
                            has_inc = self.queue.get_has_incumbent()
                            if not adaptive:
                                run_round = (
                                    ((not has_inc) and (current.depth <= 12 or (local_nodes & 3) == 0))
                                    or (has_inc and (current.depth <= 6 or (local_nodes & 7) == 0))
                                )
                            else:
                                cur_inc_ver = self.queue.get_incumbent_version()
                                if cur_inc_ver != last_seen_inc_ver:
                                    last_seen_inc_ver = cur_inc_ver
                                    rounding_misses = 0
                                    rounding_mask_with_inc = self.rounding_initial_mask_with_inc
                                active_round_mask = rounding_mask_with_inc if has_inc else rounding_mask_no_inc
                                fast_round_depth = 4 if has_inc else 8
                                run_round = (current.depth <= fast_round_depth) or ((local_nodes & active_round_mask) == 0)

                            if run_round and n > 0:
                                ver_before = self.queue.get_incumbent_version()
                                round_strat = try_rounding_c(
                                    work_x, n, self.p_var_type, self.p_is_semicont, self.p_semi_lower,
                                    work_lb, work_ub, self.p_up_locks, self.p_down_locks,
                                    self.orig_to_presolved, self.orig_fixed_values,
                                    self.sub_elim, self.sub_keep, self.sub_alpha, self.sub_beta, self.sub_count,
                                    self.o_num_vars, self.o_num_rows,
                                    self.o_lb, self.o_ub, self.o_var_type, self.o_is_semicont,
                                    self.o_semi_lower, self.o_semi_upper,
                                    self.o_csr_row_ptr, self.o_csr_col_idx, self.o_csr_val,
                                    self.o_row_lhs, self.o_row_rhs,
                                    self.primal_tol, self.feas_check_tol, self.int_tol,
                                    cand_buf, orig_cand,
                                )
                                round_improved = False
                                if round_strat > 0:
                                    with gil:
                                        cb_handler.submit_heuristic_orig(orig_cand_arr)
                                    round_improved = (self.queue.get_incumbent_version() > ver_before)
                                    cutoff = self.queue.get_global_cutoff()
                                    if obj_val >= cutoff - 1e-9 or self.queue.is_stop_requested():
                                        release_delta(cur_bounds)
                                        cur_bounds = NULL
                                        release_node(current)
                                        current = NULL
                                        continue
                                if adaptive:
                                    if round_improved:
                                        last_seen_inc_ver = self.queue.get_incumbent_version()
                                        rounding_misses = 0
                                        if has_inc:
                                            rounding_mask_with_inc = rounding_mask_with_inc >> 1
                                            if rounding_mask_with_inc < 1:
                                                rounding_mask_with_inc = 1
                                        else:
                                            rounding_mask_no_inc = rounding_mask_no_inc >> 1
                                            if rounding_mask_no_inc < 1:
                                                rounding_mask_no_inc = 1
                                    else:
                                        rounding_misses += 1
                                        miss_thresh = 16 if has_inc else 24
                                        if rounding_misses >= miss_thresh:
                                            rounding_misses = 0
                                            if has_inc:
                                                rounding_mask_with_inc = (rounding_mask_with_inc << 1) | 1
                                                if rounding_mask_with_inc > 63:
                                                    rounding_mask_with_inc = 63
                                            else:
                                                rounding_mask_no_inc = (rounding_mask_no_inc << 1) | 1
                                                if rounding_mask_no_inc > 63:
                                                    rounding_mask_no_inc = 63

                            if (
                                self.single_obj_var >= 0
                                and self.queue.get_has_incumbent()
                                and not self.queue.is_stop_requested()
                            ):
                                cur_inc_ver = self.queue.get_incumbent_version()
                                if cur_inc_ver != last_cutoff_checked_ver:
                                    last_cutoff_checked_ver = cur_inc_ver
                                    with gil:
                                        proved_opt = <bint>cb_handler.try_global_cutoff_recut(cur_inc_ver)
                                    if proved_opt:
                                        release_delta(cur_bounds)
                                        cur_bounds = NULL
                                        release_node(current)
                                        current = NULL
                                        break

                            if (
                                self.enable_rins
                                and self.queue.get_has_incumbent()
                                and self.stats.try_claim_rins(explored)
                            ):
                                with gil:
                                    try:
                                        cb_handler.try_rins(work_x_arr)
                                    finally:
                                        self.stats.release_rins()
                                cutoff = self.queue.get_global_cutoff()
                                if obj_val >= cutoff - 1e-9 or self.queue.is_stop_requested():
                                    release_delta(cur_bounds)
                                    cur_bounds = NULL
                                    release_node(current)
                                    current = NULL
                                    continue

                        # Post-LP Reduced-Cost Variable Fixing + propagation (100% nogil!)
                        if has_prop and self.queue.get_has_incumbent() and solver_synced:
                            cutoff = self.queue.get_global_cutoff()
                            prop_chg = 0
                            lp_violated = False
                            rc_fixed = prop.apply_rc_fixing_c(
                                obj_val, cutoff, work_rc, solver.var_status, work_x,
                                work_lb, work_ub, &prop_chg, &lp_violated,
                            )
                            if rc_fixed < 0:
                                loc_pruned_inf += 1
                                release_delta(cur_bounds)
                                cur_bounds = NULL
                                release_node(current)
                                current = NULL
                                continue
                            if rc_fixed > 0:
                                for k in range(rc_fixed):
                                    j = prop.seed_buf[k]
                                    cur_bounds = _chain_delta_owned(cur_bounds, j, work_lb[j], work_ub[j])
                                for k in range(prop_chg):
                                    cur_bounds = _chain_delta_owned(
                                        cur_bounds, prop.chg_var[k], prop.chg_lb[k], prop.chg_ub[k]
                                    )
                                if lp_violated:
                                    next_node = new NativeSearchNode(
                                        self.queue.next_id(), cur_bounds,
                                        pre_cut_bas if (solver.m > base_tree_rows) else <BasisSnap*>NULL,
                                        obj_val, obj_val, current.depth, -1, False, 0.0,
                                        self.queue.mem_counter_ptr(),
                                    )
                                    release_delta(cur_bounds)
                                    cur_bounds = NULL
                                    release_node(current)
                                    current = next_node
                                    hot_lu_available = (solver.m == base_tree_rows)
                                    continue

                        # Branching: 1) SOS, 2) Semicontinuous, 3) Integer Reliability Strong Branching
                        primary_child = NULL
                        secondary_child = NULL
                        branched_special = False
                        can_hot_lu = solver_synced and (solver.m == base_tree_rows)
                        mem_save = self.queue.is_memory_saving_mode()
                        will_plunge = mem_save or (plunge_depth < self.max_plunge_depth)
                        drop_sec_bas = self.queue.should_drop_basis()

                        # 1) SOS1/SOS2 dichotomy (only if model has SOS constraints)
                        if self.has_sos:
                            with gil:
                                sos_res = cb_handler.check_sos_branch(work_x_arr, work_lb_arr, work_ub_arr)
                                if sos_res is not None:
                                    branched_special = True
                                    sos_left, sos_right = sos_res
                                    bas = NULL
                                    if can_hot_lu:
                                        need_prim_bas = (not will_plunge)
                                        need_sec_bas = (not drop_sec_bas)
                                        if need_prim_bas or need_sec_bas:
                                            bas = create_basis_snap(
                                                solver.basis, solver.var_status, solver.m, solver.total_cols,
                                                self.queue.mem_counter_ptr(),
                                            )
                                        prim_bas = bas if need_prim_bas else <BasisSnap*>NULL
                                        sec_bas = bas if need_sec_bas else <BasisSnap*>NULL
                                    else:
                                        prim_bas = pre_cut_bas
                                        sec_bas = pre_cut_bas if (not drop_sec_bas) else <BasisSnap*>NULL
                                    if sos_left is not None:
                                        ch_bnd = cur_bounds
                                        retain_delta(ch_bnd)
                                        ok_sos = True
                                        for idx_obj in sos_left:
                                            j = <int>idx_obj
                                            if work_lb[j] > self.primal_tol or work_ub[j] < -self.primal_tol:
                                                ok_sos = False
                                                break
                                            ch_bnd = _chain_delta_owned(ch_bnd, j, 0.0, 0.0)
                                        if ok_sos:
                                            primary_child = new NativeSearchNode(
                                                self.queue.next_id(), ch_bnd, prim_bas,
                                                obj_val, obj_val, current.depth + 1, -1, False, 0.0,
                                                self.queue.mem_counter_ptr(),
                                            )
                                        release_delta(ch_bnd)
                                        ch_bnd = NULL
                                    if sos_right is not None:
                                        ch_bnd = cur_bounds
                                        retain_delta(ch_bnd)
                                        ok_sos = True
                                        for idx_obj in sos_right:
                                            j = <int>idx_obj
                                            if work_lb[j] > self.primal_tol or work_ub[j] < -self.primal_tol:
                                                ok_sos = False
                                                break
                                            ch_bnd = _chain_delta_owned(ch_bnd, j, 0.0, 0.0)
                                        if ok_sos:
                                            secondary_child = new NativeSearchNode(
                                                self.queue.next_id(), ch_bnd, sec_bas,
                                                obj_val, obj_val, current.depth + 1, -1, False, 0.0,
                                                self.queue.mem_counter_ptr(),
                                            )
                                        release_delta(ch_bnd)
                                        ch_bnd = NULL
                                    release_basis(bas)
                                    bas = NULL

                        # 2) Semicontinuous violation (100% nogil)
                        if (not branched_special) and self.has_semicont:
                            sc_j = -1
                            for j in range(n):
                                if self.p_is_semicont[j] != 0:
                                    v = work_x[j]
                                    if v > self.primal_tol and v < self.p_semi_lower[j] - self.primal_tol:
                                        sc_j = j
                                        break
                            if sc_j >= 0:
                                branched_special = True
                                up_lb = self.p_semi_lower[sc_j]
                                if self.p_var_type[sc_j] != 0:
                                    up_lb = ceil(up_lb - 1e-9)
                                lo_j = work_lb[sc_j]
                                hi_j = work_ub[sc_j]
                                has_prim = (lo_j <= self.primal_tol and hi_j >= -self.primal_tol)
                                has_sec = (hi_j >= up_lb - self.primal_tol)
                                bas = NULL
                                if can_hot_lu:
                                    need_prim_bas = has_prim and (not will_plunge)
                                    need_sec_bas = has_sec and (not drop_sec_bas)
                                    if need_prim_bas or need_sec_bas:
                                        bas = create_basis_snap(
                                            solver.basis, solver.var_status, solver.m, solver.total_cols,
                                            self.queue.mem_counter_ptr(),
                                        )
                                    prim_bas = bas if need_prim_bas else <BasisSnap*>NULL
                                    sec_bas = bas if need_sec_bas else <BasisSnap*>NULL
                                else:
                                    prim_bas = pre_cut_bas if has_prim else <BasisSnap*>NULL
                                    sec_bas = pre_cut_bas if (has_sec and not drop_sec_bas) else <BasisSnap*>NULL
                                if has_prim:
                                    ch_bnd = new BoundDeltaNode(cur_bounds, sc_j, 0.0, 0.0)
                                    primary_child = new NativeSearchNode(
                                        self.queue.next_id(), ch_bnd, prim_bas,
                                        obj_val, obj_val, current.depth + 1, -1, False, 0.0,
                                        self.queue.mem_counter_ptr(),
                                    )
                                    release_delta(ch_bnd)
                                    ch_bnd = NULL
                                if has_sec:
                                    ch_bnd = new BoundDeltaNode(
                                        cur_bounds, sc_j, lo_j if lo_j > up_lb else up_lb, hi_j
                                    )
                                    secondary_child = new NativeSearchNode(
                                        self.queue.next_id(), ch_bnd, sec_bas,
                                        obj_val, obj_val, current.depth + 1, -1, False, 0.0,
                                        self.queue.mem_counter_ptr(),
                                    )
                                    release_delta(ch_bnd)
                                    ch_bnd = NULL
                                release_basis(bas)
                                bas = NULL

                        # 3) Fractional integer/binary Reliability Strong Branching (100% nogil!)
                        if not branched_special:
                            allow_sb = (
                                solver_synced
                                and self.enable_strong_branching
                                and n >= 4
                                and (cached_global_lp + loc_lp_solves) < (self.max_simplexes // 2)
                            )
                            best_var = -1
                            best_ddeg = 0.0
                            best_udeg = 0.0
                            need_sb = False
                            n_frac = self.pc.select_candidates(
                                work_x, work_lb, work_ub, self.p_var_type, self.p_obj,
                                self.reliability_threshold, self.int_tol, allow_sb,
                                &best_var, &best_ddeg, &best_udeg, &need_sb,
                                frac_vars, score_by_var, ddeg_by_var, udeg_by_var, rel_by_var,
                            )

                            if n_frac == 0:
                                with gil:
                                    cb_handler.try_polish_leaf(work_x_arr, checked_orig_cand)
                                release_delta(cur_bounds)
                                cur_bounds = NULL
                                release_node(current)
                                current = NULL
                                continue

                            if not need_sb:
                                best_down_obj = obj_val + best_ddeg
                                best_up_obj = obj_val + best_udeg
                            else:
                                best_var = frac_vars[0]
                                best_score = -1.0
                                best_down_obj = obj_val + ddeg_by_var[best_var]
                                best_up_obj = obj_val + udeg_by_var[best_var]
                                max_sb_cands = (
                                    self.strong_branch_candidates_root
                                    if current.depth <= 4
                                    else self.strong_branch_candidates_tree
                                )
                                sb_evaluated = 0
                                non_improving = 0
                                sb_calls_acc = 0
                                sb_iters_acc = 0
                                sb_pruned = False
                                sb_tightened = False
                                tight_var = -1
                                cutoff = self.queue.get_global_cutoff()

                                for k in range(n_frac):
                                    j = frac_vars[k]
                                    if rel_by_var[j] == 0 and sb_evaluated < max_sb_cands:
                                        v = _clamp_c(work_x[j], work_lb[j], work_ub[j])
                                        fl = floor(v)
                                        cl = ceil(v)
                                        f_down = v - fl
                                        f_up = 1.0 - f_down

                                        sb_evaluated += 1
                                        sb_calls_acc += 1

                                        d_it = 0
                                        down_obj = 0.0
                                        down_st = solver.strong_branch_probe_c(
                                            j, work_lb[j], fl, self.strong_branch_iter_limit, &down_obj, &d_it
                                        )
                                        sb_iters_acc += d_it

                                        u_it = 0
                                        up_obj = 0.0
                                        up_st = solver.strong_branch_probe_c(
                                            j, cl, work_ub[j], self.strong_branch_iter_limit, &up_obj, &u_it
                                        )
                                        sb_iters_acc += u_it

                                        down_fathomed = (down_st == LP_INFEASIBLE) or (
                                            down_st == LP_OPTIMAL and down_obj >= cutoff - 1e-9
                                        )
                                        up_fathomed = (up_st == LP_INFEASIBLE) or (
                                            up_st == LP_OPTIMAL and up_obj >= cutoff - 1e-9
                                        )

                                        if down_fathomed and up_fathomed:
                                            sb_pruned = True
                                            break
                                        if down_fathomed and cl > work_lb[j] + 1e-9:
                                            work_lb[j] = cl
                                            tight_var = j
                                            tight_lb = cl
                                            tight_ub = work_ub[j]
                                            sb_tightened = True
                                            break
                                        if up_fathomed and fl < work_ub[j] - 1e-9:
                                            work_ub[j] = fl
                                            tight_var = j
                                            tight_lb = work_lb[j]
                                            tight_ub = fl
                                            sb_tightened = True
                                            break

                                        if down_st == LP_OPTIMAL:
                                            deg_down = down_obj - obj_val
                                            if deg_down < 0.0:
                                                deg_down = 0.0
                                            self.pc.record(j, False, f_down, deg_down)
                                        else:
                                            deg_down = ddeg_by_var[j]

                                        if up_st == LP_OPTIMAL:
                                            deg_up = up_obj - obj_val
                                            if deg_up < 0.0:
                                                deg_up = 0.0
                                            self.pc.record(j, True, f_up, deg_up)
                                        else:
                                            deg_up = udeg_by_var[j]

                                        if down_st != LP_OPTIMAL or f_down <= 1e-6 or up_st != LP_OPTIMAL or f_up <= 1e-6:
                                            self.pc.record_sb_attempt(j)

                                        score = (deg_down if deg_down > 1e-6 else 1e-6) * (
                                            deg_up if deg_up > 1e-6 else 1e-6
                                        )
                                        if score > best_score:
                                            best_score = score
                                            best_var = j
                                            best_down_obj = obj_val + deg_down
                                            best_up_obj = obj_val + deg_up
                                            non_improving = 0
                                        else:
                                            non_improving += 1
                                            if non_improving >= 4:
                                                sb_evaluated = max_sb_cands
                                    else:
                                        score = score_by_var[j]
                                        if score > best_score:
                                            best_score = score
                                            best_var = j
                                            best_down_obj = obj_val + ddeg_by_var[j]
                                            best_up_obj = obj_val + udeg_by_var[j]
                                        if sb_evaluated >= max_sb_cands:
                                            break

                                if sb_calls_acc > 0 or sb_iters_acc > 0:
                                    self.stats.add_strong_branch(sb_calls_acc, sb_iters_acc)

                                if sb_pruned:
                                    loc_pruned_bnd += 1
                                    release_delta(cur_bounds)
                                    cur_bounds = NULL
                                    release_node(current)
                                    current = NULL
                                    continue

                                if sb_tightened:
                                    if tight_var >= 0:
                                        cur_bounds = _chain_delta_owned(cur_bounds, tight_var, tight_lb, tight_ub)
                                    next_node = new NativeSearchNode(
                                        self.queue.next_id(), cur_bounds,
                                        pre_cut_bas if (not can_hot_lu) else <BasisSnap*>NULL,
                                        obj_val, obj_val, current.depth, -1, False, 0.0,
                                        self.queue.mem_counter_ptr(),
                                    )
                                    release_delta(cur_bounds)
                                    cur_bounds = NULL
                                    release_node(current)
                                    current = next_node
                                    hot_lu_available = can_hot_lu
                                    continue

                            # Create integer branch children (skip BasisSnap on plunged primary child when hot LU!)
                            v = _clamp_c(work_x[best_var], work_lb[best_var], work_ub[best_var])
                            fl = floor(v)
                            cl = ceil(v)
                            f_down = v - fl
                            f_up = cl - v
                            prefer_up = (best_down_obj > best_up_obj)

                            lo_j = work_lb[best_var]
                            hi_j = work_ub[best_var]
                            has_down = (lo_j <= fl + self.primal_tol)
                            has_up = (hi_j >= cl - self.primal_tol)
                            has_prim = has_up if prefer_up else has_down
                            has_sec = has_down if prefer_up else has_up

                            bas = NULL
                            if can_hot_lu:
                                need_prim_bas = has_prim and (not will_plunge)
                                need_sec_bas = has_sec and (not drop_sec_bas)
                                if need_prim_bas or need_sec_bas:
                                    bas = create_basis_snap(
                                        solver.basis, solver.var_status, solver.m, solver.total_cols,
                                        self.queue.mem_counter_ptr(),
                                    )
                                prim_bas = bas if need_prim_bas else <BasisSnap*>NULL
                                sec_bas = bas if need_sec_bas else <BasisSnap*>NULL
                            else:
                                prim_bas = pre_cut_bas if has_prim else <BasisSnap*>NULL
                                sec_bas = pre_cut_bas if (has_sec and not drop_sec_bas) else <BasisSnap*>NULL
                            down_bas = sec_bas if prefer_up else prim_bas
                            up_bas = prim_bas if prefer_up else sec_bas

                            c1 = NULL
                            c2 = NULL
                            if has_down:
                                ch_bnd = new BoundDeltaNode(cur_bounds, best_var, lo_j, fl)
                                c1 = new NativeSearchNode(
                                    self.queue.next_id(), ch_bnd, down_bas,
                                    obj_val, best_down_obj, current.depth + 1, best_var, False, f_down,
                                    self.queue.mem_counter_ptr(),
                                )
                                release_delta(ch_bnd)
                                ch_bnd = NULL
                            if has_up:
                                ch_bnd = new BoundDeltaNode(cur_bounds, best_var, cl, hi_j)
                                c2 = new NativeSearchNode(
                                    self.queue.next_id(), ch_bnd, up_bas,
                                    obj_val, best_up_obj, current.depth + 1, best_var, True, f_up,
                                    self.queue.mem_counter_ptr(),
                                )
                                release_delta(ch_bnd)
                                ch_bnd = NULL
                            release_basis(bas)
                            bas = NULL

                            if prefer_up:
                                primary_child = c2
                                secondary_child = c1
                            else:
                                primary_child = c1
                                secondary_child = c2

                        # Release parent node and dispatch children (DFS memory-saving or plunge + queue)
                        release_delta(cur_bounds)
                        cur_bounds = NULL
                        release_node(current)
                        current = NULL

                        if mem_save:
                            if secondary_child != NULL:
                                local_dfs_stack.push_back(secondary_child)
                            if primary_child != NULL:
                                current = primary_child
                                plunge_depth += 1
                                hot_lu_available = can_hot_lu
                            else:
                                current = NULL
                            if local_dfs_stack.size() > 4 and self.queue.get_live_nodes() < 4096:
                                self.queue.push_owned(local_dfs_stack.front())
                                local_dfs_stack.pop_front()
                        else:
                            if secondary_child != NULL:
                                self.queue.push_owned(secondary_child)
                            if primary_child != NULL and will_plunge:
                                current = primary_child
                                plunge_depth += 1
                                hot_lu_available = can_hot_lu
                            else:
                                if primary_child != NULL:
                                    self.queue.push_owned(primary_child)
                                current = NULL

                    # Subtree from this pop_or_wait() is done: flush local batches before returning
                    if pc_buf_len > 0:
                        self.pc.record_batch(pc_buf, pc_buf_len)
                        pc_buf_len = 0
                    if loc_nodes > 0 or loc_lp_solves > 0 or loc_pruned_bnd > 0 or loc_pruned_inf > 0:
                        explored = self.stats.flush_worker_batch(
                            loc_nodes, loc_lp_solves, loc_iters, loc_lp_ns, loc_pruned_bnd, loc_pruned_inf
                        )
                        loc_nodes = 0
                        loc_lp_solves = 0
                        loc_iters = 0
                        loc_lp_ns = 0
                        loc_pruned_bnd = 0
                        loc_pruned_inf = 0
                        cached_global_lp = self.stats.get_lp_solves()
                    if pre_cut_bas != NULL:
                        release_basis(pre_cut_bas)
                        pre_cut_bas = NULL
                    if cur_bounds != NULL:
                        release_delta(cur_bounds)
                        cur_bounds = NULL
                    if current != NULL:
                        release_node(current)
                        current = NULL
                    while not local_dfs_stack.empty():
                        release_node(local_dfs_stack.back())
                        local_dfs_stack.pop_back()
                    worker_active = False
                    self.queue.mark_worker_finished()
        finally:
            if pre_cut_bas != NULL:
                release_basis(pre_cut_bas)
                pre_cut_bas = NULL
            self._finish_worker_cleanup(
                pc_buf, pc_buf_len,
                loc_nodes, loc_lp_solves, loc_iters, loc_lp_ns, loc_pruned_bnd, loc_pruned_inf,
                cur_bounds, current, local_dfs_stack, worker_active,
                frac_vars, score_by_var, ddeg_by_var, udeg_by_var, rel_by_var,
            )

    cdef void _finish_worker_cleanup(
        self,
        PcUpdate* pc_buf,
        int pc_buf_len,
        int64_t loc_nodes,
        int64_t loc_lp_solves,
        int64_t loc_iters,
        int64_t loc_lp_ns,
        int64_t loc_pruned_bnd,
        int64_t loc_pruned_inf,
        BoundDeltaNode* cur_bounds,
        NativeSearchNode* current,
        cpp_deque[NativeSearchNode*]& local_dfs_stack,
        bint worker_active,
        int* frac_vars,
        double* score_by_var,
        double* ddeg_by_var,
        double* udeg_by_var,
        uint8_t* rel_by_var,
    ) noexcept nogil:
        if pc_buf_len > 0:
            self.pc.record_batch(pc_buf, pc_buf_len)
        if loc_nodes > 0 or loc_lp_solves > 0 or loc_pruned_bnd > 0 or loc_pruned_inf > 0:
            self.stats.flush_worker_batch(
                loc_nodes, loc_lp_solves, loc_iters, loc_lp_ns, loc_pruned_bnd, loc_pruned_inf
            )
        if cur_bounds != NULL:
            release_delta(cur_bounds)
        if current != NULL:
            release_node(current)
        while not local_dfs_stack.empty():
            release_node(local_dfs_stack.back())
            local_dfs_stack.pop_back()
        if worker_active:
            self.queue.mark_worker_finished()
        if frac_vars != NULL:
            free(frac_vars)
        if score_by_var != NULL:
            free(score_by_var)
        if ddeg_by_var != NULL:
            free(ddeg_by_var)
        if udeg_by_var != NULL:
            free(udeg_by_var)
        if rel_by_var != NULL:
            free(rel_by_var)
