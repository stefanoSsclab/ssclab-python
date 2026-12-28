# cython: language_level=3

cdef bint is_discrete_feasible_c(
    const double* x,
    const signed char* var_type,
    const unsigned char* is_semicont,
    const double* semi_lower,
    int num_vars,
    double p_tol,
    double i_tol,
) noexcept nogil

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
    const int* sub_elim,
    const int* sub_keep,
    const double* sub_alpha,
    const double* sub_beta,
    int sub_count,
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
) noexcept nogil


cdef class BoundDelta:
    cdef public BoundDelta parent
    cdef public int var_idx
    cdef public double lb
    cdef public double ub


cdef class NodePropagator:
    cdef int num_vars
    cdef int num_rows
    cdef int prop_rows_limit
    cdef int max_row_pops
    cdef bint has_cg

    cdef object _keep_refs
    cdef const signed char* var_type
    cdef const unsigned char* is_semicont
    cdef const int* csr_row_ptr
    cdef const int* csr_col_idx
    cdef const double* csr_val
    cdef const double* row_lhs
    cdef const double* row_rhs
    cdef const int* csc_col_ptr
    cdef const int* csc_col_rows
    cdef const int* cg_ptr
    cdef const int* cg_adj
    cdef int cg_num_lits

    cdef int* row_queue
    cdef int* row_stamp
    cdef int stamp
    cdef int* seed_buf
    cdef int* chg_var
    cdef double* chg_lb
    cdef double* chg_ub
    cdef int* chg_stamp
    cdef int* chg_pos
    cdef int chg_cap

    cdef inline void _record_change_c(
        self, int j, double lb_j, double ub_j, int cur_stamp, int* chg_cnt_p
    ) noexcept nogil
    cdef inline int _enqueue_rows_c(self, int j, int cur_stamp, int q_tail, int q_cap) noexcept nogil
    cdef inline int _propagate_conflicts_c(
        self, int j, double* lb, double* ub, int cur_stamp, int q_tail, int q_cap, int* chg_cnt_p
    ) noexcept nogil
    cdef inline bint _is_sig_ub_c(self, int j, double imp_ub, double cur_ub) noexcept nogil
    cdef inline bint _is_sig_lb_c(self, int j, double imp_lb, double cur_lb) noexcept nogil
    cdef bint _propagate_seeds_c(self, int seed_count, double* lb, double* ub, int* chg_cnt_p) noexcept nogil
    cdef bint propagate_single_c(self, int var_idx, double* lb, double* ub, int* chg_cnt_out) noexcept nogil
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
    ) noexcept nogil
    cdef BoundDelta _chain_changes(self, BoundDelta base, int chg_cnt)
