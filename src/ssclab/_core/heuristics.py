"""Primal heuristics: rounding (nearest & lock-guided), fractional diving, and Feasibility Pump."""

from __future__ import annotations

import math
import random
import numpy as np

from ssclab.config import BasisSnapshot, SolverConfig, SolverStats
from ssclab.model import MipModel, VAR_BINARY, VAR_CONTINUOUS, VAR_INTEGER
from ssclab._core._milp_kernels import try_rounding_fast
from ssclab._core.dual_simplex import DualSimplexSolver, LpStatus
from ssclab._core.presolver import PostsolveMap


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isinf(lo) and val < lo:
        return lo
    if not math.isinf(hi) and val > hi:
        return hi
    return val


def try_rounding(
    presolved: MipModel,
    original: MipModel,
    post_map: PostsolveMap,
    x_lp: np.ndarray | None,
    node_lb: np.ndarray,
    node_ub: np.ndarray,
    config: SolverConfig,
) -> np.ndarray | None:
    """Attempt nearest-integer and lock-guided rounding; return verified original-space solution or None."""
    n = presolved.num_vars
    if x_lp is None or len(x_lp) < n or n == 0:
        return None

    up_locks, down_locks = presolved.get_locks()
    o_row_ptr, o_col_idx, o_vals = original.get_csr_arrays()

    orig_cand, strategy = try_rounding_fast(
        np.ascontiguousarray(x_lp, dtype=np.float64),
        n,
        presolved.var_type,
        presolved.is_semicont_u8,
        presolved.semi_lower,
        np.ascontiguousarray(node_lb, dtype=np.float64),
        np.ascontiguousarray(node_ub, dtype=np.float64),
        up_locks,
        down_locks,
        post_map.orig_to_presolved,
        post_map.orig_fixed_values,
        original.num_vars,
        original.num_rows,
        original.lb,
        original.ub,
        original.var_type,
        original.is_semicont_u8,
        original.semi_lower,
        original.semi_upper,
        o_row_ptr,
        o_col_idx,
        o_vals,
        original.row_lhs,
        original.row_rhs,
        config.primal_tol,
        config.feas_check_tol,
        config.int_tol,
    )
    if strategy == 0 or orig_cand is None:
        return None
    if original.sos_constraints:
        if not original.verify_feasibility(orig_cand, config):
            return None
    return orig_cand


def _restore_solver(
    solver: DualSimplexSolver,
    saved_rows: int,
    snap: BasisSnapshot | None,
    node_lb: np.ndarray,
    node_ub: np.ndarray,
) -> None:
    if solver.num_rows > saved_rows:
        solver.truncate_cuts(saved_rows)
    if snap is not None:
        solver.warm_start_solve(snap, node_lb, node_ub, 50, False)


def try_diving(
    solver: DualSimplexSolver,
    presolved: MipModel,
    original: MipModel,
    post_map: PostsolveMap,
    x_root_lp: np.ndarray | None,
    node_lb: np.ndarray,
    node_ub: np.ndarray,
    snap: BasisSnapshot | None,
    config: SolverConfig,
    stats: SolverStats,
) -> np.ndarray | None:
    """Fractional diving heuristic with warm-start Dual Simplex."""
    n = presolved.num_vars
    if n == 0 or x_root_lp is None:
        return None
    saved_rows = solver.num_rows
    d_lb = node_lb[:n].copy()
    d_ub = node_ub[:n].copy()
    cur_x = x_root_lp[:n].copy()
    cur_snap = snap

    max_depth = min(max(10, int(config.root_diving_max_depth)), n + 5)
    for _step in range(max_depth):
        best_var = -1
        min_frac_dist = 1.0
        for j in range(n):
            if presolved.var_type[j] == VAR_CONTINUOUS:
                continue
            dist = abs(float(cur_x[j]) - float(np.rint(cur_x[j])))
            if config.int_tol < dist < min_frac_dist:
                min_frac_dist = dist
                best_var = j

        if best_var < 0:
            for j in range(n):
                if (
                    presolved.is_semicont[j]
                    and cur_x[j] > config.primal_tol
                    and cur_x[j] < presolved.semi_lower[j] - config.primal_tol
                ):
                    best_var = j
                    break
            if best_var < 0:
                orig_x = post_map.unmap_solution(cur_x)
                original.snap_integers(orig_x)
                if original.verify_feasibility(orig_x, config):
                    _restore_solver(solver, saved_rows, snap, node_lb, node_ub)
                    return orig_x
                break

        if presolved.is_semicont[best_var] and cur_x[best_var] < presolved.semi_lower[best_var] - config.primal_tol:
            sl = float(presolved.semi_lower[best_var])
            if cur_x[best_var] < 0.5 * sl:
                d_lb[best_var] = 0.0
                d_ub[best_var] = 0.0
            else:
                d_lb[best_var] = max(float(d_lb[best_var]), sl)
        else:
            target = _clamp(float(np.rint(cur_x[best_var])), float(d_lb[best_var]), float(d_ub[best_var]))
            d_lb[best_var] = target
            d_ub[best_var] = target

        res = solver.warm_start_solve(cur_snap, d_lb, d_ub, 250, True)
        stats.simplex_iterations += res.iterations
        if res.status != LpStatus.OPTIMAL or res.primal_values is None:
            break
        cur_x = res.primal_values
        cur_snap = res.basis

    rounded = try_rounding(presolved, original, post_map, cur_x, d_lb, d_ub, config)
    _restore_solver(solver, saved_rows, snap, node_lb, node_ub)
    return rounded


def try_feasibility_pump(
    presolved: MipModel,
    original: MipModel,
    post_map: PostsolveMap,
    x_lp: np.ndarray | None,
    config: SolverConfig,
) -> np.ndarray | None:
    """Lightweight L1-distance Feasibility Pump at root when no incumbent exists yet."""
    n = presolved.num_vars
    if n == 0 or n > 600 or x_lp is None:
        return None

    zero_obj = np.zeros(n, dtype=np.float64)
    pump_model = MipModel(
        num_vars=n,
        num_rows=presolved.num_rows,
        maximize=False,
        obj=zero_obj,
        obj_offset=0.0,
        lb=presolved.copy_lb(),
        ub=presolved.copy_ub(),
        var_type=presolved.var_type,
        is_semicont=presolved.is_semicont,
        semi_lower=presolved.semi_lower,
        semi_upper=presolved.semi_upper,
        var_names=presolved.var_names,
        row_col_idx=presolved.row_col_idx,
        row_val=presolved.row_val,
        row_lhs=presolved.row_lhs,
        row_rhs=presolved.row_rhs,
        sos_constraints=presolved.sos_constraints,
    )

    x_cur = x_lp[:n].copy()
    x_rounded = np.zeros(n, dtype=np.float64)
    prev_rounded = np.full(n, math.nan, dtype=np.float64)
    rng = random.Random(42)

    for _it in range(10):
        for j in range(n):
            if presolved.var_type[j] != VAR_CONTINUOUS:
                x_rounded[j] = _clamp(float(np.rint(x_cur[j])), float(presolved.lb[j]), float(presolved.ub[j]))
            else:
                x_rounded[j] = x_cur[j]

        orig_cand = post_map.unmap_solution(x_rounded)
        original.snap_integers(orig_cand)
        if original.verify_feasibility(orig_cand, config):
            return orig_cand

        same_as_prev = True
        for j in range(n):
            if presolved.var_type[j] != VAR_CONTINUOUS:
                if math.isnan(prev_rounded[j]) or abs(float(x_rounded[j]) - float(prev_rounded[j])) > 0.5:
                    same_as_prev = False
                    break
        if same_as_prev:
            for j in range(n):
                if presolved.var_type[j] == VAR_BINARY and rng.random() < 0.25:
                    x_rounded[j] = 1.0 - x_rounded[j]
        prev_rounded[:] = x_rounded

        for j in range(n):
            vt = int(presolved.var_type[j])
            if vt == VAR_BINARY:
                pump_model.obj[j] = 1.0 if x_rounded[j] < 0.5 else -1.0
            elif vt == VAR_INTEGER:
                if x_rounded[j] <= presolved.lb[j] + 0.5:
                    pump_model.obj[j] = 1.0
                elif x_rounded[j] >= presolved.ub[j] - 0.5:
                    pump_model.obj[j] = -1.0
                else:
                    pump_model.obj[j] = 0.0
            else:
                pump_model.obj[j] = 0.0

        pump_step = DualSimplexSolver(pump_model, config)
        res = pump_step.solve_initial(300)
        if res.status != LpStatus.OPTIMAL or res.primal_values is None:
            break
        x_cur = res.primal_values

    return None


def try_rins(
    tree_model: MipModel,
    original: MipModel,
    post_map: PostsolveMap,
    x_lp: np.ndarray | None,
    incumbent_orig: np.ndarray | None,
    config: SolverConfig,
) -> np.ndarray | None:
    """Relaxation Induced Neighborhood Search (RINS): fix integer/binary variables agreeing
    between current LP relaxation and best incumbent, then solve a bounded single-threaded sub-MIP.
    """
    n = tree_model.num_vars
    if x_lp is None or incumbent_orig is None or n == 0 or tree_model.sos_constraints:
        return None

    sub_lb = tree_model.copy_lb()
    sub_ub = tree_model.copy_ub()
    fixed = 0
    free_int = 0
    total_int = 0

    for j in range(n):
        if tree_model.var_type[j] == VAR_CONTINUOUS or tree_model.is_semicont[j]:
            continue
        if sub_ub[j] - sub_lb[j] <= 1e-6:
            continue
        total_int += 1
        orig_j = int(post_map.presolved_to_orig[j])
        inc_val = float(np.rint(incumbent_orig[orig_j]))
        if abs(float(x_lp[j]) - inc_val) <= 1e-4 and inc_val >= sub_lb[j] - 1e-6 and inc_val <= sub_ub[j] + 1e-6:
            sub_lb[j] = inc_val
            sub_ub[j] = inc_val
            fixed += 1
        else:
            free_int += 1

    max_free = min(80, max(10, (3 * total_int) // 4))
    if fixed < 3 or free_int < 1 or free_int > max_free:
        return None

    sub_model = MipModel(
        num_vars=n,
        num_rows=tree_model.num_rows,
        maximize=tree_model.maximize,
        obj=tree_model.obj,
        obj_offset=tree_model.obj_offset,
        lb=sub_lb,
        ub=sub_ub,
        var_type=tree_model.var_type,
        is_semicont=tree_model.is_semicont,
        semi_lower=tree_model.semi_lower,
        semi_upper=tree_model.semi_upper,
        var_names=tree_model.var_names,
        row_col_idx=tree_model.row_col_idx,
        row_val=tree_model.row_val,
        row_lhs=tree_model.row_lhs,
        row_rhs=tree_model.row_rhs,
        sos_constraints=tree_model.sos_constraints,
    )

    from ssclab._core.branch_and_cut import BranchAndCutSolver

    try:
        sub_out = BranchAndCutSolver(sub_model, config.for_rins_sub_mip(150)).solve()
    except Exception:
        return None

    if sub_out.incumbent_values is None:
        return None

    orig_cand = post_map.unmap_solution(sub_out.incumbent_values)
    original.snap_integers(orig_cand)
    if not original.verify_feasibility(orig_cand, config):
        return None

    cand_obj = original.to_internal_objective(original.evaluate_original_objective(orig_cand))
    inc_obj = original.to_internal_objective(original.evaluate_original_objective(incumbent_orig))
    if cand_obj < inc_obj - 1e-7:
        return orig_cand
    return None
