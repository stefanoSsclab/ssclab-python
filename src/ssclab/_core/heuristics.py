"""Primal heuristics: rounding (nearest & lock-guided), fractional diving, and Feasibility Pump."""

from __future__ import annotations

import math
import random
import numpy as np

from ssclab.config import BasisSnapshot, SolverConfig, SolverStats
from ssclab.model import MipModel, VAR_BINARY, VAR_CONTINUOUS, VAR_INTEGER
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
    if x_lp is None or len(x_lp) < n:
        return None

    # Strategy 1: nearest integer rounding
    cand1 = x_lp[:n].copy()
    for j in range(n):
        if presolved.var_type[j] != VAR_CONTINUOUS:
            cand1[j] = _clamp(float(np.rint(cand1[j])), float(node_lb[j]), float(node_ub[j]))
        if presolved.is_semicont[j]:
            sl = float(presolved.semi_lower[j])
            if cand1[j] < sl - config.primal_tol:
                cand1[j] = sl if cand1[j] >= 0.5 * sl else 0.0

    orig1 = post_map.unmap_solution(cand1)
    original.snap_integers(orig1)
    if original.verify_feasibility(orig1, config):
        return orig1

    # Strategy 2: lock-guided rounding
    up_locks = np.zeros(n, dtype=np.int32)
    down_locks = np.zeros(n, dtype=np.int32)
    for i in range(presolved.num_rows):
        has_l = not math.isinf(presolved.row_lhs[i])
        has_r = not math.isinf(presolved.row_rhs[i])
        cols = presolved.row_col_idx[i]
        vals = presolved.row_val[i]
        for k in range(len(cols)):
            j = int(cols[k])
            a = float(vals[k])
            if has_r:
                if a > 0.0:
                    up_locks[j] += 1
                elif a < 0.0:
                    down_locks[j] += 1
            if has_l:
                if a > 0.0:
                    down_locks[j] += 1
                elif a < 0.0:
                    up_locks[j] += 1

    cand2 = x_lp[:n].copy()
    for j in range(n):
        if presolved.var_type[j] != VAR_CONTINUOUS:
            val = float(cand2[j])
            rv = float(np.rint(val))
            if abs(val - rv) <= config.int_tol:
                cand2[j] = rv
            elif up_locks[j] < down_locks[j]:
                cand2[j] = _clamp(math.ceil(val), float(node_lb[j]), float(node_ub[j]))
            elif down_locks[j] < up_locks[j]:
                cand2[j] = _clamp(math.floor(val), float(node_lb[j]), float(node_ub[j]))
            else:
                cand2[j] = _clamp(rv, float(node_lb[j]), float(node_ub[j]))

    orig2 = post_map.unmap_solution(cand2)
    original.snap_integers(orig2)
    if original.verify_feasibility(orig2, config):
        return orig2

    return None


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

    max_depth = min(35, n + 5)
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
