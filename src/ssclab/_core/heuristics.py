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
        post_map.sub_elim,
        post_map.sub_keep,
        post_map.sub_alpha,
        post_map.sub_beta,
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
    """Multi-strategy guided diving heuristic (fractional batch diving + lock-guided diving)."""
    n = presolved.num_vars
    if n == 0 or x_root_lp is None:
        return None

    best_sol = _run_single_dive_pass(
        solver, presolved, original, post_map, x_root_lp, node_lb, node_ub, snap, config, stats, False
    )
    best_obj = (
        original.to_internal_objective(original.evaluate_original_objective(best_sol))
        if best_sol is not None
        else math.inf
    )

    if n <= 2500:
        lock_sol = _run_single_dive_pass(
            solver, presolved, original, post_map, x_root_lp, node_lb, node_ub, snap, config, stats, True
        )
        if lock_sol is not None:
            lock_obj = original.to_internal_objective(original.evaluate_original_objective(lock_sol))
            if lock_obj < best_obj - 1e-9:
                best_sol = lock_sol
    return best_sol


def _run_single_dive_pass(
    solver: DualSimplexSolver,
    presolved: MipModel,
    original: MipModel,
    post_map: PostsolveMap,
    x_root_lp: np.ndarray,
    node_lb: np.ndarray,
    node_ub: np.ndarray,
    snap: BasisSnapshot | None,
    config: SolverConfig,
    stats: SolverStats,
    lock_guided: bool,
) -> np.ndarray | None:
    n = presolved.num_vars
    saved_rows = solver.num_rows
    d_lb = node_lb[:n].copy()
    d_ub = node_ub[:n].copy()
    cur_x = x_root_lp[:n].copy()
    cur_snap = snap

    up_locks, down_locks = presolved.get_locks() if lock_guided else (None, None)

    max_steps = min(max(120, int(config.root_diving_max_depth) * 3), n + 10)
    backtracks = 0
    max_backtracks = 8
    for _step in range(max_steps):
        best_var = -1
        best_score = math.inf
        batch_vars: list[int] = []
        for j in range(n):
            if presolved.var_type[j] == VAR_CONTINUOUS or d_ub[j] - d_lb[j] <= config.int_tol:
                continue
            xj = float(cur_x[j])
            dist = abs(xj - float(np.rint(xj)))
            if dist <= config.int_tol:
                continue
            if (
                (not lock_guided)
                and dist < 0.04
                and len(batch_vars) < 8
                and presolved.var_type[j] == VAR_BINARY
                and (not presolved.is_semicont[j])
            ):
                batch_vars.append(j)
            if lock_guided:
                ul = int(up_locks[j])
                dl = int(down_locks[j])
                score = (ul if ul <= dl else dl) + 0.5 * dist
            else:
                score = dist
            if score < best_score:
                best_score = score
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

        if (not lock_guided) and len(batch_vars) >= 2:
            saved_b = [(vj, float(d_lb[vj]), float(d_ub[vj])) for vj in batch_vars]
            for vj in batch_vars:
                t_val = _clamp(float(np.rint(cur_x[vj])), float(d_lb[vj]), float(d_ub[vj]))
                d_lb[vj] = t_val
                d_ub[vj] = t_val
            b_res = solver.warm_start_solve(cur_snap, d_lb, d_ub, 250, True)
            stats.simplex_iterations += b_res.iterations
            if b_res.status == LpStatus.OPTIMAL and b_res.primal_values is not None:
                cur_x = b_res.primal_values
                cur_snap = b_res.basis
                continue
            for vj, ol, ou in saved_b:
                d_lb[vj] = ol
                d_ub[vj] = ou

        prev_lb = float(d_lb[best_var])
        prev_ub = float(d_ub[best_var])
        go_up = False
        fl = 0.0
        cl = 0.0
        has_alt = False
        if presolved.is_semicont[best_var] and cur_x[best_var] < presolved.semi_lower[best_var] - config.primal_tol:
            sl = float(presolved.semi_lower[best_var])
            if cur_x[best_var] < 0.5 * sl:
                d_lb[best_var] = 0.0
                d_ub[best_var] = 0.0
            else:
                d_lb[best_var] = max(prev_lb, sl)
        else:
            fl = math.floor(float(cur_x[best_var]))
            cl = math.ceil(float(cur_x[best_var]))
            if lock_guided:
                ul = int(up_locks[best_var])
                dl = int(down_locks[best_var])
                if ul < dl:
                    go_up = True
                elif dl < ul:
                    go_up = False
                else:
                    go_up = (float(cur_x[best_var]) - fl) >= 0.5
            else:
                go_up = (float(cur_x[best_var]) - fl) >= 0.5

            if go_up:
                if cl <= prev_ub + 1e-9:
                    d_lb[best_var] = max(prev_lb, cl)
                    has_alt = fl >= prev_lb - 1e-9
                else:
                    d_ub[best_var] = min(prev_ub, fl)
                    go_up = False
            else:
                if fl >= prev_lb - 1e-9:
                    d_ub[best_var] = min(prev_ub, fl)
                    has_alt = cl <= prev_ub + 1e-9
                else:
                    d_lb[best_var] = max(prev_lb, cl)
                    go_up = True

        res = solver.warm_start_solve(cur_snap, d_lb, d_ub, 250, True)
        stats.simplex_iterations += res.iterations
        if res.status == LpStatus.INFEASIBLE and has_alt and backtracks < max_backtracks:
            backtracks += 1
            d_lb[best_var] = prev_lb
            d_ub[best_var] = prev_ub
            if go_up:
                d_ub[best_var] = min(prev_ub, fl)
            else:
                d_lb[best_var] = max(prev_lb, cl)
            res = solver.warm_start_solve(cur_snap, d_lb, d_ub, 250, True)
            stats.simplex_iterations += res.iterations
        if res.status != LpStatus.OPTIMAL or res.primal_values is None:
            break
        cur_x = res.primal_values
        cur_snap = res.basis

    rounded = try_rounding(presolved, original, post_map, cur_x, d_lb, d_ub, config)
    _restore_solver(solver, saved_rows, snap, node_lb, node_ub)
    return rounded


def try_partition_rounding(
    solver: DualSimplexSolver,
    presolved: MipModel,
    original: MipModel,
    post_map: PostsolveMap,
    x_lp: np.ndarray | None,
    node_lb: np.ndarray,
    node_ub: np.ndarray,
    snap: BasisSnapshot | None,
    config: SolverConfig,
    stats: SolverStats,
) -> np.ndarray | None:
    """Set-partitioning / GUB-aware rounding at the root node."""
    n = presolved.num_vars
    m = presolved.num_rows
    if n == 0 or m < 4 or x_lp is None:
        return None

    part_rows: list[int] = []
    for i in range(m):
        lhs_i = float(presolved.row_lhs[i])
        rhs_i = float(presolved.row_rhs[i])
        if math.isinf(lhs_i) or math.isinf(rhs_i) or abs(lhs_i - 1.0) > 1e-9 or abs(rhs_i - 1.0) > 1e-9:
            continue
        cols = presolved.row_col_idx[i]
        vals = presolved.row_val[i]
        if len(cols) < 2:
            continue
        ok = True
        for k in range(len(cols)):
            j = int(cols[k])
            if presolved.var_type[j] != VAR_BINARY or abs(float(vals[k]) - 1.0) > 1e-9:
                ok = False
                break
        if ok:
            part_rows.append(i)
    if len(part_rows) < 4:
        return None

    saved_rows = solver.num_rows
    d_lb = node_lb[:n].copy()
    d_ub = node_ub[:n].copy()
    assigned = np.zeros(n, dtype=np.bool_)

    for r in part_rows:
        cols = presolved.row_col_idx[r]
        already_one = -1
        best_col = -1
        best_val = -1.0
        for k in range(len(cols)):
            j = int(cols[k])
            if d_lb[j] > 0.5:
                already_one = j
                break
            if d_ub[j] > 0.5 and not assigned[j] and float(x_lp[j]) > best_val:
                best_val = float(x_lp[j])
                best_col = j
        pick = already_one if already_one >= 0 else best_col
        if pick < 0:
            return None
        for k in range(len(cols)):
            j = int(cols[k])
            val = 1.0 if j == pick else 0.0
            d_lb[j] = val
            d_ub[j] = val
            assigned[j] = True

    res = solver.warm_start_solve(snap, d_lb, d_ub, 400, False)
    stats.simplex_iterations += res.iterations
    if (res.status != LpStatus.OPTIMAL or res.primal_values is None) and solver.num_rows > presolved.num_rows:
        clean_solver = DualSimplexSolver(presolved, config)
        res = clean_solver.warm_start_solve(None, d_lb, d_ub, 400, False)
        stats.simplex_iterations += res.iterations
    sol: np.ndarray | None = None
    if res.status == LpStatus.OPTIMAL and res.primal_values is not None:
        orig_cand = post_map.unmap_solution(res.primal_values)
        original.snap_integers(orig_cand)
        if original.verify_feasibility(orig_cand, config):
            sol = orig_cand
        else:
            sol = try_rounding(presolved, original, post_map, res.primal_values, d_lb, d_ub, config)

    # Pass 2: Covering-Aware Partition Rounding (when Pass 1 failed and binary covering rows sum x_j >= d exist)
    if sol is None:
        var_to_part = np.full(n, -1, dtype=np.int32)
        disjoint = True
        for p_idx, r in enumerate(part_rows):
            for c in presolved.row_col_idx[r]:
                ci = int(c)
                if var_to_part[ci] >= 0:
                    disjoint = False
                    break
                var_to_part[ci] = p_idx
            if not disjoint:
                break
        if disjoint:
            cover_rows: list[tuple[int, int]] = []
            for i in range(m):
                lhs_i = float(presolved.row_lhs[i])
                rhs_i = float(presolved.row_rhs[i])
                if math.isinf(lhs_i) or lhs_i < 1.0 - 1e-9 or not math.isinf(rhs_i):
                    continue
                cols = presolved.row_col_idx[i]
                vals = presolved.row_val[i]
                if len(cols) < 2:
                    continue
                if all(
                    presolved.var_type[int(cols[k])] == VAR_BINARY
                    and float(vals[k]) >= 1.0 - 1e-9
                    and var_to_part[int(cols[k])] >= 0
                    for k in range(len(cols))
                ):
                    cover_rows.append((i, int(math.ceil(lhs_i - 1e-9))))
            if cover_rows:
                cover_rows.sort(key=lambda item: len(presolved.row_col_idx[item[0]]))
                c_lb = node_lb[:n].copy()
                c_ub = node_ub[:n].copy()
                part_done = np.zeros(len(part_rows), dtype=np.bool_)
                ok2 = True

                for p_idx, r in enumerate(part_rows):
                    cols = presolved.row_col_idx[r]
                    for c in cols:
                        ci = int(c)
                        if c_lb[ci] > 0.5:
                            for c2 in cols:
                                v = 1.0 if int(c2) == ci else 0.0
                                c_lb[int(c2)] = v
                                c_ub[int(c2)] = v
                            part_done[p_idx] = True
                            break

                for r_cov, req in cover_rows:
                    if not ok2:
                        break
                    cov_cols = presolved.row_col_idx[r_cov]
                    have = sum(1 for c in cov_cols if c_lb[int(c)] > 0.5)
                    while have < req:
                        best_j = -1
                        best_v = -1.0
                        for c in cov_cols:
                            j = int(c)
                            p_idx = int(var_to_part[j])
                            if (not part_done[p_idx]) and c_ub[j] > 0.5 and float(x_lp[j]) > best_v:
                                best_v = float(x_lp[j])
                                best_j = j
                        if best_j < 0:
                            ok2 = False
                            break
                        p_idx = int(var_to_part[best_j])
                        for c2 in presolved.row_col_idx[part_rows[p_idx]]:
                            v = 1.0 if int(c2) == best_j else 0.0
                            c_lb[int(c2)] = v
                            c_ub[int(c2)] = v
                        part_done[p_idx] = True
                        have += 1

                for p_idx, r in enumerate(part_rows):
                    if not ok2:
                        break
                    if part_done[p_idx]:
                        continue
                    cols = presolved.row_col_idx[r]
                    best_col = -1
                    best_val = -1.0
                    for c in cols:
                        j = int(c)
                        if c_ub[j] > 0.5 and float(x_lp[j]) > best_val:
                            best_val = float(x_lp[j])
                            best_col = j
                    if best_col < 0:
                        ok2 = False
                        break
                    for c in cols:
                        v = 1.0 if int(c) == best_col else 0.0
                        c_lb[int(c)] = v
                        c_ub[int(c)] = v
                    part_done[p_idx] = True

                if ok2:
                    res2 = solver.warm_start_solve(snap, c_lb, c_ub, 500, False)
                    stats.simplex_iterations += res2.iterations
                    if res2.status != LpStatus.OPTIMAL and solver.num_rows > presolved.num_rows:
                        clean_solver = DualSimplexSolver(presolved, config)
                        res2 = clean_solver.warm_start_solve(None, c_lb, c_ub, 500, False)
                        stats.simplex_iterations += res2.iterations
                    if res2.status == LpStatus.OPTIMAL and res2.primal_values is not None:
                        orig_cand = post_map.unmap_solution(res2.primal_values)
                        original.snap_integers(orig_cand)
                        if original.verify_feasibility(orig_cand, config):
                            sol = orig_cand
                        else:
                            sol = try_rounding(presolved, original, post_map, res2.primal_values, c_lb, c_ub, config)

    _restore_solver(solver, saved_rows, snap, node_lb, node_ub)
    return sol


def try_feasibility_pump(
    presolved: MipModel,
    original: MipModel,
    post_map: PostsolveMap,
    x_lp: np.ndarray | None,
    config: SolverConfig,
) -> np.ndarray | None:
    """Lightweight L1-distance Feasibility Pump at root when no incumbent exists yet."""
    n = presolved.num_vars
    if n == 0 or n > 2000 or x_lp is None:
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

    obj_norm = float(np.linalg.norm(presolved.obj))
    alpha = 0.5 if obj_norm > 1e-9 else 0.0
    pump_step = DualSimplexSolver(pump_model, config)
    last_pump_snap: BasisSnapshot | None = None

    for _it in range(20):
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
                elif presolved.var_type[j] == VAR_INTEGER and rng.random() < 0.20:
                    delta = 1.0 if rng.random() < 0.5 else -1.0
                    x_rounded[j] = _clamp(float(x_rounded[j]) + delta, float(presolved.lb[j]), float(presolved.ub[j]))
        prev_rounded[:] = x_rounded

        one_minus_alpha = 1.0 - alpha
        for j in range(n):
            vt = int(presolved.var_type[j])
            l1 = 0.0
            if vt == VAR_BINARY:
                l1 = 1.0 if x_rounded[j] < 0.5 else -1.0
            elif vt == VAR_INTEGER:
                if x_rounded[j] <= presolved.lb[j] + 0.5:
                    l1 = 1.0
                elif x_rounded[j] >= presolved.ub[j] - 0.5:
                    l1 = -1.0
                else:
                    l1 = 1.0 if x_cur[j] >= x_rounded[j] else -1.0
            o_term = (alpha * float(presolved.obj[j]) / obj_norm) if alpha > 1e-6 else 0.0
            pump_model.obj[j] = one_minus_alpha * l1 + o_term
        alpha *= 0.78
        if alpha < 0.02:
            alpha = 0.0

        pump_step.update_objective(pump_model.obj)
        if last_pump_snap is None:
            res = pump_step.solve_initial(500)
        else:
            res = pump_step.warm_start_solve(last_pump_snap, presolved.lb, presolved.ub, 500, False)
        if res.status != LpStatus.OPTIMAL or res.primal_values is None:
            if last_pump_snap is not None:
                last_pump_snap = None
                res = pump_step.solve_initial(500)
            if res.status != LpStatus.OPTIMAL or res.primal_values is None:
                break
        last_pump_snap = res.basis
        x_cur = res.primal_values

    return None


def try_rins(
    tree_model: MipModel,
    original: MipModel,
    post_map: PostsolveMap,
    x_lp: np.ndarray | None,
    incumbent_orig: np.ndarray | None,
    config: SolverConfig,
    presolved_model: MipModel | None = None,
) -> np.ndarray | None:
    """Relaxation Induced Neighborhood Search (RINS): fix integer/binary variables agreeing
    between current LP relaxation and best incumbent, then solve a bounded single-threaded sub-MIP.
    """
    n = tree_model.num_vars
    if x_lp is None or incumbent_orig is None or n == 0 or tree_model.sos_constraints:
        return None

    # If incumbent_orig violates any added root cut (e.g. non-lex incumbent vs orbitope cuts),
    # fall back to presolved_model so RINS does not start infeasible.
    base_model = tree_model
    if presolved_model is not None and tree_model.num_rows > presolved_model.num_rows:
        inc_p = np.zeros(n, dtype=np.float64)
        for j in range(n):
            oi = int(post_map.presolved_to_orig[j])
            if 0 <= oi < len(incumbent_orig):
                inc_p[j] = float(incumbent_orig[oi])
        for i in range(presolved_model.num_rows, tree_model.num_rows):
            rhs_i = float(tree_model.row_rhs[i])
            if not math.isinf(rhs_i):
                cols = tree_model.row_col_idx[i]
                vals = tree_model.row_val[i]
                act = float(np.dot(vals, inc_p[cols])) if len(cols) > 0 else 0.0
                if act > rhs_i + config.feas_check_tol * (1.0 + abs(rhs_i)):
                    base_model = presolved_model
                    break

    sub_lb = tree_model.copy_lb()
    sub_ub = tree_model.copy_ub()
    fixed = 0
    free_int = 0
    total_int = 0

    for j in range(n):
        if base_model.var_type[j] == VAR_CONTINUOUS or base_model.is_semicont[j]:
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
        num_rows=base_model.num_rows,
        maximize=base_model.maximize,
        obj=base_model.obj,
        obj_offset=base_model.obj_offset,
        lb=sub_lb,
        ub=sub_ub,
        var_type=base_model.var_type,
        is_semicont=base_model.is_semicont,
        semi_lower=base_model.semi_lower,
        semi_upper=base_model.semi_upper,
        var_names=base_model.var_names,
        row_col_idx=base_model.row_col_idx,
        row_val=base_model.row_val,
        row_lhs=base_model.row_lhs,
        row_rhs=base_model.row_rhs,
        sos_constraints=base_model.sos_constraints,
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
