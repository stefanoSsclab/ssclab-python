"""Pure continuous LP solver orchestrating Presolver, Ruiz scaling, and DualSimplexSolver."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np

from ssclab.config import SolverConfig, SolverStats
from ssclab.model import MipModel
from ssclab.types import SolutionType
from ssclab._core.dual_simplex import DualSimplexSolver, LpStatus
from ssclab._core.presolver import PostsolveMap, presolve


@dataclass
class LpOutcome:
    status: SolutionType
    solution_values: np.ndarray | None
    dual_values: np.ndarray | None
    reduced_costs: np.ndarray | None
    iterations: int
    mean_error: float
    max_error: float
    scaled: bool
    stats: SolverStats


class _RuizScaling:
    def __init__(self, scaled_model: MipModel, row_scale: np.ndarray, col_scale: np.ndarray) -> None:
        self.scaled_model = scaled_model
        self.row_scale = row_scale
        self.col_scale = col_scale

    def unscale_primal(self, scaled_x: np.ndarray) -> np.ndarray:
        return scaled_x * self.col_scale

    def unscale_dual(self, scaled_pi: np.ndarray) -> np.ndarray:
        return scaled_pi * self.row_scale


def _identity_postsolve_map(n: int, m: int) -> PostsolveMap:
    vmap = np.arange(n, dtype=np.int32)
    rmap = np.arange(m, dtype=np.int32)
    return PostsolveMap(n, n, vmap, vmap.copy(), np.zeros(n, dtype=np.float64), m, rmap)


def _compute_original_residuals(model: MipModel, x: np.ndarray) -> tuple[float, float]:
    m = model.num_rows
    n = model.num_vars
    sum_row_err = 0.0
    max_err = 0.0

    for j in range(n):
        v = float(x[j])
        if not math.isinf(model.lb[j]) and v < model.lb[j]:
            e = float(model.lb[j]) - v
            if e > max_err:
                max_err = e
        if not math.isinf(model.ub[j]) and v > model.ub[j]:
            e = v - float(model.ub[j])
            if e > max_err:
                max_err = e

    for i in range(m):
        cols = model.row_col_idx[i]
        vals = model.row_val[i]
        act = float(np.dot(vals, x[cols])) if len(cols) > 0 else 0.0
        row_err = 0.0
        if not math.isinf(model.row_lhs[i]) and act < model.row_lhs[i]:
            row_err = max(row_err, float(model.row_lhs[i]) - act)
        if not math.isinf(model.row_rhs[i]) and act > model.row_rhs[i]:
            row_err = max(row_err, act - float(model.row_rhs[i]))
        sum_row_err += row_err
        if row_err > max_err:
            max_err = row_err

    mean_row_err = (sum_row_err / m) if m > 0 else 0.0
    return mean_row_err, max_err


def _compute_original_reduced_costs(model: MipModel, orig_y: np.ndarray) -> np.ndarray:
    n = model.num_vars
    m = model.num_rows
    sense_sign = -1.0 if model.maximize else 1.0
    r = sense_sign * model.obj.copy()
    for i in range(m):
        yi = float(orig_y[i])
        if yi == 0.0:
            continue
        cols = model.row_col_idx[i]
        vals = model.row_val[i]
        if len(cols) > 0:
            r[cols] -= yi * vals
    r[np.abs(r) <= 1e-14] = 0.0
    return r


def _verify_original_dual(
    model: MipModel,
    x: np.ndarray,
    y: np.ndarray,
    r: np.ndarray,
    cfg: SolverConfig,
) -> bool:
    m = model.num_rows
    n = model.num_vars
    d_tol = max(1e-6, cfg.dual_tol * 100.0)
    p_tol = max(1e-6, cfg.feas_check_tol * 10.0)
    maximize = model.maximize

    sense_sign = -1.0 if maximize else 1.0
    dual_obj = sense_sign * float(model.obj_offset)

    for i in range(m):
        yi = float(y[i])
        if not math.isfinite(yi):
            return False
        cols = model.row_col_idx[i]
        vals = model.row_val[i]
        act = float(np.dot(vals, x[cols])) if len(cols) > 0 else 0.0
        has_lhs = not math.isinf(model.row_lhs[i])
        has_rhs = not math.isinf(model.row_rhs[i])
        if not has_lhs and has_rhs:
            if (yi < -d_tol) if maximize else (yi > d_tol):
                return False
            if abs(yi) > d_tol and abs(float(model.row_rhs[i]) - act) > p_tol * (1.0 + abs(float(model.row_rhs[i]))):
                return False
            dual_obj += float(model.row_rhs[i]) * yi
        elif has_lhs and not has_rhs:
            if (yi > d_tol) if maximize else (yi < -d_tol):
                return False
            if abs(yi) > d_tol and abs(act - float(model.row_lhs[i])) > p_tol * (1.0 + abs(float(model.row_lhs[i]))):
                return False
            dual_obj += float(model.row_lhs[i]) * yi
        elif has_lhs and has_rhs:
            lhs_i = float(model.row_lhs[i])
            rhs_i = float(model.row_rhs[i])
            if abs(rhs_i - lhs_i) <= 1e-12:
                dual_obj += rhs_i * yi
            else:
                if (yi > d_tol) if maximize else (yi < -d_tol):
                    if abs(rhs_i - act) > p_tol * (1.0 + abs(rhs_i)):
                        return False
                    dual_obj += rhs_i * yi
                elif (yi < -d_tol) if maximize else (yi > d_tol):
                    if abs(act - lhs_i) > p_tol * (1.0 + abs(lhs_i)):
                        return False
                    dual_obj += lhs_i * yi
                else:
                    dual_obj += act * yi

    for j in range(n):
        rj = float(r[j])
        if not math.isfinite(rj):
            return False
        xj = float(x[j])
        lj = float(model.lb[j])
        uj = float(model.ub[j])
        cj = sense_sign * float(model.obj[j])
        r_tol = d_tol * (1.0 + abs(cj))

        at_lb = not math.isinf(lj) and abs(xj - lj) <= p_tol * (1.0 + abs(lj))
        at_ub = not math.isinf(uj) and abs(xj - uj) <= p_tol * (1.0 + abs(uj))

        if not at_lb and not at_ub:
            if abs(rj) > r_tol:
                return False
        elif at_lb and not at_ub:
            if (rj > r_tol) if maximize else (rj < -r_tol):
                return False
        elif at_ub and not at_lb:
            if (rj < -r_tol) if maximize else (rj > r_tol):
                return False
        dual_obj += rj * xj

    primal_obj = model.evaluate_original_objective(x)
    obj_tol = max(1e-5, d_tol * (1.0 + abs(primal_obj)))
    return abs(primal_obj - dual_obj) <= obj_tol


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _compute_ruiz_scaling(model: MipModel) -> _RuizScaling | None:
    m = model.num_rows
    n = model.num_vars
    if m <= 0 or n <= 0:
        return None

    min_abs = math.inf
    max_abs = 0.0
    for i in range(m):
        vals = model.row_val[i]
        if len(vals) == 0:
            continue
        av = np.abs(vals)
        nz = av[av > 0.0]
        if len(nz) > 0:
            mn = float(nz.min())
            mx = float(nz.max())
            if mn < min_abs:
                min_abs = mn
            if mx > max_abs:
                max_abs = mx

    if max_abs == 0.0 or not math.isfinite(min_abs) or (max_abs / min_abs) <= 100.0:
        return None

    row_scale = np.ones(m, dtype=np.float64)
    col_scale = np.ones(n, dtype=np.float64)
    col_max = np.zeros(n, dtype=np.float64)

    for _sweep in range(8):
        for i in range(m):
            cols = model.row_col_idx[i]
            vals = model.row_val[i]
            if len(cols) == 0:
                continue
            rs = float(row_scale[i])
            r_max = float(np.max(np.abs(rs * vals * col_scale[cols])))
            if r_max > 1e-12:
                row_scale[i] = _clamp(rs / math.sqrt(r_max), 1e-8, 1e8)

        col_max.fill(0.0)
        for i in range(m):
            cols = model.row_col_idx[i]
            vals = model.row_val[i]
            if len(cols) == 0:
                continue
            av = np.abs(float(row_scale[i]) * vals * col_scale[cols])
            np.maximum.at(col_max, cols, av)
        for j in range(n):
            if col_max[j] > 1e-12:
                col_scale[j] = _clamp(float(col_scale[j]) / math.sqrt(float(col_max[j])), 1e-8, 1e8)

    s_obj = model.obj * col_scale
    s_lb = np.where(np.isinf(model.lb), model.lb, model.lb / col_scale)
    s_ub = np.where(np.isinf(model.ub), model.ub, model.ub / col_scale)

    s_row_cols = [c.copy() for c in model.row_col_idx]
    s_row_vals = [
        (float(row_scale[i]) * model.row_val[i] * col_scale[model.row_col_idx[i]])
        if len(model.row_col_idx[i]) > 0
        else np.empty(0, dtype=np.float64)
        for i in range(m)
    ]
    s_row_lhs = np.where(np.isinf(model.row_lhs), model.row_lhs, model.row_lhs * row_scale)
    s_row_rhs = np.where(np.isinf(model.row_rhs), model.row_rhs, model.row_rhs * row_scale)

    scaled_model = MipModel(
        num_vars=n,
        num_rows=m,
        maximize=model.maximize,
        obj=s_obj,
        obj_offset=model.obj_offset,
        lb=s_lb,
        ub=s_ub,
        var_type=model.var_type,
        is_semicont=model.is_semicont,
        semi_lower=model.semi_lower,
        semi_upper=model.semi_upper,
        var_names=model.var_names,
        row_col_idx=s_row_cols,
        row_val=s_row_vals,
        row_lhs=s_row_lhs,
        row_rhs=s_row_rhs,
        sos_constraints=model.sos_constraints,
    )
    return _RuizScaling(scaled_model, row_scale, col_scale)


class LpSolver:
    """High-level LP solver combining Presolver, Ruiz scaling, and DualSimplexSolver."""

    def __init__(self, original_model: MipModel, config: SolverConfig) -> None:
        self.original_model = original_model
        self.config = config
        self.stats = SolverStats()

    def solve(self) -> LpOutcome:
        t0 = time.perf_counter_ns()
        try:
            return self._solve_internal()
        finally:
            self.stats.total_time_nanos = time.perf_counter_ns() - t0

    def _solve_internal(self) -> LpOutcome:
        p_model = self.original_model
        post_map = _identity_postsolve_map(self.original_model.num_vars, self.original_model.num_rows)

        if self.config.enable_presolve:
            pres = presolve(self.original_model, self.config, self.stats)
            if pres.infeasible:
                return LpOutcome(SolutionType.VUOTUM, None, None, None, 0, 0.0, 0.0, False, self.stats)
            assert pres.presolved_model is not None and pres.postsolve_map is not None
            p_model = pres.presolved_model
            post_map = pres.postsolve_map

            if p_model.num_vars == 0:
                orig_x = post_map.unmap_solution(np.empty(0, dtype=np.float64))
                mean_err, max_err = _compute_original_residuals(self.original_model, orig_x)
                if self.original_model.verify_feasibility(orig_x, self.config):
                    if self.config.just_take_feasible:
                        self.stats.record_residual(max_err, 0.0)
                        obj = self.original_model.evaluate_original_objective(orig_x)
                        self.stats.incumbent_obj = obj
                        self.stats.root_relaxed_obj = obj
                        return LpOutcome(
                            SolutionType.FEASIBLE, orig_x, None, None, 0, mean_err, max_err, False, self.stats
                        )
                    zero_y = np.zeros(self.original_model.num_rows, dtype=np.float64)
                    orig_r = _compute_original_reduced_costs(self.original_model, zero_y)
                    if _verify_original_dual(self.original_model, orig_x, zero_y, orig_r, self.config):
                        self.stats.record_residual(max_err, 0.0)
                        obj = self.original_model.evaluate_original_objective(orig_x)
                        self.stats.incumbent_obj = obj
                        self.stats.root_relaxed_obj = obj
                        return LpOutcome(
                            SolutionType.OPTIMUM, orig_x, zero_y, orig_r, 0, mean_err, max_err, False, self.stats
                        )
                    # Presolve fixed all vars via active constraints -> solve original directly for exact duals
                    p_model = self.original_model
                    post_map = _identity_postsolve_map(self.original_model.num_vars, self.original_model.num_rows)
                else:
                    return LpOutcome(SolutionType.VUOTUM, None, None, None, 0, 0.0, 0.0, False, self.stats)
        else:
            self.stats.presolve_rows_before = self.original_model.num_rows
            self.stats.presolve_cols_before = self.original_model.num_vars
            self.stats.presolve_rows_after = self.original_model.num_rows
            self.stats.presolve_cols_after = self.original_model.num_vars

        scaling = _compute_ruiz_scaling(p_model)
        used_scaling = scaling is not None
        solve_model = scaling.scaled_model if used_scaling else p_model

        outcome = self._run_dual_and_validate(solve_model, scaling, post_map, used_scaling)

        # Fallback 1: unscaled presolved model
        if used_scaling and self._needs_fallback(outcome):
            outcome = self._run_dual_and_validate(p_model, None, post_map, False)

        # Fallback 2: original unpresolved model
        if p_model is not self.original_model and (
            self._needs_fallback(outcome) or self._needs_dual_fallback(outcome)
        ):
            id_map = _identity_postsolve_map(self.original_model.num_vars, self.original_model.num_rows)
            orig_scaling = _compute_ruiz_scaling(self.original_model)
            if orig_scaling is not None:
                outcome = self._run_dual_and_validate(orig_scaling.scaled_model, orig_scaling, id_map, True)
                if self._needs_fallback(outcome) or self._needs_dual_fallback(outcome):
                    outcome = self._run_dual_and_validate(self.original_model, None, id_map, False)
            else:
                outcome = self._run_dual_and_validate(self.original_model, None, id_map, False)

        return outcome

    def _run_dual_and_validate(
        self,
        solve_model: MipModel,
        scaling: _RuizScaling | None,
        post_map: PostsolveMap,
        scaled: bool,
    ) -> LpOutcome:
        solver = DualSimplexSolver(solve_model, self.config)
        t_lp = time.perf_counter_ns()
        lp_res = (
            solver.solve_feasible_only(self.config.max_lp_iterations)
            if self.config.just_take_feasible
            else solver.solve_initial(self.config.max_lp_iterations)
        )
        self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
        self.stats.lp_solves += 1
        self.stats.simplex_iterations += lp_res.iterations

        total_iters = int(self.stats.simplex_iterations)

        if lp_res.status == LpStatus.INFEASIBLE:
            return LpOutcome(SolutionType.VUOTUM, None, None, None, total_iters, 0.0, 0.0, scaled, self.stats)
        if lp_res.status == LpStatus.UNBOUNDED:
            return LpOutcome(SolutionType.ILLIMITATUM, None, None, None, total_iters, 0.0, 0.0, scaled, self.stats)
        if lp_res.status == LpStatus.ITERATION_LIMIT:
            return LpOutcome(SolutionType.MAX_ITERATIUM, None, None, None, total_iters, 0.0, 0.0, scaled, self.stats)
        if lp_res.status != LpStatus.OPTIMAL or lp_res.primal_values is None:
            return LpOutcome(
                SolutionType.VUOTUM, None, None, None, total_iters, math.inf, math.inf, scaled, self.stats
            )

        presolved_x = lp_res.primal_values
        if scaled and scaling is not None:
            presolved_x = scaling.unscale_primal(presolved_x)
        orig_x = post_map.unmap_solution(presolved_x)
        mean_err, max_err = _compute_original_residuals(self.original_model, orig_x)
        self.stats.record_residual(max_err, 0.0)

        obj = self.original_model.evaluate_original_objective(orig_x)
        self.stats.incumbent_obj = obj
        self.stats.root_relaxed_obj = obj

        st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
        orig_y: np.ndarray | None = None
        orig_r: np.ndarray | None = None
        if not self.config.just_take_feasible and lp_res.dual_values is not None:
            presolved_pi = lp_res.dual_values
            if scaled and scaling is not None:
                presolved_pi = scaling.unscale_dual(presolved_pi)
            orig_y = np.zeros(self.original_model.num_rows, dtype=np.float64)
            sense_sign = -1.0 if self.original_model.maximize else 1.0
            if post_map.presolved_row_to_orig is not None:
                length = min(len(presolved_pi), len(post_map.presolved_row_to_orig))
                for pr in range(length):
                    orig_r_idx = int(post_map.presolved_row_to_orig[pr])
                    if 0 <= orig_r_idx < len(orig_y):
                        y_val = sense_sign * float(presolved_pi[pr])
                        orig_y[orig_r_idx] = 0.0 if y_val == 0.0 else y_val
            else:
                length = min(len(presolved_pi), len(orig_y))
                for i in range(length):
                    y_val = sense_sign * float(presolved_pi[i])
                    orig_y[i] = 0.0 if y_val == 0.0 else y_val
            orig_r = _compute_original_reduced_costs(self.original_model, orig_y)

        return LpOutcome(st, orig_x, orig_y, orig_r, total_iters, mean_err, max_err, scaled, self.stats)

    def _needs_fallback(self, outcome: LpOutcome) -> bool:
        if outcome.solution_values is None:
            return math.isinf(outcome.max_error)
        if not self.original_model.verify_feasibility(outcome.solution_values, self.config):
            return True
        return outcome.max_error > self.config.feas_check_tol * 10.0

    def _needs_dual_fallback(self, outcome: LpOutcome) -> bool:
        if self.config.just_take_feasible or outcome.status != SolutionType.OPTIMUM:
            return False
        if outcome.solution_values is None or outcome.dual_values is None or outcome.reduced_costs is None:
            return True
        return not _verify_original_dual(
            self.original_model, outcome.solution_values, outcome.dual_values, outcome.reduced_costs, self.config
        )
