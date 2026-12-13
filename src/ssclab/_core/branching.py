"""Branching strategy: SOS1/SOS2 dichotomy, semicontinuous, and reliability strong branching."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import numpy as np

from ssclab.config import SolverConfig, SolverStats
from ssclab.model import MipModel, SOS_TYPE_1, SosConstraint, VAR_CONTINUOUS
from ssclab._core._milp_kernels import (
    collect_and_score_frac_vars_fast,
    find_semicont_violation_fast,
)
from ssclab._core.dual_simplex import DualSimplexSolver, LpStatus
from ssclab._core.node_queue import PseudoCostTable


class BranchAction(Enum):
    BRANCH_INTEGER = 0
    BRANCH_SEMICONT = 1
    BRANCH_SOS = 2
    PRUNE_NODE = 3
    RESOLVE_TIGHTENED = 4


@dataclass(frozen=True)
class BranchDecision:
    action: BranchAction
    var_idx: int = -1
    var_val: float = 0.0
    down_bound: float = 0.0
    up_bound: float = 0.0
    down_estimate: float = 0.0
    up_estimate: float = 0.0
    prefer_up_first: bool = False
    sos_left_fix_zero: list[int] | None = None
    sos_right_fix_zero: list[int] | None = None

    @staticmethod
    def prune() -> BranchDecision:
        return BranchDecision(action=BranchAction.PRUNE_NODE)

    @staticmethod
    def resolve_tightened() -> BranchDecision:
        return BranchDecision(action=BranchAction.RESOLVE_TIGHTENED)

    @staticmethod
    def branch_int(
        var_idx: int,
        val: float,
        down_ub: float,
        up_lb: float,
        down_est: float,
        up_est: float,
        prefer_up: bool,
    ) -> BranchDecision:
        return BranchDecision(
            action=BranchAction.BRANCH_INTEGER,
            var_idx=var_idx,
            var_val=val,
            down_bound=down_ub,
            up_bound=up_lb,
            down_estimate=down_est,
            up_estimate=up_est,
            prefer_up_first=prefer_up,
        )

    @staticmethod
    def branch_semi(var_idx: int, val: float, up_lb: float) -> BranchDecision:
        return BranchDecision(
            action=BranchAction.BRANCH_SEMICONT,
            var_idx=var_idx,
            var_val=val,
            down_bound=0.0,
            up_bound=up_lb,
        )

    @staticmethod
    def branch_sos(left_zero: list[int], right_zero: list[int]) -> BranchDecision:
        return BranchDecision(
            action=BranchAction.BRANCH_SOS,
            sos_left_fix_zero=left_zero,
            sos_right_fix_zero=right_zero,
        )


def _check_sos_branch(
    sos: SosConstraint,
    x_lp: np.ndarray,
    node_lb: np.ndarray,
    node_ub: np.ndarray,
    config: SolverConfig,
) -> BranchDecision | None:
    idx = sos.var_indices
    k = len(idx)
    nz_count = 0
    first_nz = -1
    last_nz = -1
    sum_nz = 0.0
    weighted_pos = 0.0

    for i in range(k):
        v = int(idx[i])
        val = abs(float(x_lp[v]))
        if val > config.primal_tol:
            nz_count += 1
            if first_nz < 0:
                first_nz = i
            last_nz = i
            sum_nz += val
            weighted_pos += i * val

    if sos.sos_type == SOS_TYPE_1:
        if nz_count <= 1:
            return None
        split = int(math.floor(weighted_pos / max(1e-12, sum_nz)))
        if split < first_nz:
            split = first_nz
        if split >= last_nz:
            split = last_nz - 1

        left_zero = [
            int(idx[i])
            for i in range(split + 1, k)
            if abs(float(node_lb[int(idx[i])])) > 1e-12 or abs(float(node_ub[int(idx[i])])) > 1e-12
        ]
        right_zero = [
            int(idx[i])
            for i in range(0, split + 1)
            if abs(float(node_lb[int(idx[i])])) > 1e-12 or abs(float(node_ub[int(idx[i])])) > 1e-12
        ]
        if left_zero and right_zero:
            return BranchDecision.branch_sos(left_zero, right_zero)
    else:
        if nz_count <= 2 and (nz_count < 2 or (last_nz - first_nz) <= 1):
            return None
        split = int(round(weighted_pos / max(1e-12, sum_nz)))
        if split <= first_nz:
            split = first_nz + 1
        if split >= last_nz:
            split = last_nz - 1

        left_zero = [
            int(idx[i])
            for i in range(split + 1, k)
            if abs(float(node_lb[int(idx[i])])) > 1e-12 or abs(float(node_ub[int(idx[i])])) > 1e-12
        ]
        right_zero = [
            int(idx[i])
            for i in range(0, split)
            if abs(float(node_lb[int(idx[i])])) > 1e-12 or abs(float(node_ub[int(idx[i])])) > 1e-12
        ]
        if left_zero and right_zero:
            return BranchDecision.branch_sos(left_zero, right_zero)
    return None


def select_branch(
    model: MipModel,
    solver: DualSimplexSolver,
    pseudo_costs: PseudoCostTable,
    x_lp: np.ndarray,
    node_lb: np.ndarray,
    node_ub: np.ndarray,
    node_obj: float,
    global_cutoff: float,
    depth: int,
    config: SolverConfig,
    stats: SolverStats,
) -> BranchDecision | None:
    """Select branching entity (SOS -> Semicont -> Reliability Strong Branching on integers)."""
    # 1. SOS1/SOS2
    for sos in model.sos_constraints:
        dec = _check_sos_branch(sos, x_lp, node_lb, node_ub, config)
        if dec is not None:
            return dec

    # 2. Semicontinuous
    x_arr = np.ascontiguousarray(x_lp, dtype=np.float64)
    sc_j = find_semicont_violation_fast(
        x_arr, model.is_semicont_u8, model.semi_lower, model.num_vars, config.primal_tol
    )
    if sc_j >= 0:
        v = float(x_arr[sc_j])
        up_lb = float(model.semi_lower[sc_j])
        if model.var_type[sc_j] != VAR_CONTINUOUS:
            up_lb = math.ceil(up_lb - 1e-9)
        return BranchDecision.branch_semi(sc_j, v, up_lb)

    # 3. Fractional integer/binary variables (collected & scored in C nogil)
    g_dc = pseudo_costs._global_down_count
    g_uc = pseudo_costs._global_up_count
    g_d_avg = (pseudo_costs._global_down_sum / g_dc) if g_dc > 0 else 0.0
    g_u_avg = (pseudo_costs._global_up_sum / g_uc) if g_uc > 0 else 0.0

    frac_idx, frac_scores = collect_and_score_frac_vars_fast(
        x_arr,
        model.var_type,
        model.obj,
        pseudo_costs._down_sum,
        pseudo_costs._up_sum,
        pseudo_costs._down_count,
        pseudo_costs._up_count,
        g_d_avg,
        g_u_avg,
        g_dc > 0,
        g_uc > 0,
        model.num_vars,
        config.int_tol,
    )

    n_frac = len(frac_idx)
    if n_frac == 0:
        return None

    if n_frac == 1:
        j = int(frac_idx[0])
        v = float(x_arr[j])
        fl = math.floor(v)
        cl = math.ceil(v)
        f_down = v - fl
        d_est = node_obj + pseudo_costs.estimate_degradation(j, False, f_down)
        u_est = node_obj + pseudo_costs.estimate_degradation(j, True, 1.0 - f_down)
        return BranchDecision.branch_int(j, v, fl, cl, d_est, u_est, d_est > u_est)

    order = np.argsort(-frac_scores, kind="mergesort")
    frac_vars = [int(frac_idx[k]) for k in order]

    best_var = frac_vars[0]
    best_score = -1.0
    best_down_obj = node_obj
    best_up_obj = node_obj

    use_sb = (
        config.enable_strong_branching
        and model.num_vars >= 4
        and stats.lp_solves < config.max_simplexes // 2
    )
    max_sb_cands = config.strong_branch_candidates_root if depth <= 4 else config.strong_branch_candidates_tree
    sb_evaluated = 0
    non_improving = 0

    for j in frac_vars:
        v = float(x_lp[j])
        fl = math.floor(v)
        cl = math.ceil(v)
        f_down = v - fl
        f_up = 1.0 - f_down

        if use_sb and sb_evaluated < max_sb_cands and not pseudo_costs.is_reliable(j, config.reliability_threshold):
            sb_evaluated += 1
            stats.strong_branch_calls += 1

            down_res = solver.strong_branch_probe(j, float(node_lb[j]), fl, config.strong_branch_iter_limit)
            stats.strong_branch_iterations += down_res.iterations

            up_res = solver.strong_branch_probe(j, cl, float(node_ub[j]), config.strong_branch_iter_limit)
            stats.strong_branch_iterations += up_res.iterations

            down_fathomed = (down_res.status == LpStatus.INFEASIBLE) or (
                down_res.status == LpStatus.OPTIMAL and down_res.obj_val >= global_cutoff - 1e-9
            )
            up_fathomed = (up_res.status == LpStatus.INFEASIBLE) or (
                up_res.status == LpStatus.OPTIMAL and up_res.obj_val >= global_cutoff - 1e-9
            )

            if down_fathomed and up_fathomed:
                return BranchDecision.prune()
            if down_fathomed:
                node_lb[j] = max(float(node_lb[j]), cl)
                return BranchDecision.resolve_tightened()
            if up_fathomed:
                node_ub[j] = min(float(node_ub[j]), fl)
                return BranchDecision.resolve_tightened()

            deg_down = (
                max(0.0, down_res.obj_val - node_obj)
                if down_res.status == LpStatus.OPTIMAL
                else pseudo_costs.estimate_degradation(j, False, f_down)
            )
            deg_up = (
                max(0.0, up_res.obj_val - node_obj)
                if up_res.status == LpStatus.OPTIMAL
                else pseudo_costs.estimate_degradation(j, True, f_up)
            )

            if down_res.status == LpStatus.OPTIMAL:
                pseudo_costs.record(j, False, f_down, deg_down)
            if up_res.status == LpStatus.OPTIMAL:
                pseudo_costs.record(j, True, f_up, deg_up)

            score = max(deg_down, 1e-6) * max(deg_up, 1e-6)
            if score > best_score:
                best_score = score
                best_var = j
                best_down_obj = node_obj + deg_down
                best_up_obj = node_obj + deg_up
                non_improving = 0
            else:
                non_improving += 1
                if non_improving >= 4:
                    break
        else:
            score = pseudo_costs.score(j, f_down, abs(float(model.obj[j])))
            if score > best_score:
                best_score = score
                best_var = j
                best_down_obj = node_obj + pseudo_costs.estimate_degradation(j, False, f_down)
                best_up_obj = node_obj + pseudo_costs.estimate_degradation(j, True, f_up)

    v = float(x_lp[best_var])
    fl = math.floor(v)
    cl = math.ceil(v)
    return BranchDecision.branch_int(best_var, v, fl, cl, best_down_obj, best_up_obj, best_down_obj > best_up_obj)
