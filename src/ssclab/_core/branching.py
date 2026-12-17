"""Branching strategy: SOS1/SOS2 dichotomy, semicontinuous, and reliability strong branching."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import numpy as np

from ssclab.config import SolverConfig, SolverStats
from ssclab.model import MipModel, SOS_TYPE_1, SosConstraint, VAR_CONTINUOUS
from ssclab._core._milp_kernels import (
    find_semicont_violation_fast,
    select_branch_candidates_fast,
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
    def resolve_tightened(var_idx: int = -1, new_lb: float = 0.0, new_ub: float = 0.0) -> BranchDecision:
        return BranchDecision(
            action=BranchAction.RESOLVE_TIGHTENED,
            var_idx=var_idx,
            down_bound=new_lb,
            up_bound=new_ub,
        )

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


def _clamp_val(v: float, lo: float, hi: float) -> float:
    if not math.isinf(lo) and v < lo:
        return lo
    if not math.isinf(hi) and v > hi:
        return hi
    return v


def select_branch(
    model: MipModel,
    solver: DualSimplexSolver | None,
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
    x_arr = x_lp if (x_lp.dtype == np.float64 and x_lp.flags.c_contiguous) else np.ascontiguousarray(x_lp, dtype=np.float64)
    sc_j = find_semicont_violation_fast(
        x_arr, model.is_semicont_u8, model.semi_lower, model.num_vars, config.primal_tol
    )
    if sc_j >= 0:
        v = float(x_arr[sc_j])
        up_lb = float(model.semi_lower[sc_j])
        if model.var_type[sc_j] != VAR_CONTINUOUS:
            up_lb = math.ceil(up_lb - 1e-9)
        return BranchDecision.branch_semi(sc_j, v, up_lb)

    # 3. Fractional integer/binary variables (single-pass C nogil evaluation; zero sort/alloc on ~99% fast-path)
    nlb_arr = node_lb if (node_lb.dtype == np.float64 and node_lb.flags.c_contiguous) else np.ascontiguousarray(node_lb, dtype=np.float64)
    nub_arr = node_ub if (node_ub.dtype == np.float64 and node_ub.flags.c_contiguous) else np.ascontiguousarray(node_ub, dtype=np.float64)
    d_sum, u_sum, d_cnt, u_cnt, g_d_avg, g_u_avg, has_g_d, has_g_u = pseudo_costs.arrays_view()

    use_sb = (
        solver is not None
        and config.enable_strong_branching
        and model.num_vars >= 4
        and stats.lp_solves < config.max_simplexes // 2
    )

    (
        n_frac,
        best_var,
        best_d_deg,
        best_u_deg,
        need_sb,
        out_idx,
        out_scores,
        out_ddeg,
        out_udeg,
        out_rel,
    ) = select_branch_candidates_fast(
        x_arr,
        nlb_arr,
        nub_arr,
        model.var_type,
        model.obj,
        d_sum,
        u_sum,
        d_cnt,
        u_cnt,
        g_d_avg,
        g_u_avg,
        has_g_d,
        has_g_u,
        config.reliability_threshold,
        use_sb,
        model.num_vars,
        config.int_tol,
    )

    if n_frac == 0:
        return None

    if not need_sb:
        v = _clamp_val(float(x_arr[best_var]), float(node_lb[best_var]), float(node_ub[best_var]))
        fl = math.floor(v)
        cl = math.ceil(v)
        d_est = node_obj + best_d_deg
        u_est = node_obj + best_u_deg
        return BranchDecision.branch_int(best_var, v, fl, cl, d_est, u_est, d_est > u_est)

    best_var = int(out_idx[0])
    best_score = -1.0
    best_down_obj = node_obj + float(out_ddeg[0])
    best_up_obj = node_obj + float(out_udeg[0])

    max_sb_cands = config.strong_branch_candidates_root if depth <= 4 else config.strong_branch_candidates_tree
    sb_evaluated = 0
    non_improving = 0

    for k in range(n_frac):
        j = int(out_idx[k])
        if out_rel[k] == 0 and sb_evaluated < max_sb_cands:
            v = _clamp_val(float(x_arr[j]), float(node_lb[j]), float(node_ub[j]))
            fl = math.floor(v)
            cl = math.ceil(v)
            f_down = v - fl
            f_up = 1.0 - f_down

            assert solver is not None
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
                if cl > float(node_lb[j]) + 1e-9:
                    node_lb[j] = cl
                    return BranchDecision.resolve_tightened(j, cl, float(node_ub[j]))
            if up_fathomed:
                if fl < float(node_ub[j]) - 1e-9:
                    node_ub[j] = fl
                    return BranchDecision.resolve_tightened(j, float(node_lb[j]), fl)

            deg_down = (
                max(0.0, down_res.obj_val - node_obj)
                if down_res.status == LpStatus.OPTIMAL
                else float(out_ddeg[k])
            )
            deg_up = (
                max(0.0, up_res.obj_val - node_obj)
                if up_res.status == LpStatus.OPTIMAL
                else float(out_udeg[k])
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
            score = float(out_scores[k])
            if score > best_score:
                best_score = score
                best_var = j
                best_down_obj = node_obj + float(out_ddeg[k])
                best_up_obj = node_obj + float(out_udeg[k])
            if sb_evaluated >= max_sb_cands:
                # Remaining entries in out_scores are sorted descending, so no later entry can beat score
                break

    v = _clamp_val(float(x_arr[best_var]), float(node_lb[best_var]), float(node_ub[best_var]))
    fl = math.floor(v)
    cl = math.ceil(v)
    return BranchDecision.branch_int(best_var, v, fl, cl, best_down_obj, best_up_obj, best_down_obj > best_up_obj)
