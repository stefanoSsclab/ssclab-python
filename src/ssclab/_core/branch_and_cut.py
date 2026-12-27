"""Parallel Branch-and-Cut MILP solver engine."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import math
import threading
import time
import numpy as np

from ssclab.config import BasisSnapshot, SolverConfig, SolverStats
from ssclab.exceptions import SimplexException
from ssclab.model import MipModel, VAR_BINARY, VAR_CONTINUOUS
from ssclab.types import SolutionType, StrategyProfile
from ssclab._core.strategy import BayesianStrategySelector, extract_features
from ssclab._core._milp_kernels import (
    BoundDelta,
    NodePropagator,
    build_polish_bounds_fast,
    is_discrete_feasible_fast,
    materialize_bounds_fast,
)
from ssclab._core._native_bc import NativeBCTree
from ssclab._core.branching import BranchAction, BranchDecision, _check_sos_branch, select_branch
from ssclab._core.cut_manager import Cut, CutManager, CutType
from ssclab._core.dual_simplex import DualSimplexSolver, LpResult, LpStatus
from ssclab._core.heuristics import try_diving, try_feasibility_pump, try_partition_rounding, try_rins, try_rounding
from ssclab._core.lp_solver import LpSolver
from ssclab._core.node_queue import NodeQueue, PseudoCostTable, SearchNode
from ssclab._core.presolver import ConflictGraph, PostsolveMap, VubInfo, presolve


@dataclass
class SolveOutcome:
    status: SolutionType
    relaxed_values: np.ndarray | None
    incumbent_values: np.ndarray | None
    stats: SolverStats


def _build_tree_model_with_root_cuts(p_model: MipModel, root_cuts: list[Cut]) -> MipModel:
    if not root_cuts:
        return p_model
    old_m = p_model.num_rows
    new_m = old_m + len(root_cuts)
    r_cols = list(p_model.row_col_idx) + [c.cols for c in root_cuts]
    r_vals = list(p_model.row_val) + [c.vals for c in root_cuts]
    r_lhs = np.concatenate([p_model.row_lhs, np.full(len(root_cuts), -math.inf, dtype=np.float64)])
    r_rhs = np.concatenate([p_model.row_rhs, np.array([c.rhs for c in root_cuts], dtype=np.float64)])
    return MipModel(
        num_vars=p_model.num_vars,
        num_rows=new_m,
        maximize=p_model.maximize,
        obj=p_model.obj,
        obj_offset=p_model.obj_offset,
        lb=p_model.lb,
        ub=p_model.ub,
        var_type=p_model.var_type,
        is_semicont=p_model.is_semicont,
        semi_lower=p_model.semi_lower,
        semi_upper=p_model.semi_upper,
        var_names=p_model.var_names,
        row_col_idx=r_cols,
        row_val=r_vals,
        row_lhs=r_lhs,
        row_rhs=r_rhs,
        sos_constraints=p_model.sos_constraints,
    )


class BranchAndCutSolver:
    """Parallel Branch-and-Cut MILP solver engine."""

    def __init__(self, original_model: MipModel, config: SolverConfig) -> None:
        self.original_model = original_model
        self.config = config
        self.stats = SolverStats()

        self._incumbent_lock = threading.Lock()
        self._unresolved_lock = threading.Lock()
        self._rins_lock = threading.Lock()
        self._cutoff_recut_lock = threading.Lock()
        self._presolved_model_ref: MipModel | None = None
        self._tree_model: MipModel | None = None
        self._saved_root_lb: np.ndarray | None = None
        self._saved_root_ub: np.ndarray | None = None
        self._post_map: PostsolveMap | None = None
        self._conflict_graph: ConflictGraph | None = None
        self._vub_map: dict[int, VubInfo] = {}
        self._packing_orbitopes: list[list[list[int]]] = []
        self._pseudo_costs: PseudoCostTable | None = None
        self._queue: NodeQueue | None = None
        self._native_tree: NativeBCTree | None = None
        self._pure_integer_objective: bool = False
        self._single_obj_var: int = -1
        self._single_obj_coeff: float = 0.0
        self._incumbent_version: int = 0
        self._cutoff_recut_count: int = 0
        self._proved_optimal_by_cutoff_recut: bool = False
        self._prop_rows_limit: int = 0
        self._prop_csc: tuple[np.ndarray, np.ndarray] | None = None
        self._cg_csr: tuple[np.ndarray, np.ndarray] | None = None
        self._next_rins_node: int = 250

        self._relaxed_values: np.ndarray | None = None
        self._incumbent_values: np.ndarray | None = None
        self._incumbent_internal_obj: float = math.inf
        self._global_cutoff: float = math.inf
        self._min_unresolved_bound: float = math.inf
        self._hit_max_simplex: bool = False
        self._worker_error: bool = False

        self._polish_solver: DualSimplexSolver | None = None
        self._polish_base_snap: BasisSnapshot | None = None

    def solve(self) -> SolveOutcome:
        t0 = time.perf_counter_ns()
        try:
            return self._solve_internal()
        finally:
            self.stats.total_time_nanos = time.perf_counter_ns() - t0

    def _solve_internal(self) -> SolveOutcome:
        # 1. Solve root LP on original model for relaxed_solution and trivial integrality check
        # Cap the direct unpresolved attempt so a poorly conditioned unpresolved LP never stalls before presolve
        orig_direct_iter_cap = min(self.config.max_lp_iterations, max(25_000, 10 * self.original_model.num_rows))
        orig_solver = DualSimplexSolver(self.original_model, self.config)
        t_lp = time.perf_counter_ns()
        orig_root = orig_solver.solve_initial(orig_direct_iter_cap)
        self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
        self.stats.lp_solves += 1
        self.stats.simplex_iterations += orig_root.iterations

        if orig_root.status == LpStatus.INFEASIBLE:
            return SolveOutcome(SolutionType.VUOTUM, None, None, self.stats)
        if orig_root.status == LpStatus.UNBOUNDED:
            return SolveOutcome(SolutionType.ILLIMITATUM, None, None, self.stats)
        if orig_root.status == LpStatus.ITERATION_LIMIT and orig_direct_iter_cap == self.config.max_lp_iterations:
            return SolveOutcome(SolutionType.MAX_ITERATIUM, None, None, self.stats)
        if orig_root.status != LpStatus.OPTIMAL or orig_root.primal_values is None:
            orig_root = self._solve_model_lp_fallback(
                self.original_model, self.original_model.lb, self.original_model.ub, -math.inf
            )
            if orig_root.status == LpStatus.INFEASIBLE:
                return SolveOutcome(SolutionType.VUOTUM, None, None, self.stats)
            if orig_root.status == LpStatus.UNBOUNDED:
                return SolveOutcome(SolutionType.ILLIMITATUM, None, None, self.stats)
            if orig_root.status == LpStatus.ITERATION_LIMIT and orig_direct_iter_cap == self.config.max_lp_iterations:
                return SolveOutcome(SolutionType.MAX_ITERATIUM, None, None, self.stats)

        if orig_root.status == LpStatus.OPTIMAL and orig_root.primal_values is not None:
            self._relaxed_values = orig_root.primal_values.copy()
            self.stats.root_relaxed_obj = self.original_model.to_original_objective(orig_root.obj_val)
            self._polish_solver = orig_solver
            self._polish_base_snap = orig_root.basis

            # Verify feasibility BEFORE snapping
            if self.original_model.verify_feasibility(self._relaxed_values, self.config):
                polished = self._polish_fixed_integer_solution(self._relaxed_values)
                self._incumbent_values = polished if polished is not None else self._relaxed_values.copy()
                obj = self.original_model.evaluate_original_objective(self._incumbent_values)
                self._incumbent_internal_obj = self.original_model.to_internal_objective(obj)
                self.stats.incumbent_obj = obj
                self.stats.best_bound = obj
                st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
                return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)

        if self.stats.lp_solves >= self.config.max_simplexes:
            return SolveOutcome(SolutionType.MAX_NUM_SIMPLEX, self._relaxed_values, None, self.stats)

        # 2. Presolve
        pres = presolve(self.original_model, self.config, self.stats)
        if pres.infeasible:
            return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)

        assert pres.presolved_model is not None and pres.postsolve_map is not None
        p_model = pres.presolved_model
        self._presolved_model_ref = p_model
        self._post_map = pres.postsolve_map
        self._conflict_graph = pres.conflict_graph
        self._vub_map = pres.vub_map or {}
        self._packing_orbitopes = pres.packing_orbitopes or []
        self._pure_integer_objective = p_model.has_pure_integer_objective()
        self._single_obj_var = -1
        self._single_obj_coeff = 0.0
        nz_obj_cnt = 0
        last_nz = -1
        for j in range(p_model.num_vars):
            if abs(float(p_model.obj[j])) > 1e-12:
                nz_obj_cnt += 1
                last_nz = j
                if nz_obj_cnt > 1:
                    break
        if nz_obj_cnt == 1 and last_nz >= 0:
            self._single_obj_var = last_nz
            self._single_obj_coeff = float(p_model.obj[last_nz])

        if p_model.num_vars == 0:
            orig_sol = self._post_map.unmap_solution(np.empty(0, dtype=np.float64))
            self.original_model.snap_integers(orig_sol)
            if self.original_model.verify_feasibility(orig_sol, self.config):
                self._incumbent_values = orig_sol
                obj = self.original_model.evaluate_original_objective(orig_sol)
                self._incumbent_internal_obj = self.original_model.to_internal_objective(obj)
                self.stats.incumbent_obj = obj
                self.stats.best_bound = obj
                st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
                return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)
            return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)

        # 3. Solve presolved root LP
        root_solver = DualSimplexSolver(p_model, self.config)
        t_lp = time.perf_counter_ns()
        p_root = root_solver.solve_initial(self.config.max_lp_iterations)
        self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
        self.stats.lp_solves += 1
        self.stats.simplex_iterations += p_root.iterations
        self.stats.nodes_explored += 1

        if p_root.status == LpStatus.INFEASIBLE:
            return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)
        if p_root.status == LpStatus.UNBOUNDED:
            return SolveOutcome(SolutionType.ILLIMITATUM, self._relaxed_values, None, self.stats)
        if p_root.status != LpStatus.OPTIMAL or p_root.primal_values is None:
            p_root = self._solve_model_lp_fallback(p_model, p_model.lb, p_model.ub, -math.inf)
            if p_root.status == LpStatus.INFEASIBLE:
                return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)
            if p_root.status == LpStatus.UNBOUNDED:
                return SolveOutcome(SolutionType.ILLIMITATUM, self._relaxed_values, None, self.stats)
            if p_root.status == LpStatus.ITERATION_LIMIT:
                return SolveOutcome(SolutionType.MAX_ITERATIUM, self._relaxed_values, None, self.stats)
            if p_root.status != LpStatus.OPTIMAL or p_root.primal_values is None:
                raise SimplexException("Unrecoverable numerical error in presolved root LP relaxation")

        root_lb = p_model.copy_lb()
        root_ub = p_model.copy_ub()

        # 3b. Extract structural + Root-LP features and resolve strategy profile BEFORE Root Cut Loop
        extracted_features: np.ndarray | None = None
        if self.config.extract_features or self.config.strategy_profile == StrategyProfile.AUTO:
            extracted_features = extract_features(
                self.original_model,
                p_model,
                self._conflict_graph,
                self._vub_map,
                p_root,
                self.config,
            )
            self.stats.model_features = extracted_features

        if self.config.strategy_profile == StrategyProfile.AUTO:
            sel = BayesianStrategySelector.select(extracted_features)
            resolved_profile = sel.profile
        else:
            resolved_profile = (
                self.config.strategy_profile
                if self.config.strategy_profile is not None
                else StrategyProfile.BALANCED
            )

        self.config.apply_profile(resolved_profile)
        self.stats.resolved_profile = resolved_profile
        self.stats.dynamic_adaptation_enabled = bool(self.config.enable_dynamic_adaptation)
        self._next_rins_node = max(1, int(self.config.rins_first_node))
        self._queue = NodeQueue(self.config.just_take_feasible)

        if self.config.enable_heuristics:
            r_cand = try_rounding(
                p_model, self.original_model, self._post_map, p_root.primal_values, root_lb, root_ub, self.config
            )
            if r_cand is not None:
                self._try_update_incumbent(r_cand, from_heuristic=True)
                if self.config.just_take_feasible and self._incumbent_values is not None:
                    return SolveOutcome(SolutionType.FEASIBLE, self._relaxed_values, self._incumbent_values, self.stats)

        p_snap_orig = self._post_map.unmap_solution(p_root.primal_values)
        if self.original_model.verify_feasibility(p_snap_orig, self.config) and self._try_update_incumbent(
            p_snap_orig, from_heuristic=False
        ):
            if p_root.obj_val >= self._global_cutoff - 1e-9:
                self.stats.best_bound = self.original_model.to_original_objective(p_root.obj_val)
                st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
                return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)

        # 4. Root Cut Loop (profile-scaled soft cap; dynamically extended up to max_hard_root_cuts for sparse cuts)
        root_cuts: list[Cut] = []
        base_soft = min(120, max(40, p_model.num_rows // 2))
        soft_root_cut_cap = max(20, int(round(base_soft * float(self.config.root_cut_soft_cap_scale))))
        hard_root_cut_cap = min(int(self.config.max_hard_root_cuts), max(soft_root_cut_cap, (p_model.num_rows * 3) // 2))
        ext_root_cut_cap = (
            min(1500, max(hard_root_cut_cap, p_model.num_rows * 2))
            if self.config.enable_dynamic_adaptation
            else hard_root_cut_cap
        )
        if self.config.enable_cuts and p_root.basis is not None and p_model.num_rows > 0 and p_model.has_integer_or_binary_vars():
            root_cut_mgr = CutManager(p_model, self.config, self._conflict_graph, self._vub_map, self.stats, self._packing_orbitopes)
            prev_obj = p_root.obj_val
            stall_count = 0
            last_round_strong = False
            last_round_very_strong = False

            max_root_rounds = (
                max(int(self.config.max_cut_rounds_root), 50)
                if self.config.enable_dynamic_adaptation
                else int(self.config.max_cut_rounds_root)
            )
            for _round in range(max_root_rounds):
                past_profile_rounds = _round >= self.config.max_cut_rounds_root
                cur_hard_cap = ext_root_cut_cap if last_round_very_strong else hard_root_cut_cap
                if (
                    p_root.obj_val >= self._global_cutoff - 1e-9
                    or self.stats.lp_solves >= self.config.max_simplexes
                    or len(root_cuts) >= cur_hard_cap
                    or (len(root_cuts) >= soft_root_cut_cap and not last_round_strong)
                    or (past_profile_rounds and not last_round_strong)
                ):
                    break
                new_cuts = root_cut_mgr.separate(root_solver, p_root.primal_values, root_lb, root_ub, True)
                if (len(root_cuts) >= soft_root_cut_cap or past_profile_rounds) and new_cuts:
                    # Beyond soft cap or profile round cap, only keep sparse cuts (<= 32 nnz) to keep child LP factorizations fast
                    new_cuts = [c for c in new_cuts if len(c.cols) <= 32]
                if not new_cuts:
                    break
                active_cap = cur_hard_cap if (len(root_cuts) < soft_root_cut_cap or last_round_strong) else soft_root_cut_cap
                remaining_cap = active_cap - len(root_cuts)
                if len(new_cuts) > remaining_cap:
                    new_cuts = new_cuts[:remaining_cap]

                t_lp = time.perf_counter_ns()
                next_res = root_solver.add_cuts_and_reoptimize(new_cuts, self.config.max_lp_iterations)
                self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
                self.stats.lp_solves += 1
                self.stats.simplex_iterations += next_res.iterations

                if next_res.status == LpStatus.INFEASIBLE:
                    if self._incumbent_values is not None:
                        self.stats.best_bound = self.stats.incumbent_obj
                        return SolveOutcome(SolutionType.OPTIMUM, self._relaxed_values, self._incumbent_values, self.stats)
                    return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)
                if next_res.status != LpStatus.OPTIMAL or next_res.primal_values is None:
                    # Roll back failed cuts so root_solver stays synchronized with root_cuts
                    root_solver.truncate_cuts(p_model.num_rows + len(root_cuts))
                    if next_res.status == LpStatus.NUMERICAL_ERROR and len(new_cuts) > 1:
                        clean_sparse = [c for c in new_cuts if len(c.cols) <= 20 and c.cut_type != CutType.GMI]
                        if clean_sparse and len(clean_sparse) < len(new_cuts):
                            t_lp = time.perf_counter_ns()
                            retry_res = root_solver.add_cuts_and_reoptimize(clean_sparse, self.config.max_lp_iterations)
                            self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
                            self.stats.lp_solves += 1
                            self.stats.simplex_iterations += retry_res.iterations
                            if retry_res.status == LpStatus.OPTIMAL and retry_res.primal_values is not None:
                                new_cuts = clean_sparse
                                next_res = retry_res
                            else:
                                root_solver.truncate_cuts(p_model.num_rows + len(root_cuts))
                                break
                        else:
                            break
                    else:
                        break
                p_root = next_res
                root_cuts.extend(new_cuts)

                if self.config.enable_heuristics:
                    r_cand = try_rounding(
                        p_model, self.original_model, self._post_map, p_root.primal_values, root_lb, root_ub, self.config
                    )
                    if r_cand is not None:
                        self._try_update_incumbent(r_cand, from_heuristic=True)
                        if self.config.just_take_feasible and self._incumbent_values is not None:
                            return SolveOutcome(
                                SolutionType.FEASIBLE, self._relaxed_values, self._incumbent_values, self.stats
                            )

                delta = p_root.obj_val - prev_obj
                last_round_strong = delta >= 1e-4 * (1.0 + abs(prev_obj))
                last_round_very_strong = delta >= 1e-3 * (1.0 + abs(prev_obj))
                if len(root_cuts) >= soft_root_cut_cap and not last_round_strong:
                    break
                if delta < 1e-6 * (1.0 + abs(prev_obj)):
                    stall_count += 1
                    if stall_count >= 2:
                        break
                else:
                    stall_count = 0
                prev_obj = p_root.obj_val

        self.stats.root_after_cuts_obj = self.original_model.to_original_objective(p_root.obj_val)

        post_cut_orig = self._post_map.unmap_solution(p_root.primal_values)
        if self.original_model.verify_feasibility(post_cut_orig, self.config):
            self._try_update_incumbent(post_cut_orig, from_heuristic=False)

        # Root partition rounding, diving & feasibility pump
        if self.config.enable_heuristics and p_root.obj_val < self._global_cutoff - 1e-9:
            part_cand = try_partition_rounding(
                root_solver,
                p_model,
                self.original_model,
                self._post_map,
                p_root.primal_values,
                root_lb,
                root_ub,
                p_root.basis,
                self.config,
                self.stats,
            )
            if part_cand is not None:
                self._try_update_incumbent(part_cand, from_heuristic=True)
                if self.config.just_take_feasible and self._incumbent_values is not None:
                    return SolveOutcome(SolutionType.FEASIBLE, self._relaxed_values, self._incumbent_values, self.stats)

            dive_cand = try_diving(
                root_solver,
                p_model,
                self.original_model,
                self._post_map,
                p_root.primal_values,
                root_lb,
                root_ub,
                p_root.basis,
                self.config,
                self.stats,
            )
            if dive_cand is not None:
                self._try_update_incumbent(dive_cand, from_heuristic=True)
                if self.config.just_take_feasible and self._incumbent_values is not None:
                    return SolveOutcome(SolutionType.FEASIBLE, self._relaxed_values, self._incumbent_values, self.stats)

            if self._incumbent_values is None:
                fp_cand = try_feasibility_pump(
                    p_model, self.original_model, self._post_map, p_root.primal_values, self.config
                )
                if fp_cand is not None:
                    self._try_update_incumbent(fp_cand, from_heuristic=True)
                    if self.config.just_take_feasible and self._incumbent_values is not None:
                        return SolveOutcome(
                            SolutionType.FEASIBLE, self._relaxed_values, self._incumbent_values, self.stats
                        )

        # Post-incumbent objective-cutoff re-cut + re-dive pass for single-variable objective models
        if self._incumbent_values is not None and self._single_obj_var >= 0 and p_root.obj_val < self._global_cutoff - 1e-9:
            post_cut_mgr = (
                CutManager(p_model, self.config, self._conflict_graph, self._vub_map, self.stats, self._packing_orbitopes)
                if (self.config.enable_cuts and p_model.num_rows > 0 and p_model.has_integer_or_binary_vars())
                else None
            )
            for _outer in range(3):
                if not self._apply_objective_cutoff_to_bounds(p_model, root_lb, root_ub):
                    break
                if root_lb[self._single_obj_var] > root_ub[self._single_obj_var] + self.config.primal_tol:
                    self.stats.best_bound = self.stats.incumbent_obj
                    return SolveOutcome(SolutionType.OPTIMUM, self._relaxed_values, self._incumbent_values, self.stats)
                t_lp = time.perf_counter_ns()
                tight_res = root_solver.warm_start_solve(
                    p_root.basis, root_lb, root_ub, self.config.max_lp_iterations, False
                )
                self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
                self.stats.lp_solves += 1
                self.stats.simplex_iterations += tight_res.iterations
                if tight_res.status == LpStatus.INFEASIBLE:
                    self.stats.best_bound = self.stats.incumbent_obj
                    return SolveOutcome(SolutionType.OPTIMUM, self._relaxed_values, self._incumbent_values, self.stats)
                if tight_res.status != LpStatus.OPTIMAL or tight_res.primal_values is None:
                    break
                p_root = tight_res
                if p_root.obj_val >= self._global_cutoff - 1e-9:
                    self.stats.best_bound = self.stats.incumbent_obj
                    return SolveOutcome(SolutionType.OPTIMUM, self._relaxed_values, self._incumbent_values, self.stats)
                if post_cut_mgr is not None:
                    for _cr in range(6):
                        if len(root_cuts) >= hard_root_cut_cap:
                            break
                        new_cuts = post_cut_mgr.separate(root_solver, p_root.primal_values, root_lb, root_ub, True)
                        if not new_cuts:
                            break
                        rem = hard_root_cut_cap - len(root_cuts)
                        if len(new_cuts) > rem:
                            new_cuts = new_cuts[:rem]
                        t_lp = time.perf_counter_ns()
                        next_res = root_solver.add_cuts_and_reoptimize(new_cuts, self.config.max_lp_iterations)
                        self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
                        self.stats.lp_solves += 1
                        self.stats.simplex_iterations += next_res.iterations
                        if next_res.status == LpStatus.INFEASIBLE:
                            self.stats.best_bound = self.stats.incumbent_obj
                            return SolveOutcome(
                                SolutionType.OPTIMUM, self._relaxed_values, self._incumbent_values, self.stats
                            )
                        if next_res.status != LpStatus.OPTIMAL or next_res.primal_values is None:
                            root_solver.truncate_cuts(p_model.num_rows + len(root_cuts))
                            break
                        p_root = next_res
                        root_cuts.extend(new_cuts)
                        if p_root.obj_val >= self._global_cutoff - 1e-9:
                            self.stats.best_bound = self.stats.incumbent_obj
                            return SolveOutcome(
                                SolutionType.OPTIMUM, self._relaxed_values, self._incumbent_values, self.stats
                            )
                if self.config.enable_heuristics:
                    ver_before = self._incumbent_version
                    p_cand = try_partition_rounding(
                        root_solver,
                        p_model,
                        self.original_model,
                        self._post_map,
                        p_root.primal_values,
                        root_lb,
                        root_ub,
                        p_root.basis,
                        self.config,
                        self.stats,
                    )
                    if p_cand is not None:
                        self._try_update_incumbent(p_cand, from_heuristic=True)
                    d_cand = try_diving(
                        root_solver,
                        p_model,
                        self.original_model,
                        self._post_map,
                        p_root.primal_values,
                        root_lb,
                        root_ub,
                        p_root.basis,
                        self.config,
                        self.stats,
                    )
                    if d_cand is not None:
                        self._try_update_incumbent(d_cand, from_heuristic=True)
                    if self._incumbent_version == ver_before:
                        break
                else:
                    break
            self.stats.root_after_cuts_obj = self.original_model.to_original_objective(p_root.obj_val)

        if p_root.obj_val >= self._global_cutoff - 1e-9:
            self.stats.best_bound = self.stats.incumbent_obj
            st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
            return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)

        if self.stats.lp_solves >= self.config.max_simplexes:
            return SolveOutcome(SolutionType.MAX_NUM_SIMPLEX, self._relaxed_values, self._incumbent_values, self.stats)

        # 5. Purge inactive root cuts (preserving 100% of post-cut root bound) and build tree_model
        active_root_cuts = root_cuts
        if len(root_cuts) > 30 and p_root.primal_values is not None:
            x_final = p_root.primal_values
            kept: list[Cut] = []
            for c in root_cuts:
                lhs_c = float(np.dot(c.vals, x_final[c.cols])) if len(c.cols) > 0 else 0.0
                slack_c = c.rhs - lhs_c
                tol_keep = (
                    1e-4 * (1.0 + abs(c.rhs))
                    if len(root_cuts) > 250
                    else (0.05 if len(c.cols) <= 12 else 1e-3) * (1.0 + abs(c.rhs))
                )
                if slack_c <= tol_keep:
                    kept.append(c)
            active_root_cuts = kept

        self._tree_model = _build_tree_model_with_root_cuts(p_model, active_root_cuts)
        self._saved_root_lb = root_lb.copy()
        self._saved_root_ub = root_ub.copy()
        self._prop_rows_limit = p_model.num_rows
        self._tree_model.get_locks()
        self._tree_model.get_csr_arrays()
        self._prop_csc = self._tree_model.get_propagation_csc(self._prop_rows_limit, 64)
        self._cg_csr = (
            self._conflict_graph.to_csr_arrays()
            if self._conflict_graph is not None
            else (np.zeros(1, dtype=np.int32), np.empty(0, dtype=np.int32))
        )
        self._pseudo_costs = PseudoCostTable(self._tree_model.num_vars)

        root_snap = (
            p_root.basis
            if (not active_root_cuts or (p_root.basis is not None and p_root.basis.num_rows == self._tree_model.num_rows))
            else None
        )

        # 5b. Root Binary Probing: discover global fixings, common bound tightenings, and indirect conflicts
        probe_changes = 0
        if self.config.enable_root_probing and self._tree_model.num_vars > 0 and self._prop_rows_limit > 0:
            probe_changes = self._run_root_binary_probing(p_root.primal_values, root_lb, root_ub)
            if probe_changes < 0:
                if self._incumbent_values is not None:
                    self.stats.best_bound = self.stats.incumbent_obj
                    st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
                    return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)
                return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)
            if self._conflict_graph is not None:
                self._cg_csr = self._conflict_graph.to_csr_arrays()
            if probe_changes > 0:
                self._tree_model.lb[:] = root_lb
                self._tree_model.ub[:] = root_ub

        tree_root_solver = DualSimplexSolver(self._tree_model, self.config)
        if probe_changes > 0 or len(active_root_cuts) < len(root_cuts):
            t_lp = time.perf_counter_ns()
            re_root = tree_root_solver.warm_start_solve(
                root_snap, root_lb, root_ub, self.config.max_lp_iterations, False
            )
            self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
            self.stats.lp_solves += 1
            self.stats.simplex_iterations += re_root.iterations
            if re_root.status == LpStatus.INFEASIBLE:
                if self._incumbent_values is not None:
                    self.stats.best_bound = self.stats.incumbent_obj
                    st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
                    return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)
                return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)
            if re_root.status == LpStatus.OPTIMAL and re_root.primal_values is not None:
                p_root = re_root
                root_snap = re_root.basis
                if p_root.obj_val >= self._global_cutoff - 1e-9:
                    self.stats.best_bound = self.stats.incumbent_obj
                    st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
                    return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)
                re_orig = self._post_map.unmap_solution(p_root.primal_values)
                if self.original_model.verify_feasibility(re_orig, self.config) and self._try_update_incumbent(
                    re_orig, from_heuristic=False
                ):
                    if p_root.obj_val >= self._global_cutoff - 1e-9:
                        self.stats.best_bound = self.stats.incumbent_obj
                        st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
                        return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)
        elif root_snap is not None:
            tree_root_solver.warm_start_solve(root_snap, root_lb, root_ub, self.config.max_lp_iterations, False)

        root_dec = select_branch(
            self._tree_model,
            tree_root_solver if root_snap is not None else None,
            self._pseudo_costs,
            p_root.primal_values,
            root_lb,
            root_ub,
            p_root.obj_val,
            self._global_cutoff,
            0,
            self.config,
            self.stats,
        )

        if root_dec is None:
            orig = self._post_map.unmap_solution(p_root.primal_values)
            if self.original_model.verify_feasibility(orig, self.config) and self._try_update_incumbent(
                orig, from_heuristic=False
            ):
                self.stats.best_bound = self.stats.incumbent_obj
                st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
                return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)
            return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)

        if root_dec.action == BranchAction.PRUNE_NODE:
            if self._incumbent_values is not None:
                self.stats.best_bound = self.stats.incumbent_obj
                return SolveOutcome(SolutionType.OPTIMUM, self._relaxed_values, self._incumbent_values, self.stats)
            return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)

        native_tree = NativeBCTree(
            self._tree_model,
            self.original_model,
            self._post_map,
            self.config,
            self._single_obj_var,
            self._single_obj_coeff,
            self._pure_integer_objective,
        )
        self._native_tree = native_tree
        native_tree.init_pseudo_costs(self._pseudo_costs)
        native_tree.init_stats(self.stats)
        if self._incumbent_values is not None:
            native_tree.update_cutoff(self._global_cutoff, self._incumbent_internal_obj)

        if root_dec.action == BranchAction.RESOLVE_TIGHTENED:
            deltas = (
                [(root_dec.var_idx, root_dec.down_bound, root_dec.up_bound)]
                if root_dec.var_idx >= 0
                else []
            )
            native_tree.push_initial_node(deltas, root_snap, p_root.obj_val, p_root.obj_val, 0, -1, False, 0.0)
        else:
            self._push_root_decision_native(native_tree, root_dec, root_lb, root_ub, root_snap, p_root.obj_val)

        # 6. Branch-and-Cut search in native C++17 nogil engine (single-threaded or parallel worker pool)
        if self.config.num_threads <= 1:
            self._run_native_worker()
        else:
            workers = min(self.config.num_threads, 64)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(self._worker_entry) for _ in range(workers)]
                for fut in futures:
                    fut.result()

        native_tree.sync_stats_to(self.stats)
        self._hit_max_simplex = native_tree.hit_max_simplex()
        native_unres = native_tree.get_min_unresolved_bound()
        if native_unres < self._min_unresolved_bound:
            self._min_unresolved_bound = native_unres

        if self._proved_optimal_by_cutoff_recut and self._incumbent_values is not None:
            self.stats.best_bound = self.stats.incumbent_obj
            st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
            return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)
        if self._hit_max_simplex:
            return SolveOutcome(SolutionType.MAX_NUM_SIMPLEX, self._relaxed_values, self._incumbent_values, self.stats)
        unresolved_bnd = self._min_unresolved_bound
        if unresolved_bnd < math.inf:
            pruned_by_incumbent = (self._incumbent_values is not None) and (
                unresolved_bnd >= self._global_cutoff - 1e-9
            )
            if not pruned_by_incumbent:
                if self.config.just_take_feasible and self._incumbent_values is not None:
                    return SolveOutcome(
                        SolutionType.FEASIBLE, self._relaxed_values, self._incumbent_values, self.stats
                    )
                raise SimplexException(
                    f"Unrecoverable numerical error in Branch-and-Cut LP relaxation "
                    f"(unresolved_bound={unresolved_bnd}, cutoff={self._global_cutoff})"
                )
        if self._incumbent_values is not None:
            self.stats.best_bound = self.stats.incumbent_obj
            st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
            return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)
        return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)

    def _push_root_decision_native(
        self,
        native_tree: NativeBCTree,
        dec: BranchDecision,
        lb: np.ndarray,
        ub: np.ndarray,
        snap: BasisSnapshot | None,
        parent_obj: float,
    ) -> None:
        if dec.action == BranchAction.BRANCH_INTEGER:
            j = dec.var_idx
            v = dec.var_val
            f_down = v - dec.down_bound
            f_up = dec.up_bound - v
            c1_args = (
                ([(j, float(lb[j]), dec.down_bound)], snap, parent_obj, dec.down_estimate, 1, j, False, f_down)
                if lb[j] <= dec.down_bound + self.config.primal_tol
                else None
            )
            c2_args = (
                ([(j, dec.up_bound, float(ub[j]))], snap, parent_obj, dec.up_estimate, 1, j, True, f_up)
                if ub[j] >= dec.up_bound - self.config.primal_tol
                else None
            )
            first, second = (c2_args, c1_args) if dec.prefer_up_first else (c1_args, c2_args)
            if first is not None:
                native_tree.push_initial_node(*first)
            if second is not None:
                native_tree.push_initial_node(*second)
            return

        if dec.action == BranchAction.BRANCH_SEMICONT:
            j = dec.var_idx
            if lb[j] <= self.config.primal_tol and ub[j] >= -self.config.primal_tol:
                native_tree.push_initial_node([(j, 0.0, 0.0)], snap, parent_obj, parent_obj, 1, -1, False, 0.0)
            if ub[j] >= dec.up_bound - self.config.primal_tol:
                native_tree.push_initial_node(
                    [(j, max(float(lb[j]), dec.up_bound), float(ub[j]))],
                    snap,
                    parent_obj,
                    parent_obj,
                    1,
                    -1,
                    False,
                    0.0,
                )
            return

        if dec.action == BranchAction.BRANCH_SOS:
            if dec.sos_left_fix_zero is not None:
                deltas: list[tuple[int, float, float]] = []
                ok = True
                for idx in dec.sos_left_fix_zero:
                    if lb[idx] > self.config.primal_tol or ub[idx] < -self.config.primal_tol:
                        ok = False
                        break
                    deltas.append((int(idx), 0.0, 0.0))
                if ok:
                    native_tree.push_initial_node(deltas, snap, parent_obj, parent_obj, 1, -1, False, 0.0)
            if dec.sos_right_fix_zero is not None:
                deltas = []
                ok = True
                for idx in dec.sos_right_fix_zero:
                    if lb[idx] > self.config.primal_tol or ub[idx] < -self.config.primal_tol:
                        ok = False
                        break
                    deltas.append((int(idx), 0.0, 0.0))
                if ok:
                    native_tree.push_initial_node(deltas, snap, parent_obj, parent_obj, 1, -1, False, 0.0)

    def _run_native_worker(self) -> None:
        assert self._tree_model is not None and self._native_tree is not None
        solver = DualSimplexSolver(self._tree_model, self.config)
        propagator = self._make_propagator()
        cut_mgr = (
            CutManager(self._tree_model, self.config, self._conflict_graph, self._vub_map, self.stats, self._packing_orbitopes)
            if (self.config.enable_cuts and self._tree_model.num_rows > 0 and self._tree_model.has_integer_or_binary_vars())
            else None
        )
        cb_handler = _NativeWorkerCallbacks(self)
        self._native_tree.run_worker(solver, propagator, cut_mgr, cb_handler)

    def _worker_entry(self) -> None:
        assert self._native_tree is not None
        try:
            self._run_native_worker()
        except MemoryError:
            self._worker_error = True
            self._native_tree.clear_on_abort()
            raise
        except Exception:
            self._worker_error = True
            self._native_tree.request_stop()
            raise

    def _make_propagator(self) -> NodePropagator | None:
        if self._tree_model is None or self._prop_csc is None or self._cg_csr is None:
            return None
        if self._tree_model.num_vars <= 0 or self._prop_rows_limit <= 0:
            return None
        row_ptr, col_idx, vals = self._tree_model.get_csr_arrays()
        csc_ptr, csc_rows = self._prop_csc
        cg_ptr, cg_adj = self._cg_csr
        return NodePropagator(
            self._tree_model.num_vars,
            self._tree_model.num_rows,
            self._prop_rows_limit,
            self._tree_model.var_type,
            self._tree_model.is_semicont_u8,
            row_ptr,
            col_idx,
            vals,
            self._tree_model.row_lhs,
            self._tree_model.row_rhs,
            csc_ptr,
            csc_rows,
            cg_ptr,
            cg_adj,
        )

    def _run_root_binary_probing(
        self, x_root: np.ndarray, root_lb: np.ndarray, root_ub: np.ndarray
    ) -> int:
        """Probe up to 80 unfixed binary variables at the root via C nogil NodePropagator.
        Returns -1 on global infeasibility, or the number of global bound tightenings found.
        """
        assert self._tree_model is not None and self._prop_csc is not None
        prop = self._make_propagator()
        if prop is None:
            return 0
        n = self._tree_model.num_vars
        vtype = self._tree_model.var_type
        semi = self._tree_model.is_semicont
        csc_ptr = self._prop_csc[0]

        # Rank unfixed binary candidates: fractional variables closest to 0.5 first, then highest constraint degree
        cands: list[tuple[int, float, int]] = []
        for j in range(n):
            if vtype[j] != VAR_BINARY or semi[j]:
                continue
            if root_ub[j] - root_lb[j] <= 0.5 or root_lb[j] < -1e-9 or root_ub[j] > 1.0 + 1e-9:
                continue
            deg = int(csc_ptr[j + 1] - csc_ptr[j])
            if deg == 0:
                continue
            xv = float(x_root[j])
            if 0.02 < xv < 0.98:
                cands.append((0, abs(xv - 0.5), j))
            else:
                cands.append((1, -float(deg), j))

        if not cands:
            return 0
        cands.sort()
        max_probes = min(80, len(cands))
        lb0 = np.empty(n, dtype=np.float64)
        ub0 = np.empty(n, dtype=np.float64)
        lb1 = np.empty(n, dtype=np.float64)
        ub1 = np.empty(n, dtype=np.float64)
        bin_mask = (vtype == VAR_BINARY) & (~semi)
        non_semi_mask = ~semi
        changes = 0

        for idx in range(max_probes):
            j = cands[idx][2]
            if root_ub[j] - root_lb[j] <= 0.5:
                continue

            np.copyto(lb0, root_lb)
            np.copyto(ub0, root_ub)
            ub0[j] = 0.0
            ok0, _ = prop.propagate_single(j, lb0, ub0, None)

            np.copyto(lb1, root_lb)
            np.copyto(ub1, root_ub)
            lb1[j] = 1.0
            ok1, _ = prop.propagate_single(j, lb1, ub1, None)

            if not ok0 and not ok1:
                return -1
            if not ok0:
                root_lb[j] = 1.0
                changes += 1
                ok_g, _ = prop.propagate_single(j, root_lb, root_ub, None)
                if not ok_g:
                    return -1
                continue
            if not ok1:
                root_ub[j] = 0.0
                changes += 1
                ok_g, _ = prop.propagate_single(j, root_lb, root_ub, None)
                if not ok_g:
                    return -1
                continue

            # Both branches survived: extract common bound tightenings (vectorized in C/NumPy)
            common_lb = np.minimum(lb0, lb1)
            tight_lb = np.flatnonzero((common_lb > root_lb + 1e-6) & non_semi_mask)
            for k_np in tight_lb:
                k = int(k_np)
                if k != j:
                    val = float(common_lb[k])
                    if vtype[k] != VAR_CONTINUOUS:
                        val = math.ceil(val - 1e-6)
                    if val > root_ub[k] + 1e-5:
                        return -1
                    if val > root_lb[k] + 1e-6:
                        root_lb[k] = min(val, float(root_ub[k]))
                        changes += 1

            common_ub = np.maximum(ub0, ub1)
            tight_ub = np.flatnonzero((common_ub < root_ub - 1e-6) & non_semi_mask)
            for k_np in tight_ub:
                k = int(k_np)
                if k != j:
                    val = float(common_ub[k])
                    if vtype[k] != VAR_CONTINUOUS:
                        val = math.floor(val + 1e-6)
                    if val < root_lb[k] - 1e-5:
                        return -1
                    if val < root_ub[k] - 1e-6:
                        root_ub[k] = max(val, float(root_lb[k]))
                        changes += 1

            # Extract indirect binary conflict edges into ConflictGraph
            if self._conflict_graph is not None:
                unfixed_bin = bin_mask & ((root_ub - root_lb) > 0.5)
                # x_j = 0 implies x_k = 0 => conflict(2*j+1, 2*k)
                for k_np in np.flatnonzero(unfixed_bin & (ub0 <= 1e-6)):
                    k = int(k_np)
                    if k != j:
                        self._conflict_graph.add_conflict(2 * j + 1, 2 * k)
                # x_j = 0 implies x_k = 1 => conflict(2*j+1, 2*k+1)
                for k_np in np.flatnonzero(unfixed_bin & (lb0 >= 1.0 - 1e-6)):
                    k = int(k_np)
                    if k != j:
                        self._conflict_graph.add_conflict(2 * j + 1, 2 * k + 1)
                # x_j = 1 implies x_k = 0 => conflict(2*j, 2*k)
                for k_np in np.flatnonzero(unfixed_bin & (ub1 <= 1e-6)):
                    k = int(k_np)
                    if k != j:
                        self._conflict_graph.add_conflict(2 * j, 2 * k)
                # x_j = 1 implies x_k = 1 => conflict(2*j, 2*k+1)
                for k_np in np.flatnonzero(unfixed_bin & (lb1 >= 1.0 - 1e-6)):
                    k = int(k_np)
                    if k != j:
                        self._conflict_graph.add_conflict(2 * j, 2 * k + 1)

        return changes

    def _run_worker_loop(self) -> None:
        assert (
            self._tree_model is not None
            and self._queue is not None
            and self._pseudo_costs is not None
            and self._post_map is not None
        )
        n = self._tree_model.num_vars
        solver = DualSimplexSolver(self._tree_model, self.config)
        propagator = self._make_propagator()
        cut_mgr = (
            CutManager(self._tree_model, self.config, self._conflict_graph, self._vub_map, self.stats, self._packing_orbitopes)
            if (self.config.enable_cuts and self._tree_model.num_rows > 0 and self._tree_model.has_integer_or_binary_vars())
            else None
        )
        base_tree_rows = solver.base_num_rows
        work_lb = np.empty(n, dtype=np.float64)
        work_ub = np.empty(n, dtype=np.float64)
        local_dfs_stack: deque[SearchNode] = deque()
        local_nodes = 0

        while not self._queue.is_stop_requested:
            current = self._queue.pop_or_wait()
            if current is None:
                break
            try:
                plunge_depth = 0
                hot_lu_available = False

                while (current is not None or local_dfs_stack) and not self._queue.is_stop_requested:
                    if current is None:
                        current = local_dfs_stack.pop()
                        hot_lu_available = False

                    if self.stats.lp_solves >= self.config.max_simplexes:
                        self._hit_max_simplex = True
                        self._queue.request_stop()
                        local_dfs_stack.clear()
                        break
                    if current.parent_bound >= self._global_cutoff - 1e-9:
                        self.stats.nodes_pruned_by_bound += 1
                        current = None
                        continue

                    # Materialize node bounds from compact BoundDelta chain into reusable worker buffers
                    current_bounds = current.bounds
                    materialize_bounds_fast(
                        current_bounds, self._tree_model.lb, self._tree_model.ub, work_lb, work_ub, n
                    )

                    # Pre-LP local domain propagation (FBBT/VUB + ConflictGraph) in C nogil
                    if current_bounds is not None and propagator is not None:
                        prop_ok, current_bounds = propagator.propagate_single(
                            current_bounds.var_idx, work_lb, work_ub, current_bounds
                        )
                        if not prop_ok:
                            self.stats.nodes_pruned_by_infeasibility += 1
                            current = None
                            continue

                    if solver.num_rows > base_tree_rows:
                        solver.truncate_cuts(base_tree_rows)
                        hot_lu_available = False

                    warm_iter_cap = min(self.config.max_lp_iterations, max(5_000, 10 * solver.num_rows))
                    t_lp = time.perf_counter_ns()
                    res = solver.warm_start_solve(
                        current.basis, work_lb, work_ub, warm_iter_cap, hot_lu_available
                    )
                    self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
                    self.stats.lp_solves += 1
                    self.stats.simplex_iterations += res.iterations
                    self.stats.nodes_explored += 1
                    local_nodes += 1

                    # Retry once from a clean all-logical basis if warm-start hit numerical trouble or Bland stall
                    if (
                        res.status != LpStatus.OPTIMAL
                        and res.status != LpStatus.INFEASIBLE
                        and (current.basis is not None or hot_lu_available)
                    ):
                        cold_iter_cap = min(self.config.max_lp_iterations, max(10_000, 20 * solver.num_rows))
                        t_lp = time.perf_counter_ns()
                        res = solver.warm_start_solve(None, work_lb, work_ub, cold_iter_cap, False)
                        self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
                        self.stats.lp_solves += 1
                        self.stats.simplex_iterations += res.iterations
                        hot_lu_available = False

                    # If still non-optimal, recover via LpSolver (Ruiz scaling + zero-cost feasibility check)
                    if res.status != LpStatus.OPTIMAL and res.status != LpStatus.INFEASIBLE:
                        res = self._recover_with_feasibility_check(work_lb, work_ub, current.parent_bound)
                        hot_lu_available = False

                    if res.status == LpStatus.INFEASIBLE:
                        self.stats.nodes_pruned_by_infeasibility += 1
                        current = None
                        continue
                    if res.status != LpStatus.OPTIMAL or res.primal_values is None:
                        self._record_unresolved_node(current.parent_bound)
                        current = None
                        continue

                    if current.branch_var >= 0:
                        deg = res.obj_val - current.parent_bound
                        self._pseudo_costs.record(current.branch_var, current.branch_up, current.branch_frac, deg)

                    if res.obj_val >= self._global_cutoff - 1e-9:
                        self.stats.nodes_pruned_by_bound += 1
                        current = None
                        continue

                    # Shallow-depth tree cuts
                    if (
                        cut_mgr is not None
                        and res.basis is not None
                        and current.depth <= self.config.max_cut_depth_tree
                        and self.config.max_cut_rounds_tree > 0
                    ):
                        node_cuts = cut_mgr.separate(solver, res.primal_values, work_lb, work_ub, False)
                        if node_cuts:
                            t_lp = time.perf_counter_ns()
                            cut_res = solver.add_cuts_and_reoptimize(node_cuts, self.config.max_lp_iterations)
                            self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
                            self.stats.lp_solves += 1
                            self.stats.simplex_iterations += cut_res.iterations

                            if cut_res.status == LpStatus.INFEASIBLE:
                                self.stats.nodes_pruned_by_infeasibility += 1
                                current = None
                                continue
                            if cut_res.status == LpStatus.OPTIMAL and cut_res.primal_values is not None:
                                res = cut_res
                                if res.obj_val >= self._global_cutoff - 1e-9:
                                    self.stats.nodes_pruned_by_bound += 1
                                    current = None
                                    continue

                    # Fast C-level discrete feasibility check before unmapping & verifying all original rows
                    orig_cand = None
                    if self._tree_model.sos_constraints or is_discrete_feasible_fast(
                        res.primal_values,
                        self._tree_model.var_type,
                        self._tree_model.is_semicont_u8,
                        self._tree_model.semi_lower,
                        n,
                        self.config.primal_tol,
                        self.config.int_tol,
                    ):
                        orig_cand = self._post_map.unmap_solution(res.primal_values)
                        if self.original_model.verify_feasibility(orig_cand, self.config) and self._try_update_incumbent(
                            orig_cand, from_heuristic=False
                        ):
                            current = None
                            continue

                    # Throttled rounding heuristic
                    if self.config.enable_heuristics:
                        has_inc = self._incumbent_values is not None
                        run_round = (
                            (not has_inc and (current.depth <= 12 or (local_nodes & 3) == 0))
                            or (has_inc and (current.depth <= 6 or (local_nodes & 7) == 0))
                        )
                        if run_round:
                            r_cand = try_rounding(
                                self._tree_model,
                                self.original_model,
                                self._post_map,
                                res.primal_values,
                                work_lb,
                                work_ub,
                                self.config,
                            )
                            if r_cand is not None:
                                self._try_update_incumbent(r_cand, from_heuristic=True)
                                if res.obj_val >= self._global_cutoff - 1e-9 or self._queue.is_stop_requested:
                                    current = None
                                    continue

                        # Periodic non-blocking RINS primal heuristic with exponential backoff
                        if (
                            self.config.enable_rins
                            and self._incumbent_values is not None
                            and self.stats.nodes_explored >= self._next_rins_node
                            and self._rins_lock.acquire(blocking=False)
                        ):
                            try:
                                if self.stats.nodes_explored >= self._next_rins_node:
                                    self._next_rins_node = max(
                                        self.stats.nodes_explored + 250, self._next_rins_node * 4
                                    )
                                    inc_snap = self._incumbent_values
                                    rins_cand = try_rins(
                                        self._tree_model,
                                        self.original_model,
                                        self._post_map,
                                        res.primal_values,
                                        inc_snap,
                                        self.config,
                                    )
                                    if rins_cand is not None:
                                        self._try_update_incumbent(rins_cand, from_heuristic=True)
                            finally:
                                self._rins_lock.release()
                            if res.obj_val >= self._global_cutoff - 1e-9 or self._queue.is_stop_requested:
                                current = None
                                continue

                    # Post-LP Reduced-Cost Fixing + follow-up propagation in C nogil (with lp_violated guard)
                    if (
                        propagator is not None
                        and self._incumbent_values is not None
                        and res.basis is not None
                        and res.reduced_costs is not None
                    ):
                        rc_ok, lp_violated, current_bounds = propagator.apply_rc_fixing_and_propagate(
                            res.obj_val,
                            self._global_cutoff,
                            res.reduced_costs,
                            res.basis.var_status,
                            res.primal_values,
                            work_lb,
                            work_ub,
                            current_bounds,
                        )
                        if not rc_ok:
                            self.stats.nodes_pruned_by_infeasibility += 1
                            current = None
                            continue
                        if lp_violated:
                            current = SearchNode(
                                current_bounds, res.basis, res.obj_val, res.obj_val, current.depth, -1, False, 0.0
                            )
                            hot_lu_available = res.basis is not None and solver.num_rows == base_tree_rows
                            continue

                    dec = select_branch(
                        self._tree_model,
                        solver if res.basis is not None else None,
                        self._pseudo_costs,
                        res.primal_values,
                        work_lb,
                        work_ub,
                        res.obj_val,
                        self._global_cutoff,
                        current.depth,
                        self.config,
                        self.stats,
                    )

                    if dec is None:
                        if orig_cand is None:
                            orig_cand = self._post_map.unmap_solution(res.primal_values)
                        if not (
                            self.original_model.verify_feasibility(orig_cand, self.config)
                            and self._try_update_incumbent(orig_cand, from_heuristic=False)
                        ):
                            self._try_polish_and_update_incumbent(orig_cand)
                        current = None
                        continue
                    if dec.action == BranchAction.PRUNE_NODE:
                        self.stats.nodes_pruned_by_bound += 1
                        current = None
                        continue
                    if dec.action == BranchAction.RESOLVE_TIGHTENED:
                        if dec.var_idx >= 0:
                            current_bounds = BoundDelta(
                                current_bounds, dec.var_idx, dec.down_bound, dec.up_bound
                            )
                        current = SearchNode(
                            current_bounds, res.basis, res.obj_val, res.obj_val, current.depth, -1, False, 0.0
                        )
                        hot_lu_available = res.basis is not None and solver.num_rows == base_tree_rows
                        continue

                    sec_snap = None if self._queue.should_drop_basis() else res.basis
                    primary_child, secondary_child = self._build_children(
                        dec, current_bounds, work_lb, work_ub, res.basis, sec_snap, res.obj_val, current.depth
                    )
                    if self._queue.is_memory_saving_mode():
                        if secondary_child is not None:
                            local_dfs_stack.append(secondary_child)
                        if primary_child is not None:
                            current = primary_child
                            plunge_depth += 1
                            hot_lu_available = res.basis is not None and solver.num_rows == base_tree_rows
                        else:
                            current = None
                        # Work-sharing: donate oldest (shallowest) local node if global queue runs low
                        if len(local_dfs_stack) > 4 and self._queue.get_live_nodes() < 4096:
                            self._queue.push(local_dfs_stack.popleft())
                    else:
                        if secondary_child is not None:
                            self._queue.push(secondary_child)
                        if primary_child is not None and plunge_depth < self.config.max_plunge_depth:
                            current = primary_child
                            plunge_depth += 1
                            hot_lu_available = res.basis is not None and solver.num_rows == base_tree_rows
                        else:
                            if primary_child is not None:
                                self._queue.push(primary_child)
                            current = None
            finally:
                local_dfs_stack.clear()
                self._queue.mark_worker_finished()

    def _build_children(
        self,
        dec: BranchDecision,
        parent_bounds: BoundDelta | None,
        lb: np.ndarray,
        ub: np.ndarray,
        primary_snap: BasisSnapshot | None,
        secondary_snap: BasisSnapshot | None,
        parent_obj: float,
        depth: int,
    ) -> tuple[SearchNode | None, SearchNode | None]:
        c1: SearchNode | None = None
        c2: SearchNode | None = None

        if dec.action == BranchAction.BRANCH_INTEGER:
            j = dec.var_idx
            v = dec.var_val
            f_down = v - dec.down_bound
            f_up = dec.up_bound - v
            down_snap = secondary_snap if dec.prefer_up_first else primary_snap
            up_snap = primary_snap if dec.prefer_up_first else secondary_snap

            if lb[j] <= dec.down_bound + self.config.primal_tol:
                d_b = BoundDelta(parent_bounds, j, float(lb[j]), dec.down_bound)
                c1 = SearchNode(d_b, down_snap, parent_obj, dec.down_estimate, depth + 1, j, False, f_down)
            if ub[j] >= dec.up_bound - self.config.primal_tol:
                u_b = BoundDelta(parent_bounds, j, dec.up_bound, float(ub[j]))
                c2 = SearchNode(u_b, up_snap, parent_obj, dec.up_estimate, depth + 1, j, True, f_up)
            return (c2, c1) if dec.prefer_up_first else (c1, c2)

        if dec.action == BranchAction.BRANCH_SEMICONT:
            j = dec.var_idx
            if lb[j] <= self.config.primal_tol and ub[j] >= -self.config.primal_tol:
                z_b = BoundDelta(parent_bounds, j, 0.0, 0.0)
                c1 = SearchNode(z_b, primary_snap, parent_obj, parent_obj, depth + 1, -1, False, 0.0)
            if ub[j] >= dec.up_bound - self.config.primal_tol:
                i_b = BoundDelta(parent_bounds, j, max(float(lb[j]), dec.up_bound), float(ub[j]))
                c2 = SearchNode(i_b, secondary_snap, parent_obj, parent_obj, depth + 1, -1, False, 0.0)
            return c1, c2

        if dec.action == BranchAction.BRANCH_SOS:
            if dec.sos_left_fix_zero is not None:
                l_b = parent_bounds
                ok = True
                for idx in dec.sos_left_fix_zero:
                    if lb[idx] > self.config.primal_tol or ub[idx] < -self.config.primal_tol:
                        ok = False
                        break
                    l_b = BoundDelta(l_b, idx, 0.0, 0.0)
                if ok:
                    c1 = SearchNode(l_b, primary_snap, parent_obj, parent_obj, depth + 1, -1, False, 0.0)
            if dec.sos_right_fix_zero is not None:
                r_b = parent_bounds
                ok = True
                for idx in dec.sos_right_fix_zero:
                    if lb[idx] > self.config.primal_tol or ub[idx] < -self.config.primal_tol:
                        ok = False
                        break
                    r_b = BoundDelta(r_b, idx, 0.0, 0.0)
                if ok:
                    c2 = SearchNode(r_b, secondary_snap, parent_obj, parent_obj, depth + 1, -1, False, 0.0)
            return c1, c2

        return None, None

    def _solve_model_lp_fallback(
        self,
        base_model: MipModel,
        lb: np.ndarray,
        ub: np.ndarray,
        parent_bound: float,
    ) -> LpResult:
        """Solve continuous LP relaxation via LpSolver (continuous presolve + Ruiz scaling + zero-cost fallback)."""
        n = base_model.num_vars
        all_cont = np.zeros(n, dtype=np.int8)
        no_semi = np.zeros(n, dtype=np.bool_)
        zero_arr = np.zeros(n, dtype=np.float64)
        local_cont_model = MipModel(
            num_vars=n,
            num_rows=base_model.num_rows,
            maximize=base_model.maximize,
            obj=base_model.obj,
            obj_offset=base_model.obj_offset,
            lb=lb.copy(),
            ub=ub.copy(),
            var_type=all_cont,
            is_semicont=no_semi,
            semi_lower=zero_arr,
            semi_upper=zero_arr,
            var_names=base_model.var_names,
            row_col_idx=base_model.row_col_idx,
            row_val=base_model.row_val,
            row_lhs=base_model.row_lhs,
            row_rhs=base_model.row_rhs,
            sos_constraints=(),
        )

        t_lp = time.perf_counter_ns()
        out = LpSolver(local_cont_model, self.config).solve()
        dt_lp = time.perf_counter_ns() - t_lp
        if self._native_tree is not None:
            self._native_tree.add_lp_stat(out.iterations, dt_lp)
        else:
            self.stats.lp_time_nanos += dt_lp
            self.stats.lp_solves += 1
            self.stats.simplex_iterations += out.iterations

        if out.status == SolutionType.VUOTUM and not math.isinf(out.max_error):
            return LpResult(LpStatus.INFEASIBLE, math.inf, None, None, out.iterations)
        if out.status == SolutionType.ILLIMITATUM:
            return LpResult(LpStatus.UNBOUNDED, -math.inf, None, None, out.iterations)
        if out.status == SolutionType.MAX_ITERATIUM:
            return LpResult(LpStatus.ITERATION_LIMIT, math.nan, None, None, out.iterations)
        if (
            out.status in (SolutionType.OPTIMUM, SolutionType.FEASIBLE)
            and out.solution_values is not None
            and not math.isinf(out.max_error)
        ):
            orig_sense_obj = local_cont_model.evaluate_original_objective(out.solution_values)
            internal_obj = local_cont_model.to_internal_objective(orig_sense_obj)
            valid_bound = max(parent_bound, internal_obj - 1e-7 * (1.0 + abs(internal_obj)))
            return LpResult(LpStatus.OPTIMAL, valid_bound, out.solution_values, None, out.iterations)

        # Fallback 2: pure primal feasibility check with zero objective (c = 0, no Dual Phase 1)
        t_lp = time.perf_counter_ns()
        feas_cfg = replace(self.config, just_take_feasible=True)
        feas_out = LpSolver(local_cont_model, feas_cfg).solve()
        dt_lp2 = time.perf_counter_ns() - t_lp
        if self._native_tree is not None:
            self._native_tree.add_lp_stat(feas_out.iterations, dt_lp2)
        else:
            self.stats.lp_time_nanos += dt_lp2
            self.stats.lp_solves += 1
            self.stats.simplex_iterations += feas_out.iterations

        total_iters = out.iterations + feas_out.iterations
        if feas_out.status == SolutionType.VUOTUM and not math.isinf(feas_out.max_error):
            return LpResult(LpStatus.INFEASIBLE, math.inf, None, None, total_iters)
        if (
            parent_bound > -math.inf
            and feas_out.status in (SolutionType.FEASIBLE, SolutionType.OPTIMUM)
            and feas_out.solution_values is not None
            and not math.isinf(feas_out.max_error)
        ):
            return LpResult(LpStatus.OPTIMAL, parent_bound, feas_out.solution_values, None, total_iters)
        return LpResult(LpStatus.NUMERICAL_ERROR, math.nan, None, None, total_iters)

    def _recover_with_feasibility_check(
        self, lb: np.ndarray, ub: np.ndarray, parent_bound: float
    ) -> LpResult:
        assert self._tree_model is not None
        return self._solve_model_lp_fallback(self._tree_model, lb, ub, parent_bound)

    def _record_unresolved_node(self, parent_bound: float) -> None:
        with self._unresolved_lock:
            if parent_bound < self._min_unresolved_bound:
                self._min_unresolved_bound = parent_bound

    def _try_polish_and_update_incumbent(self, orig_x: np.ndarray | None) -> bool:
        if orig_x is None:
            return False
        for j in range(self.original_model.num_vars):
            if self.original_model.var_type[j] != VAR_CONTINUOUS:
                if abs(float(orig_x[j]) - round(float(orig_x[j]))) > 1e-3:
                    return False
        with self._incumbent_lock:
            candidate = self._polish_fixed_integer_solution(orig_x)
        if candidate is None:
            return False
        return self._try_update_incumbent(candidate, from_heuristic=False)

    def _try_prove_optimal_via_global_cutoff_cuts(self) -> bool:
        """Global optimality proof check when a new incumbent strictly tightens a single-variable objective bound."""
        base_m = self._presolved_model_ref if self._presolved_model_ref is not None else self._tree_model
        if base_m is None or self._saved_root_lb is None or self._saved_root_ub is None or self._single_obj_var < 0:
            return False
        g_lb = self._saved_root_lb.copy()
        g_ub = self._saved_root_ub.copy()
        if not self._apply_objective_cutoff_to_bounds(base_m, g_lb, g_ub):
            return False
        if g_lb[self._single_obj_var] > g_ub[self._single_obj_var] + self.config.primal_tol:
            return True
        g_solver = DualSimplexSolver(base_m, self.config)
        t_lp = time.perf_counter_ns()
        res = g_solver.warm_start_solve(None, g_lb, g_ub, self.config.max_lp_iterations, False)
        dt_ns = time.perf_counter_ns() - t_lp
        if self._native_tree is not None:
            self._native_tree.add_lp_stat(res.iterations, dt_ns)
        else:
            self.stats.lp_time_nanos += dt_ns
            self.stats.lp_solves += 1
            self.stats.simplex_iterations += res.iterations
        if res.status == LpStatus.INFEASIBLE:
            return True
        if res.status != LpStatus.OPTIMAL or res.primal_values is None:
            return False
        if res.obj_val >= self._global_cutoff - 1e-9:
            return True
        if not self.config.enable_cuts or base_m.num_rows == 0:
            return False
        g_cut_mgr = CutManager(base_m, self.config, self._conflict_graph, self._vub_map, self.stats, self._packing_orbitopes)
        g_total_added = 0
        for _cr in range(24):
            if g_total_added >= 400:
                break
            new_cuts = g_cut_mgr.separate(g_solver, res.primal_values, g_lb, g_ub, True)
            if not new_cuts:
                break
            g_total_added += len(new_cuts)
            t_lp = time.perf_counter_ns()
            next_res = g_solver.add_cuts_and_reoptimize(new_cuts, self.config.max_lp_iterations)
            dt_ns = time.perf_counter_ns() - t_lp
            if self._native_tree is not None:
                self._native_tree.add_lp_stat(next_res.iterations, dt_ns)
            else:
                self.stats.lp_time_nanos += dt_ns
                self.stats.lp_solves += 1
                self.stats.simplex_iterations += next_res.iterations
            if next_res.status == LpStatus.INFEASIBLE:
                return True
            if next_res.status != LpStatus.OPTIMAL or next_res.primal_values is None:
                break
            res = next_res
            if res.obj_val >= self._global_cutoff - 1e-9:
                return True
        return False

    def _try_global_cutoff_recut_callback(self) -> bool:
        if (
            self._single_obj_var < 0
            or self._incumbent_values is None
            or self._saved_root_lb is None
            or self._cutoff_recut_count >= 6
        ):
            return False
        if not self._cutoff_recut_lock.acquire(blocking=False):
            return False
        try:
            if self._cutoff_recut_count >= 6 or self._proved_optimal_by_cutoff_recut:
                return self._proved_optimal_by_cutoff_recut
            self._cutoff_recut_count += 1
            if self._try_prove_optimal_via_global_cutoff_cuts():
                self._proved_optimal_by_cutoff_recut = True
                if self._native_tree is not None:
                    self._native_tree.request_stop()
                return True
            return False
        finally:
            self._cutoff_recut_lock.release()

    def _apply_objective_cutoff_to_bounds(self, model: MipModel, lb: np.ndarray, ub: np.ndarray) -> bool:
        if self._incumbent_values is None or self._single_obj_var < 0 or self._single_obj_var >= len(lb):
            return False
        cut_target = (
            float(np.rint(self._incumbent_internal_obj)) - 1.0
            if self._pure_integer_objective
            else (self._incumbent_internal_obj - 1e-9)
        )
        rhs_cut = cut_target - float(model.obj_offset)
        tightened = False
        j = self._single_obj_var
        if self._single_obj_coeff < -1e-12:
            new_lb = rhs_cut / self._single_obj_coeff
            if model.var_type[j] != VAR_CONTINUOUS:
                new_lb = math.ceil(new_lb - 1e-9) if self._pure_integer_objective else math.ceil(new_lb - 1e-6)
            if new_lb > lb[j] + 1e-9:
                lb[j] = new_lb
                tightened = True
        elif self._single_obj_coeff > 1e-12:
            new_ub = rhs_cut / self._single_obj_coeff
            if model.var_type[j] != VAR_CONTINUOUS:
                new_ub = math.floor(new_ub + 1e-9) if self._pure_integer_objective else math.floor(new_ub + 1e-6)
            if new_ub < ub[j] - 1e-9:
                ub[j] = new_ub
                tightened = True
        return tightened

    def _try_update_incumbent(self, orig_x: np.ndarray, from_heuristic: bool) -> bool:
        with self._incumbent_lock:
            if not self.original_model.verify_feasibility(orig_x, self.config):
                return False
            candidate = self._polish_fixed_integer_solution(orig_x)
            if candidate is None:
                return False
            orig_obj = self.original_model.evaluate_original_objective(candidate)
            int_obj = self.original_model.to_internal_objective(orig_obj)
            if self._incumbent_values is None or int_obj < self._incumbent_internal_obj - 1e-11:
                self._incumbent_values = candidate.copy()
                self._incumbent_internal_obj = int_obj
                self._incumbent_version += 1
                self.stats.incumbent_obj = orig_obj
                if from_heuristic:
                    self.stats.heuristic_solutions += 1
                new_cutoff = (
                    float(np.rint(int_obj)) - 1.0 + 1e-6
                    if self._pure_integer_objective
                    else (int_obj - 1e-9)
                )
                if new_cutoff < self._global_cutoff:
                    self._global_cutoff = new_cutoff
                if self._queue is not None:
                    self._queue.update_cutoff(self._global_cutoff)
                    if self.config.just_take_feasible:
                        self._queue.request_stop()
                if self._native_tree is not None:
                    self._native_tree.update_cutoff(self._global_cutoff, self._incumbent_internal_obj)
                    if self.config.just_take_feasible:
                        self._native_tree.request_stop()
            return True

    def _polish_fixed_integer_solution(self, orig_x: np.ndarray) -> np.ndarray | None:
        n = self.original_model.num_vars
        has_continuous = bool(np.any(self.original_model.var_type == VAR_CONTINUOUS))
        if not has_continuous or self._polish_solver is None:
            snapped = orig_x[:n].copy()
            self.original_model.snap_integers(snapped)
            return snapped if self.original_model.verify_feasibility(snapped, self.config) else None

        p_lb, p_ub = build_polish_bounds_fast(
            np.ascontiguousarray(orig_x, dtype=np.float64),
            self.original_model.lb,
            self.original_model.ub,
            self.original_model.var_type,
            self.original_model.is_semicont_u8,
            self.original_model.semi_lower,
            n,
            self.config.feas_check_tol,
        )

        for sos in self.original_model.sos_constraints:
            for v_idx in sos.var_indices:
                v = int(v_idx)
                if abs(float(orig_x[v])) <= self.config.feas_check_tol:
                    p_lb[v] = 0.0
                    p_ub[v] = 0.0

        res = self._polish_solver.warm_start_solve(
            self._polish_base_snap, p_lb, p_ub, self.config.max_lp_iterations, False
        )
        if res.status == LpStatus.OPTIMAL and res.primal_values is not None:
            polished = res.primal_values.copy()
            self.original_model.snap_integers(polished)
            if self.original_model.verify_feasibility(polished, self.config):
                self._polish_base_snap = res.basis
                return polished
        if res.status != LpStatus.INFEASIBLE:
            snapped = orig_x[:n].copy()
            self.original_model.snap_integers(snapped)
            if self.original_model.verify_feasibility(snapped, self.config):
                return snapped
        return None


_LP_STATUS_TO_CODE = {
    LpStatus.OPTIMAL: 0,
    LpStatus.INFEASIBLE: 1,
    LpStatus.UNBOUNDED: 2,
    LpStatus.ITERATION_LIMIT: 3,
    LpStatus.NUMERICAL_ERROR: 4,
}


class _NativeWorkerCallbacks:
    """Rare Python callbacks invoked under the GIL from NativeBCTree.run_worker()."""

    __slots__ = ("_owner",)

    def __init__(self, owner: BranchAndCutSolver) -> None:
        self._owner = owner

    def recover_lp(
        self,
        work_lb_arr: np.ndarray,
        work_ub_arr: np.ndarray,
        parent_bound: float,
        work_x_arr: np.ndarray,
    ) -> tuple[int, float]:
        res = self._owner._recover_with_feasibility_check(work_lb_arr, work_ub_arr, parent_bound)
        if res.status == LpStatus.OPTIMAL and res.primal_values is not None:
            np.copyto(work_x_arr, res.primal_values)
            return 0, float(res.obj_val)
        return _LP_STATUS_TO_CODE.get(res.status, 4), float(res.obj_val)

    def try_tree_cuts(
        self,
        solver: DualSimplexSolver,
        cut_mgr: CutManager,
        work_x_arr: np.ndarray,
        work_lb_arr: np.ndarray,
        work_ub_arr: np.ndarray,
        work_rc_arr: np.ndarray,
    ) -> tuple[int, float, int, int]:
        node_cuts = cut_mgr.separate(solver, work_x_arr, work_lb_arr, work_ub_arr, False)
        if not node_cuts:
            return 0, 0.0, 0, 0
        t_lp = time.perf_counter_ns()
        cut_res = solver.add_cuts_and_reoptimize(node_cuts, self._owner.config.max_lp_iterations)
        dt_ns = time.perf_counter_ns() - t_lp
        if cut_res.status == LpStatus.INFEASIBLE:
            return 1, math.inf, int(cut_res.iterations), int(dt_ns)
        if cut_res.status == LpStatus.OPTIMAL and cut_res.primal_values is not None:
            np.copyto(work_x_arr, cut_res.primal_values)
            if cut_res.reduced_costs is not None:
                np.copyto(work_rc_arr, cut_res.reduced_costs)
            return 2, float(cut_res.obj_val), int(cut_res.iterations), int(dt_ns)
        return 3, 0.0, int(cut_res.iterations), int(dt_ns)

    def try_integer_candidate(self, work_x_arr: np.ndarray) -> bool:
        owner = self._owner
        assert owner._post_map is not None
        orig_cand = owner._post_map.unmap_solution(work_x_arr)
        return bool(
            owner.original_model.verify_feasibility(orig_cand, owner.config)
            and owner._try_update_incumbent(orig_cand, from_heuristic=False)
        )

    def submit_heuristic_orig(self, orig_cand_arr: np.ndarray) -> None:
        self._owner._try_update_incumbent(orig_cand_arr, from_heuristic=True)

    def try_global_cutoff_recut(self) -> bool:
        return self._owner._try_global_cutoff_recut_callback()

    def try_rins(self, work_x_arr: np.ndarray) -> None:
        owner = self._owner
        inc_snap = owner._incumbent_values
        if inc_snap is None or owner._tree_model is None or owner._post_map is None:
            return
        rins_cand = try_rins(
            owner._tree_model,
            owner.original_model,
            owner._post_map,
            work_x_arr,
            inc_snap,
            owner.config,
        )
        if rins_cand is not None:
            owner._try_update_incumbent(rins_cand, from_heuristic=True)

    def check_sos_branch(
        self,
        work_x_arr: np.ndarray,
        work_lb_arr: np.ndarray,
        work_ub_arr: np.ndarray,
    ) -> tuple[list[int] | None, list[int] | None] | None:
        owner = self._owner
        assert owner._tree_model is not None
        for sos in owner._tree_model.sos_constraints:
            dec = _check_sos_branch(sos, work_x_arr, work_lb_arr, work_ub_arr, owner.config)
            if dec is not None:
                return dec.sos_left_fix_zero, dec.sos_right_fix_zero
        return None

    def try_polish_leaf(self, work_x_arr: np.ndarray, already_checked: bool) -> None:
        owner = self._owner
        assert owner._post_map is not None
        orig_cand = owner._post_map.unmap_solution(work_x_arr)
        if not already_checked:
            if owner.original_model.verify_feasibility(orig_cand, owner.config) and owner._try_update_incumbent(
                orig_cand, from_heuristic=False
            ):
                return
        owner._try_polish_and_update_incumbent(orig_cand)
