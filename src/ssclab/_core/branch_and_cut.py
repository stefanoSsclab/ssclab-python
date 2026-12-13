"""Parallel Branch-and-Cut MILP solver engine."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import threading
import time
import numpy as np

from ssclab.config import BasisSnapshot, SolverConfig, SolverStats
from ssclab.model import MipModel, VAR_CONTINUOUS
from ssclab.types import SolutionType
from ssclab._core._milp_kernels import (
    build_polish_bounds_fast,
    is_discrete_feasible_fast,
)
from ssclab._core.branching import BranchAction, BranchDecision, select_branch
from ssclab._core.cut_manager import Cut, CutManager
from ssclab._core.dual_simplex import DualSimplexSolver, LpStatus
from ssclab._core.heuristics import try_diving, try_feasibility_pump, try_rounding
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
        self._tree_model: MipModel | None = None
        self._post_map: PostsolveMap | None = None
        self._conflict_graph: ConflictGraph | None = None
        self._vub_map: dict[int, VubInfo] = {}
        self._pseudo_costs: PseudoCostTable | None = None
        self._queue: NodeQueue | None = None
        self._pure_integer_objective: bool = False

        self._relaxed_values: np.ndarray | None = None
        self._incumbent_values: np.ndarray | None = None
        self._incumbent_internal_obj: float = math.inf
        self._global_cutoff: float = math.inf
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
        orig_solver = DualSimplexSolver(self.original_model, self.config)
        t_lp = time.perf_counter_ns()
        orig_root = orig_solver.solve_initial(self.config.max_lp_iterations)
        self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
        self.stats.lp_solves += 1
        self.stats.simplex_iterations += orig_root.iterations

        if orig_root.status == LpStatus.INFEASIBLE:
            return SolveOutcome(SolutionType.VUOTUM, None, None, self.stats)
        if orig_root.status == LpStatus.UNBOUNDED:
            return SolveOutcome(SolutionType.ILLIMITATUM, None, None, self.stats)
        if orig_root.status == LpStatus.ITERATION_LIMIT:
            return SolveOutcome(SolutionType.MAX_ITERATIUM, None, None, self.stats)
        if orig_root.status != LpStatus.OPTIMAL or orig_root.primal_values is None:
            return SolveOutcome(SolutionType.VUOTUM, None, None, self.stats)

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
        self._post_map = pres.postsolve_map
        self._conflict_graph = pres.conflict_graph
        self._vub_map = pres.vub_map or {}
        self._pure_integer_objective = p_model.has_pure_integer_objective()
        self._queue = NodeQueue(self.config.just_take_feasible)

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
            return SolveOutcome(SolutionType.MAX_ITERATIUM, self._relaxed_values, None, self.stats)

        root_lb = p_model.copy_lb()
        root_ub = p_model.copy_ub()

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

        # 4. Root Cut Loop
        root_cuts: list[Cut] = []
        if self.config.enable_cuts and p_model.num_rows > 0 and p_model.has_integer_or_binary_vars():
            root_cut_mgr = CutManager(p_model, self.config, self._conflict_graph, self._vub_map, self.stats)
            prev_obj = p_root.obj_val
            stall_count = 0

            for _round in range(self.config.max_cut_rounds_root):
                if p_root.obj_val >= self._global_cutoff - 1e-9 or self.stats.lp_solves >= self.config.max_simplexes:
                    break
                new_cuts = root_cut_mgr.separate(root_solver, p_root.primal_values, root_lb, root_ub, True)
                if not new_cuts:
                    break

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

        # Root diving & feasibility pump
        if self.config.enable_heuristics and p_root.obj_val < self._global_cutoff - 1e-9:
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

        if p_root.obj_val >= self._global_cutoff - 1e-9:
            self.stats.best_bound = self.stats.incumbent_obj
            st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
            return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)

        if self.stats.lp_solves >= self.config.max_simplexes:
            return SolveOutcome(SolutionType.MAX_NUM_SIMPLEX, self._relaxed_values, self._incumbent_values, self.stats)

        # 5. Build tree_model with globally valid root cuts
        self._tree_model = _build_tree_model_with_root_cuts(p_model, root_cuts)
        self._pseudo_costs = PseudoCostTable(self._tree_model.num_vars)

        tree_root_solver = DualSimplexSolver(self._tree_model, self.config)
        root_snap = (
            p_root.basis
            if (not root_cuts or (p_root.basis is not None and p_root.basis.num_rows == self._tree_model.num_rows))
            else None
        )
        if root_snap is not None:
            tree_root_solver.warm_start_solve(root_snap, root_lb, root_ub, self.config.max_lp_iterations, False)

        root_dec = select_branch(
            self._tree_model,
            tree_root_solver,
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

        if root_dec.action == BranchAction.RESOLVE_TIGHTENED:
            self._queue.push(SearchNode(root_lb, root_ub, root_snap, p_root.obj_val, p_root.obj_val, 0, -1, False, 0.0))
        else:
            c1, c2 = self._build_children(root_dec, root_lb, root_ub, root_snap, p_root.obj_val, 0)
            if c1 is not None:
                self._queue.push(c1)
            if c2 is not None:
                self._queue.push(c2)

        # 6. Branch-and-Cut search (single-threaded or parallel worker pool)
        if self.config.num_threads <= 1:
            self._run_worker_loop()
        else:
            workers = min(self.config.num_threads, 64)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(self._worker_entry) for _ in range(workers)]
                for fut in futures:
                    fut.result()

        if self._hit_max_simplex:
            return SolveOutcome(SolutionType.MAX_NUM_SIMPLEX, self._relaxed_values, self._incumbent_values, self.stats)
        if self._incumbent_values is not None:
            self.stats.best_bound = self.stats.incumbent_obj
            st = SolutionType.FEASIBLE if self.config.just_take_feasible else SolutionType.OPTIMUM
            return SolveOutcome(st, self._relaxed_values, self._incumbent_values, self.stats)
        return SolveOutcome(SolutionType.VUOTUM, self._relaxed_values, None, self.stats)

    def _worker_entry(self) -> None:
        assert self._queue is not None
        try:
            self._run_worker_loop()
        except Exception:
            self._worker_error = True
            self._queue.request_stop()
            raise

    def _run_worker_loop(self) -> None:
        assert (
            self._tree_model is not None
            and self._queue is not None
            and self._pseudo_costs is not None
            and self._post_map is not None
        )
        solver = DualSimplexSolver(self._tree_model, self.config)
        cut_mgr = (
            CutManager(self._tree_model, self.config, self._conflict_graph, self._vub_map, self.stats)
            if (self.config.enable_cuts and self._tree_model.num_rows > 0 and self._tree_model.has_integer_or_binary_vars())
            else None
        )
        base_tree_rows = solver.base_num_rows

        while not self._queue.is_stop_requested:
            current = self._queue.pop_or_wait()
            if current is None:
                break
            try:
                plunge_depth = 0
                hot_lu_available = False

                while current is not None and not self._queue.is_stop_requested:
                    if self.stats.lp_solves >= self.config.max_simplexes:
                        self._hit_max_simplex = True
                        self._queue.request_stop()
                        break
                    if current.parent_bound >= self._global_cutoff - 1e-9:
                        self.stats.nodes_pruned_by_bound += 1
                        break

                    if solver.num_rows > base_tree_rows:
                        solver.truncate_cuts(base_tree_rows)
                        hot_lu_available = False

                    t_lp = time.perf_counter_ns()
                    res = solver.warm_start_solve(
                        current.basis, current.lb, current.ub, self.config.max_lp_iterations, hot_lu_available
                    )
                    self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
                    self.stats.lp_solves += 1
                    self.stats.simplex_iterations += res.iterations
                    self.stats.nodes_explored += 1

                    if res.status == LpStatus.INFEASIBLE:
                        self.stats.nodes_pruned_by_infeasibility += 1
                        break
                    if res.status != LpStatus.OPTIMAL or res.primal_values is None:
                        break

                    if current.branch_var >= 0:
                        deg = res.obj_val - current.parent_bound
                        self._pseudo_costs.record(current.branch_var, current.branch_up, current.branch_frac, deg)

                    if res.obj_val >= self._global_cutoff - 1e-9:
                        self.stats.nodes_pruned_by_bound += 1
                        break

                    # Shallow-depth tree cuts
                    if cut_mgr is not None and current.depth <= self.config.max_cut_depth_tree and self.config.max_cut_rounds_tree > 0:
                        node_cuts = cut_mgr.separate(solver, res.primal_values, current.lb, current.ub, False)
                        if node_cuts:
                            t_lp = time.perf_counter_ns()
                            cut_res = solver.add_cuts_and_reoptimize(node_cuts, self.config.max_lp_iterations)
                            self.stats.lp_time_nanos += time.perf_counter_ns() - t_lp
                            self.stats.lp_solves += 1
                            self.stats.simplex_iterations += cut_res.iterations

                            if cut_res.status == LpStatus.INFEASIBLE:
                                self.stats.nodes_pruned_by_infeasibility += 1
                                break
                            if cut_res.status == LpStatus.OPTIMAL and cut_res.primal_values is not None:
                                res = cut_res
                                if res.obj_val >= self._global_cutoff - 1e-9:
                                    self.stats.nodes_pruned_by_bound += 1
                                    break

                    # Fast C-level discrete feasibility check before unmapping & verifying all original rows
                    orig_cand = None
                    if self._tree_model.sos_constraints or is_discrete_feasible_fast(
                        res.primal_values,
                        self._tree_model.var_type,
                        self._tree_model.is_semicont_u8,
                        self._tree_model.semi_lower,
                        self._tree_model.num_vars,
                        self.config.primal_tol,
                        self.config.int_tol,
                    ):
                        orig_cand = self._post_map.unmap_solution(res.primal_values)
                        if self.original_model.verify_feasibility(orig_cand, self.config) and self._try_update_incumbent(
                            orig_cand, from_heuristic=False
                        ):
                            break

                    if self.config.enable_heuristics:
                        r_cand = try_rounding(
                            self._tree_model,
                            self.original_model,
                            self._post_map,
                            res.primal_values,
                            current.lb,
                            current.ub,
                            self.config,
                        )
                        if r_cand is not None:
                            self._try_update_incumbent(r_cand, from_heuristic=True)
                            if res.obj_val >= self._global_cutoff - 1e-9 or self._queue.is_stop_requested:
                                break

                    dec = select_branch(
                        self._tree_model,
                        solver,
                        self._pseudo_costs,
                        res.primal_values,
                        current.lb,
                        current.ub,
                        res.obj_val,
                        self._global_cutoff,
                        current.depth,
                        self.config,
                        self.stats,
                    )

                    if dec is None:
                        if orig_cand is None:
                            orig_cand = self._post_map.unmap_solution(res.primal_values)
                        if self.original_model.verify_feasibility(orig_cand, self.config):
                            self._try_update_incumbent(orig_cand, from_heuristic=False)
                        break
                    if dec.action == BranchAction.PRUNE_NODE:
                        self.stats.nodes_pruned_by_bound += 1
                        break
                    if dec.action == BranchAction.RESOLVE_TIGHTENED:
                        current = SearchNode(
                            current.lb, current.ub, res.basis, res.obj_val, res.obj_val, current.depth, -1, False, 0.0
                        )
                        hot_lu_available = True
                        continue

                    primary_child, secondary_child = self._build_children(
                        dec, current.lb, current.ub, res.basis, res.obj_val, current.depth
                    )
                    if secondary_child is not None:
                        self._queue.push(secondary_child)
                    if primary_child is not None and plunge_depth < self.config.max_plunge_depth:
                        current = primary_child
                        plunge_depth += 1
                        hot_lu_available = solver.num_rows == base_tree_rows
                    else:
                        if primary_child is not None:
                            self._queue.push(primary_child)
                        current = None
            finally:
                self._queue.mark_worker_finished()

    def _build_children(
        self,
        dec: BranchDecision,
        lb: np.ndarray,
        ub: np.ndarray,
        snap: BasisSnapshot | None,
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

            if lb[j] <= dec.down_bound + self.config.primal_tol:
                d_lb = lb.copy()
                d_ub = ub.copy()
                d_ub[j] = dec.down_bound
                c1 = SearchNode(d_lb, d_ub, snap, parent_obj, dec.down_estimate, depth + 1, j, False, f_down)
            if ub[j] >= dec.up_bound - self.config.primal_tol:
                u_lb = lb.copy()
                u_ub = ub.copy()
                u_lb[j] = dec.up_bound
                c2 = SearchNode(u_lb, u_ub, snap, parent_obj, dec.up_estimate, depth + 1, j, True, f_up)
            return (c2, c1) if dec.prefer_up_first else (c1, c2)

        if dec.action == BranchAction.BRANCH_SEMICONT:
            j = dec.var_idx
            if lb[j] <= self.config.primal_tol and ub[j] >= -self.config.primal_tol:
                z_lb = lb.copy()
                z_ub = ub.copy()
                z_lb[j] = 0.0
                z_ub[j] = 0.0
                c1 = SearchNode(z_lb, z_ub, snap, parent_obj, parent_obj, depth + 1, -1, False, 0.0)
            if ub[j] >= dec.up_bound - self.config.primal_tol:
                i_lb = lb.copy()
                i_ub = ub.copy()
                i_lb[j] = max(float(i_lb[j]), dec.up_bound)
                c2 = SearchNode(i_lb, i_ub, snap, parent_obj, parent_obj, depth + 1, -1, False, 0.0)
            return c1, c2

        if dec.action == BranchAction.BRANCH_SOS:
            if dec.sos_left_fix_zero is not None:
                l_lb = lb.copy()
                l_ub = ub.copy()
                ok = True
                for idx in dec.sos_left_fix_zero:
                    if l_lb[idx] > self.config.primal_tol or l_ub[idx] < -self.config.primal_tol:
                        ok = False
                        break
                    l_lb[idx] = 0.0
                    l_ub[idx] = 0.0
                if ok:
                    c1 = SearchNode(l_lb, l_ub, snap, parent_obj, parent_obj, depth + 1, -1, False, 0.0)
            if dec.sos_right_fix_zero is not None:
                r_lb = lb.copy()
                r_ub = ub.copy()
                ok = True
                for idx in dec.sos_right_fix_zero:
                    if r_lb[idx] > self.config.primal_tol or r_ub[idx] < -self.config.primal_tol:
                        ok = False
                        break
                    r_lb[idx] = 0.0
                    r_ub[idx] = 0.0
                if ok:
                    c2 = SearchNode(r_lb, r_ub, snap, parent_obj, parent_obj, depth + 1, -1, False, 0.0)
            return c1, c2

        return None, None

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
