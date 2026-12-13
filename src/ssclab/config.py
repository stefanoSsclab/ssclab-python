"""Solver configuration, tolerances, statistics, and basis snapshot."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from .types import Epsilon


def _resolve_eps(value: Epsilon | float | None, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, Epsilon):
        return float(value.value)
    return float(value)


@dataclass
class Epsilons:
    """User-configurable numerical tolerances matching Java Epsilons."""

    epsilon: Epsilon | float = Epsilon._1E_M10
    iepsilon: Epsilon | float = Epsilon._1E_M8
    cepsilon: Epsilon | float = Epsilon._1E_M8

    @property
    def epsilon_value(self) -> float:
        return _resolve_eps(self.epsilon, 1e-10)

    @property
    def iepsilon_value(self) -> float:
        return _resolve_eps(self.iepsilon, 1e-8)

    @property
    def cepsilon_value(self) -> float:
        return _resolve_eps(self.cepsilon, 1e-8)


@dataclass
class SolverConfig:
    """Internal numerical tolerances and algorithmic parameters for LP/MILP."""

    primal_tol: float = 1e-9
    dual_tol: float = 1e-9
    int_tol: float = 1e-8
    feas_check_tol: float = 1e-6
    pivot_tol: float = 1e-9
    zero_tol: float = 1e-13
    zero_reduced_cost_tol: float = 1e-9

    num_threads: int = 1
    max_simplexes: int = 10_000_000
    max_lp_iterations: int = 10_000_000
    just_take_feasible: bool = False

    enable_presolve: bool = True
    enable_cuts: bool = True
    enable_heuristics: bool = True
    enable_strong_branching: bool = True

    max_cut_rounds_root: int = 12
    max_cut_rounds_tree: int = 1
    max_cut_depth_tree: int = 5
    max_cuts_per_round_root: int = 40
    max_cuts_per_round_tree: int = 15
    min_cut_efficacy_root: float = 1e-4
    min_cut_efficacy_tree: float = 1e-3
    max_cut_parallelism: float = 0.90

    reliability_threshold: int = 4
    strong_branch_candidates_root: int = 8
    strong_branch_candidates_tree: int = 4
    strong_branch_iter_limit: int = 50
    max_plunge_depth: int = 12

    @classmethod
    def from_epsilons(
        cls,
        epsilons: Epsilons | None = None,
        num_threads: int = 1,
        max_simplexes: int = 10_000_000,
        max_lp_iterations: int = 10_000_000,
        just_take_feasible: bool = False,
    ) -> SolverConfig:
        eps = epsilons.epsilon_value if epsilons is not None else 1e-10
        ieps = epsilons.iepsilon_value if epsilons is not None else 1e-8
        ceps = epsilons.cepsilon_value if epsilons is not None else 1e-8

        return cls(
            primal_tol=max(1e-9, min(1e-7, eps * 10.0)),
            dual_tol=max(1e-9, min(1e-7, eps * 10.0)),
            int_tol=max(1e-12, ieps),
            feas_check_tol=max(1e-6, ceps * 10.0),
            pivot_tol=1e-9,
            zero_tol=1e-13,
            zero_reduced_cost_tol=1e-9,
            num_threads=max(1, int(num_threads)),
            max_simplexes=int(max_simplexes),
            max_lp_iterations=int(max_lp_iterations),
            just_take_feasible=bool(just_take_feasible),
        )


@dataclass
class SolverStats:
    """Performance and numerical diagnostic statistics for LP/MILP solves."""

    nodes_explored: int = 0
    nodes_pruned_by_bound: int = 0
    nodes_pruned_by_infeasibility: int = 0
    lp_solves: int = 0
    simplex_iterations: int = 0
    strong_branch_calls: int = 0
    strong_branch_iterations: int = 0

    lp_time_nanos: int = 0
    cut_time_nanos: int = 0
    presolve_time_nanos: int = 0
    total_time_nanos: int = 0

    cuts_generated: int = 0
    cuts_added: int = 0
    gmi_cuts: int = 0
    mir_cuts: int = 0
    cover_cuts: int = 0
    clique_cuts: int = 0
    flow_cover_cuts: int = 0

    heuristic_solutions: int = 0

    presolve_rows_before: int = 0
    presolve_rows_after: int = 0
    presolve_cols_before: int = 0
    presolve_cols_after: int = 0
    presolve_fixed_vars: int = 0
    presolve_bound_tightenings: int = 0

    root_relaxed_obj: float = math.nan
    root_after_cuts_obj: float = math.nan
    best_bound: float = math.nan
    incumbent_obj: float = math.nan

    max_primal_residual: float = 0.0
    max_dual_residual: float = 0.0

    def record_residual(self, primal_res: float, dual_res: float) -> None:
        if primal_res > self.max_primal_residual:
            self.max_primal_residual = primal_res
        if dual_res > self.max_dual_residual:
            self.max_dual_residual = dual_res


class BasisStatus:
    """Variable basis status constants (matching Java BasisSnapshot)."""

    BASIC = 0
    AT_LOWER = 1
    AT_UPPER = 2
    FIXED = 3
    FREE = 4


@dataclass
class BasisSnapshot:
    """Lightweight basis snapshot for warm-starting child nodes in Branch-and-Cut."""

    basis: np.ndarray
    var_status: np.ndarray
    num_rows: int

    def __init__(self, basis: np.ndarray, var_status: np.ndarray, num_rows: int) -> None:
        self.num_rows = int(num_rows)
        self.basis = np.array(basis[: self.num_rows], dtype=np.int32, copy=True)
        self.var_status = np.array(var_status, dtype=np.int8, copy=True)
