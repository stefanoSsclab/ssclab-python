"""Solver configuration, tolerances, statistics, and basis snapshot."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from .types import Epsilon, StrategyProfile


def _resolve_eps(value: Epsilon | float | None, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, Epsilon):
        return float(value.value)
    return float(value)


@dataclass
class Epsilons:
    """User-configurable numerical tolerances for LP and MILP solving.

    Attributes:
        epsilon: Core simplex tolerance controlling primal and dual feasibility
            (default `1e-10`).
        iepsilon: Integrality tolerance for testing integer and binary variables
            in MILP (default `1e-8`).
        cepsilon: Post-solve constraint feasibility check tolerance (default `1e-8`).
    """

    epsilon: Epsilon | float = Epsilon._1E_M10
    iepsilon: Epsilon | float = Epsilon._1E_M8
    cepsilon: Epsilon | float = Epsilon._1E_M8

    @property
    def epsilon_value(self) -> float:
        """Resolved `float` value of the core simplex tolerance `epsilon`."""
        return _resolve_eps(self.epsilon, 1e-10)

    @property
    def iepsilon_value(self) -> float:
        """Resolved `float` value of the integrality tolerance `iepsilon`."""
        return _resolve_eps(self.iepsilon, 1e-8)

    @property
    def cepsilon_value(self) -> float:
        """Resolved `float` value of the constraint feasibility tolerance `cepsilon`."""
        return _resolve_eps(self.cepsilon, 1e-8)


@dataclass
class SolverConfig:
    """Numerical tolerances and algorithmic parameters for the LP and MILP engines.

    Controls simplex tolerances (`primal_tol`, `dual_tol`, `pivot_tol`),
    Branch-and-Cut limits (`num_threads`, `max_simplexes`, `max_lp_iterations`),
    presolve, cutting planes, primal heuristics (rounding, diving, RINS),
    strong/reliability branching, `strategy_profile`, and online dynamic
    adaptation.
    """

    primal_tol: float = 1e-9
    dual_tol: float = 1e-9
    int_tol: float = 1e-8
    feas_check_tol: float = 1e-6
    pivot_tol: float = 1e-9
    zero_tol: float = 1e-13
    zero_reduced_cost_tol: float = 1e-9

    num_threads: int = 1
    max_simplexes: int = 1_000_000_000
    max_lp_iterations: int = 20_000_000
    just_take_feasible: bool = False

    enable_presolve: bool = True
    enable_cuts: bool = True
    enable_heuristics: bool = True
    enable_strong_branching: bool = True
    enable_rins: bool = True
    enable_root_probing: bool = True

    max_cut_rounds_root: int = 20
    max_cut_rounds_tree: int = 1
    max_cut_depth_tree: int = 4
    max_cuts_per_round_root: int = 30
    max_cuts_per_round_tree: int = 8
    min_cut_efficacy_root: float = 1e-4
    min_cut_efficacy_tree: float = 1e-3
    max_cut_parallelism: float = 0.90

    reliability_threshold: int = 4
    strong_branch_candidates_root: int = 8
    strong_branch_candidates_tree: int = 4
    strong_branch_iter_limit: int = 50
    max_plunge_depth: int = 24

    strategy_profile: StrategyProfile = StrategyProfile.AUTO
    enable_dynamic_adaptation: bool = True
    extract_features: bool = False

    root_cut_soft_cap_scale: float = 1.0
    max_hard_root_cuts: int = 600
    rins_first_node: int = 250
    rins_backoff_factor: int = 4
    root_diving_max_depth: int = 35
    base_estimate_period: int = 5
    rounding_initial_mask_no_inc: int = 3
    rounding_initial_mask_with_inc: int = 7
    is_sub_mip: bool = False

    def apply_profile(self, profile: StrategyProfile | None) -> None:
        """Apply algorithmic parameters for the given StrategyProfile.

        Never modifies numerical tolerances, thread count, simplex/iteration limits,
        just_take_feasible, or enable_dynamic_adaptation.
        """
        if profile is None or profile == StrategyProfile.AUTO or self.is_sub_mip:
            return
        if profile == StrategyProfile.BALANCED:
            self.max_cut_rounds_root = 20
            self.max_cuts_per_round_root = 30
            self.min_cut_efficacy_root = 1e-4
            self.root_cut_soft_cap_scale = 1.0
            self.max_hard_root_cuts = 600
            self.max_cut_rounds_tree = 1
            self.max_cut_depth_tree = 4
            self.max_cuts_per_round_tree = 8
            self.min_cut_efficacy_tree = 1e-3
            self.enable_root_probing = True
            self.reliability_threshold = 4
            self.strong_branch_candidates_root = 8
            self.strong_branch_candidates_tree = 4
            self.strong_branch_iter_limit = 50
            self.max_plunge_depth = 24
            self.rins_first_node = 250
            self.rins_backoff_factor = 4
            self.root_diving_max_depth = 35
            self.base_estimate_period = 5
            self.rounding_initial_mask_no_inc = 3
            self.rounding_initial_mask_with_inc = 7
        elif profile == StrategyProfile.CUTS_HEAVY:
            self.max_cut_rounds_root = 35
            self.max_cuts_per_round_root = 45
            self.min_cut_efficacy_root = 5e-5
            self.root_cut_soft_cap_scale = 1.5
            self.max_hard_root_cuts = 800
            self.max_cut_rounds_tree = 2
            self.max_cut_depth_tree = 7
            self.max_cuts_per_round_tree = 12
            self.min_cut_efficacy_tree = 5e-4
            self.enable_root_probing = True
            self.reliability_threshold = 4
            self.strong_branch_candidates_root = 8
            self.strong_branch_candidates_tree = 4
            self.strong_branch_iter_limit = 50
            self.max_plunge_depth = 20
            self.rins_first_node = 300
            self.rins_backoff_factor = 4
            self.root_diving_max_depth = 35
            self.base_estimate_period = 8
            self.rounding_initial_mask_no_inc = 3
            self.rounding_initial_mask_with_inc = 7
        elif profile == StrategyProfile.PRIMAL_HEURISTIC:
            self.max_cut_rounds_root = 12
            self.max_cuts_per_round_root = 25
            self.min_cut_efficacy_root = 2e-4
            self.root_cut_soft_cap_scale = 0.8
            self.max_hard_root_cuts = 500
            self.max_cut_rounds_tree = 1
            self.max_cut_depth_tree = 2
            self.max_cuts_per_round_tree = 6
            self.min_cut_efficacy_tree = 2e-3
            self.enable_root_probing = True
            self.reliability_threshold = 3
            self.strong_branch_candidates_root = 6
            self.strong_branch_candidates_tree = 3
            self.strong_branch_iter_limit = 40
            self.max_plunge_depth = 36
            self.rins_first_node = 100
            self.rins_backoff_factor = 3
            self.root_diving_max_depth = 60
            self.base_estimate_period = 2
            self.rounding_initial_mask_no_inc = 1
            self.rounding_initial_mask_with_inc = 3
        elif profile == StrategyProfile.FAST_BRANCH:
            self.max_cut_rounds_root = 6
            self.max_cuts_per_round_root = 15
            self.min_cut_efficacy_root = 5e-4
            self.root_cut_soft_cap_scale = 0.5
            self.max_hard_root_cuts = 300
            self.max_cut_rounds_tree = 0
            self.max_cut_depth_tree = 0
            self.max_cuts_per_round_tree = 4
            self.min_cut_efficacy_tree = 2e-3
            self.enable_root_probing = False
            self.reliability_threshold = 2
            self.strong_branch_candidates_root = 4
            self.strong_branch_candidates_tree = 2
            self.strong_branch_iter_limit = 25
            self.max_plunge_depth = 32
            self.rins_first_node = 500
            self.rins_backoff_factor = 4
            self.root_diving_max_depth = 25
            self.base_estimate_period = 5
            self.rounding_initial_mask_no_inc = 3
            self.rounding_initial_mask_with_inc = 7
        elif profile == StrategyProfile.STRONG_BRANCH_DEEP:
            self.max_cut_rounds_root = 20
            self.max_cuts_per_round_root = 30
            self.min_cut_efficacy_root = 1e-4
            self.root_cut_soft_cap_scale = 1.0
            self.max_hard_root_cuts = 600
            self.max_cut_rounds_tree = 1
            self.max_cut_depth_tree = 4
            self.max_cuts_per_round_tree = 8
            self.min_cut_efficacy_tree = 1e-3
            self.enable_root_probing = True
            self.reliability_threshold = 8
            self.strong_branch_candidates_root = 14
            self.strong_branch_candidates_tree = 6
            self.strong_branch_iter_limit = 80
            self.max_plunge_depth = 16
            self.rins_first_node = 250
            self.rins_backoff_factor = 4
            self.root_diving_max_depth = 35
            self.base_estimate_period = 6
            self.rounding_initial_mask_no_inc = 3
            self.rounding_initial_mask_with_inc = 7

    def for_rins_sub_mip(self, max_simplexes: int) -> SolverConfig:
        """Create a lightweight single-threaded config for a bounded RINS sub-MIP solve."""
        return SolverConfig(
            primal_tol=self.primal_tol,
            dual_tol=self.dual_tol,
            int_tol=self.int_tol,
            feas_check_tol=self.feas_check_tol,
            pivot_tol=self.pivot_tol,
            zero_tol=self.zero_tol,
            zero_reduced_cost_tol=self.zero_reduced_cost_tol,
            num_threads=1,
            max_simplexes=int(max_simplexes),
            max_lp_iterations=min(self.max_lp_iterations, 50_000),
            just_take_feasible=False,
            enable_presolve=True,
            enable_cuts=False,
            enable_heuristics=True,
            enable_strong_branching=False,
            enable_rins=False,
            enable_root_probing=False,
            strategy_profile=StrategyProfile.BALANCED,
            enable_dynamic_adaptation=False,
            extract_features=False,
            is_sub_mip=True,
        )

    @classmethod
    def from_epsilons(
        cls,
        epsilons: Epsilons | None = None,
        num_threads: int = 1,
        max_simplexes: int = 1_000_000_000,
        max_lp_iterations: int = 10_000_000,
        just_take_feasible: bool = False,
    ) -> SolverConfig:
        """Construct a `SolverConfig` from user-level `Epsilons` and solve limits.

        Args:
            epsilons: Optional `Epsilons` instance (defaults used if `None`).
            num_threads: Number of worker threads for Branch-and-Cut.
            max_simplexes: Maximum total LP simplex solves across the search tree.
            max_lp_iterations: Maximum simplex iterations per LP solve.
            just_take_feasible: Whether to stop at the first feasible solution.

        Returns:
            A populated `SolverConfig` instance.
        """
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
    """Performance, Branch-and-Cut, and numerical diagnostic statistics for a solve.

    Populated after `LP.resolve()` or `MILP.resolve()` and accessible via
    `solver.stats`. Tracks explored/pruned nodes, LP simplex solves and
    iterations, timing breakdowns (in nanoseconds), cutting-plane counts by
    family (`gmi_cuts`, `mir_cuts`, `cover_cuts`, `clique_cuts`,
    `flow_cover_cuts`), presolve reductions, root/best bounds, incumbent
    objective, maximum primal/dual residuals, and the resolved
    `StrategyProfile`.
    """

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

    resolved_profile: StrategyProfile = StrategyProfile.BALANCED
    dynamic_adaptation_enabled: bool = False
    model_features: np.ndarray | None = None

    def record_residual(self, primal_res: float, dual_res: float) -> None:
        """Update `max_primal_residual` and `max_dual_residual` if the given residuals are larger."""
        if primal_res > self.max_primal_residual:
            self.max_primal_residual = primal_res
        if dual_res > self.max_dual_residual:
            self.max_dual_residual = dual_res


class BasisStatus:
    """Simplex variable basis status codes used by `BasisSnapshot`.

    Attributes:
        BASIC: Variable is in the current simplex basis (`0`).
        AT_LOWER: Non-basic variable fixed at its lower bound (`1`).
        AT_UPPER: Non-basic variable fixed at its upper bound (`2`).
        FIXED: Non-basic variable with `lb == ub` (`3`).
        FREE: Non-basic free variable at value `0` (`4`).
    """

    BASIC = 0
    AT_LOWER = 1
    AT_UPPER = 2
    FIXED = 3
    FREE = 4


class BasisSnapshot:
    """Lightweight simplex basis snapshot for warm-starting Branch-and-Cut child nodes.

    Attributes:
        basis: `int32` array of length `num_rows` listing basic variable indices.
        var_status: `int8` array of `BasisStatus` codes for all variables.
        num_rows: Number of active rows represented by the basis.
    """

    __slots__ = ("basis", "var_status", "num_rows")

    def __init__(self, basis: np.ndarray, var_status: np.ndarray, num_rows: int, copy: bool = True) -> None:
        """Capture a simplex basis state.

        Args:
            basis: Array of basic variable indices.
            var_status: Array of `BasisStatus` codes per variable.
            num_rows: Number of basis rows to retain.
            copy: If `True`, copies the input arrays so later pivots do not mutate the snapshot.
        """
        self.num_rows = int(num_rows)
        if copy:
            self.basis = np.array(basis[: self.num_rows], dtype=np.int32, copy=True)
            self.var_status = np.array(var_status, dtype=np.int8, copy=True)
        else:
            self.basis = basis
            self.var_status = var_status
