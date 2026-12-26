"""Public Mixed-Integer Linear Programming (MILP) solver facade."""

from __future__ import annotations

from enum import Enum
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Iterable, Sequence, overload
import numpy as np

from ._core.branch_and_cut import BranchAndCutSolver, SolveOutcome
from .config import Epsilons, SolverConfig, SolverStats
from .exceptions import LPException, SimplexException, SolutionNotAvailableException
from .io.json_parser import JsonProblem, parse_json_problem
from .io.mps_parser import parse_mps_problem
from .io.problem_builder import build_from_constraints
from .io.text_parser import parse_text_problem
from .lp import _format_duration
from .model import (
    Constraint,
    LinearObjectiveFunction,
    ListConstraints,
    PLProblem,
)
from .solution import JsonSolution, Solution
from .types import (
    Epsilon,
    FormatType,
    GoalType,
    SolutionDetail,
    SolutionType,
    StrategyProfile,
    VarType,
)
from ._core.strategy import FEATURE_NAMES


_logger = logging.getLogger("ssclab")

MAX_PLATFORM_THREADS = 16
MAX_AUTO_THREADS_PYTHON = 8


def _platform_max_threads() -> int:
    return max(1, min(os.cpu_count() or 1, MAX_PLATFORM_THREADS))


class MILPThreadsNumber(Enum):
    """Predefined thread-count presets for parallel Branch-and-Cut (matching Java MILPThreadsNumber)."""

    AUTO = 0
    N_1 = 1
    N_2 = 2
    N_4 = 4
    N_6 = 6
    N_8 = 8
    N_10 = 10
    N_12 = 12
    N_16 = 16
    N_20 = 20
    N_24 = 24
    N_32 = 32
    N_64 = 64
    N_128 = 128

    @property
    def threads(self) -> int:
        if self is MILPThreadsNumber.AUTO:
            return max(1, min(os.cpu_count() or 1, MAX_AUTO_THREADS_PYTHON))
        return int(self.value)


class MILP:
    """Modern Mixed-Integer Linear Programming (MILP) solver backed by
    Revised Dual Simplex with Sparse LU (Cython `nogil`), Presolve, Multi-family
    Cutting Planes (GMI, MIR, Lifted Cover, Clique, Flow Cover), Primal Heuristics,
    Reliability Branching, and Parallel Branch-and-Cut.
    """

    NaN: float = math.nan

    @overload
    def __init__(self, source: str | Sequence[str]) -> None: ...

    @overload
    def __init__(self, source: Path) -> None: ...

    @overload
    def __init__(self, source: str | Path, fmt: FormatType) -> None: ...

    @overload
    def __init__(
        self, fo: LinearObjectiveFunction, constraints: Sequence[Constraint] | ListConstraints
    ) -> None: ...

    @overload
    def __init__(self, source: JsonProblem) -> None: ...

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if "_problem" in kwargs and len(args) == 0:
            problem = kwargs["_problem"]
            if not isinstance(problem, PLProblem):
                raise TypeError("_problem must be a PLProblem instance")
            self._init_from_problem(problem)
            return

        if len(args) == 1 and not kwargs:
            src = args[0]
            if src is None:
                raise LPException("Problem input must not be None")
            if isinstance(src, JsonProblem):
                self._init_from_problem(parse_json_problem(src, is_milp=True))
                return
            if isinstance(src, Path):
                self._init_from_problem(parse_text_problem(src, is_milp=True))
                return
            if isinstance(src, str):
                self._init_from_problem(parse_text_problem(src, is_milp=True))
                return
            if isinstance(src, Sequence):
                self._init_from_problem(parse_text_problem(src, is_milp=True))
                return
            raise TypeError(f"Unsupported input type for MILP: {type(src).__name__}")

        if len(args) == 2 and not kwargs:
            first, second = args
            if isinstance(second, FormatType):
                if first is None:
                    raise LPException("Problem input must not be None")
                if second == FormatType.MPS:
                    self._init_from_problem(parse_mps_problem(first, is_milp=True))
                    return
                if second == FormatType.TEXT:
                    self._init_from_problem(parse_text_problem(first, is_milp=True))
                    return
                if second == FormatType.JSON:
                    self._init_from_problem(parse_json_problem(first, is_milp=True))
                    return
                raise LPException(f"Unsupported FormatType: {second}")
            if isinstance(first, LinearObjectiveFunction):
                if second is None:
                    raise LPException("Constraints must not be None")
                cons_list = second.constraints if isinstance(second, ListConstraints) else list(second)
                self._init_from_problem(build_from_constraints(first, cons_list, is_milp=True))
                return
            if first is None:
                raise LPException("First argument must not be None")
            raise TypeError(
                f"Unsupported arguments for MILP: ({type(first).__name__}, {type(second).__name__})"
            )

        raise TypeError("Invalid arguments for MILP(...). Use a supported signature or MILP.from_*() factories.")

    def _init_from_problem(self, problem: PLProblem) -> None:
        problem.configure_binary()
        problem.configure_semicont()
        self._original_problem: PLProblem = problem
        self._epsilons: Epsilons = Epsilons()
        self._num_max_simplex: int = 1_000_000_000
        self._num_max_iteration: int = 10_000_000
        self._just_take_feasible_solution: bool = False
        self._strategy_profile: StrategyProfile = StrategyProfile.AUTO
        self._dynamic_adaptation: bool = True
        self._extract_features: bool = False
        self._num_threads: int = MILPThreadsNumber.AUTO.threads
        self._meta: dict[str, Any] = {}
        self._title: str | None = None

        self._type_solution: SolutionType | None = None
        self._relaxed_solution: Solution | None = None
        self._optimal_solution: Solution | None = None
        self._last_stats: SolverStats | None = None

    # ---- Named constructors (Pythonic factories) ----

    @classmethod
    def _from_problem(cls, problem: PLProblem) -> MILP:
        return cls(_problem=problem)

    @classmethod
    def from_text(cls, text_or_lines: str | Iterable[str]) -> MILP:
        if text_or_lines is None:
            raise LPException("text_or_lines must not be None")
        return cls._from_problem(parse_text_problem(text_or_lines, is_milp=True))

    @classmethod
    def from_file(cls, path: str | Path) -> MILP:
        if path is None:
            raise LPException("path must not be None")
        return cls._from_problem(parse_text_problem(Path(path), is_milp=True))

    @classmethod
    def from_mps(cls, mps_text: str) -> MILP:
        if mps_text is None:
            raise LPException("mps_text must not be None")
        return cls._from_problem(parse_mps_problem(mps_text, is_milp=True))

    @classmethod
    def from_mps_file(cls, path: str | Path) -> MILP:
        if path is None:
            raise LPException("path must not be None")
        return cls._from_problem(parse_mps_problem(Path(path), is_milp=True))

    @classmethod
    def from_json(cls, source: JsonProblem | str | Path | dict[str, Any]) -> MILP:
        if source is None:
            raise LPException("JSON source must not be None")
        return cls._from_problem(parse_json_problem(source, is_milp=True))

    @classmethod
    def from_constraints(
        cls,
        fo: LinearObjectiveFunction,
        constraints: Sequence[Constraint] | ListConstraints,
    ) -> MILP:
        if fo is None:
            raise LPException("LinearObjectiveFunction must not be None")
        if constraints is None:
            raise LPException("Constraints must not be None")
        cons_list = constraints.constraints if isinstance(constraints, ListConstraints) else list(constraints)
        return cls._from_problem(build_from_constraints(fo, cons_list, is_milp=True))

    # ---- Configuration ----

    def set_epsilon(self, epsilon: Epsilon | float) -> MILP:
        if epsilon is None:
            raise LPException("epsilon must not be None")
        self._epsilons.epsilon = epsilon
        return self

    @property
    def epsilon(self) -> Epsilon | float:
        return self._epsilons.epsilon

    def set_c_epsilon(self, cepsilon: Epsilon | float) -> MILP:
        if cepsilon is None:
            raise LPException("c_epsilon must not be None")
        self._epsilons.cepsilon = cepsilon
        return self

    @property
    def c_epsilon(self) -> Epsilon | float:
        return self._epsilons.cepsilon

    def set_i_epsilon(self, iepsilon: Epsilon | float) -> MILP:
        if iepsilon is None:
            raise LPException("i_epsilon must not be None")
        self._epsilons.iepsilon = iepsilon
        return self

    @property
    def i_epsilon(self) -> Epsilon | float:
        return self._epsilons.iepsilon

    def set_num_max_iteration_for_single_simplex(self, num_max_iteration: int) -> MILP:
        if num_max_iteration <= 0:
            raise SimplexException("num_max_iteration must be positive")
        self._num_max_iteration = int(num_max_iteration)
        return self

    @property
    def num_max_iteration_for_single_simplex(self) -> int:
        return self._num_max_iteration

    def set_num_max_simplex(self, num_max_simplex: int) -> MILP:
        if num_max_simplex <= 0:
            raise ValueError(f"num_max_simplex must be positive: {num_max_simplex}")
        self._num_max_simplex = int(num_max_simplex)
        return self

    @property
    def num_max_simplex(self) -> int:
        return self._num_max_simplex

    def set_threads_number(self, threads: int | MILPThreadsNumber) -> MILP:
        if threads is None:
            raise LPException("threads must not be None")
        val = threads.threads if isinstance(threads, MILPThreadsNumber) else int(threads)
        if val <= 0:
            raise ValueError(f"threads must be positive: {val}")
        self._num_threads = val
        return self

    @property
    def threads_number(self) -> int:
        return self._num_threads

    def set_just_take_feasible_solution(self, flag: bool) -> MILP:
        self._just_take_feasible_solution = bool(flag)
        return self

    @property
    def just_take_feasible_solution(self) -> bool:
        return self._just_take_feasible_solution

    def set_strategy_profile(self, profile: StrategyProfile | str) -> MILP:
        if isinstance(profile, str):
            profile = StrategyProfile[profile.strip().upper()]
        if not isinstance(profile, StrategyProfile):
            raise TypeError(f"profile must be a StrategyProfile, got {type(profile).__name__}")
        self._strategy_profile = profile
        return self

    @property
    def strategy_profile(self) -> StrategyProfile:
        return self._strategy_profile

    def set_dynamic_adaptation(self, enabled: bool) -> MILP:
        self._dynamic_adaptation = bool(enabled)
        return self

    @property
    def dynamic_adaptation(self) -> bool:
        return self._dynamic_adaptation

    def set_extract_features(self, enabled: bool) -> MILP:
        self._extract_features = bool(enabled)
        return self

    def get_last_resolved_profile(self) -> StrategyProfile:
        return self._last_stats.resolved_profile if self._last_stats is not None else self._strategy_profile

    @property
    def last_resolved_profile(self) -> StrategyProfile:
        return self.get_last_resolved_profile()

    def get_last_model_features(self) -> np.ndarray | None:
        if self._last_stats is None or self._last_stats.model_features is None:
            return None
        return self._last_stats.model_features.copy()

    @property
    def last_model_features(self) -> np.ndarray | None:
        return self.get_last_model_features()

    @staticmethod
    def get_model_feature_names() -> tuple[str, ...]:
        return FEATURE_NAMES

    def set_title(self, title: str | None) -> MILP:
        self._title = title
        return self

    @property
    def title(self) -> str | None:
        return self._title

    @property
    def goal_type(self) -> GoalType:
        return self._original_problem.goal_type

    @property
    def stats(self) -> SolverStats | None:
        return self._last_stats

    # ---- Solving ----

    def _has_integer_or_semicont_or_sos(self) -> bool:
        for v in self._original_problem.variables:
            if v.var_type in (VarType.BINARY, VarType.INTEGER) or v.is_semicont:
                return True
        return self._original_problem.has_sos_groups

    def _resolve_effective_threads(self) -> int:
        requested = self._num_threads
        available_cpus = os.cpu_count() or 1
        platform_max = _platform_max_threads()
        if requested > platform_max:
            _logger.warning(
                "Requested %d threads, but on this platform (available CPUs: %d, engine cap: %d) "
                "at most %d threads will be used.",
                requested,
                available_cpus,
                MAX_PLATFORM_THREADS,
                platform_max,
            )
            return platform_max
        return max(1, requested)

    def resolve(self) -> SolutionType:
        """Solve the MILP problem via Branch-and-Cut and return SolutionType."""
        effective_threads = self._resolve_effective_threads()
        self._meta["threads"] = effective_threads
        self._meta["cepsilon"] = (
            self._epsilons.cepsilon.name
            if isinstance(self._epsilons.cepsilon, Epsilon)
            else str(self._epsilons.cepsilon)
        )

        if not self._has_integer_or_semicont_or_sos():
            raise LPException(
                "No integer, binary, semicontinuous, or SOS variables declared; use LP instead of MILP."
            )

        t0 = time.perf_counter()
        self._relaxed_solution = None
        self._optimal_solution = None
        self._type_solution = SolutionType.VUOTUM

        canonical_model = self._original_problem.to_mip_model(is_milp=True)
        config = SolverConfig.from_epsilons(
            epsilons=self._epsilons,
            num_threads=effective_threads,
            max_simplexes=self._num_max_simplex,
            max_lp_iterations=self._num_max_iteration,
            just_take_feasible=self._just_take_feasible_solution,
        )
        config.strategy_profile = self._strategy_profile
        config.enable_dynamic_adaptation = self._dynamic_adaptation
        config.extract_features = self._extract_features

        solver = BranchAndCutSolver(canonical_model, config)
        outcome: SolveOutcome = solver.solve()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self._last_stats = outcome.stats
        self._type_solution = outcome.status

        if outcome.relaxed_values is not None:
            self._relaxed_solution = Solution(
                SolutionType.OPTIMUM, self._original_problem, outcome.relaxed_values, is_feasible_solution=False
            )
        if outcome.incumbent_values is not None and self._type_solution in (
            SolutionType.OPTIMUM,
            SolutionType.FEASIBLE,
        ):
            feas_only = self._type_solution == SolutionType.FEASIBLE
            self._optimal_solution = Solution(
                self._type_solution,
                self._original_problem,
                outcome.incumbent_values,
                is_feasible_solution=feas_only,
            )

        self._meta["optimizationDuration"] = _format_duration(elapsed_ms)
        self._meta["numberOfSimplices"] = int(outcome.stats.lp_solves)
        self._meta["strategyProfile"] = outcome.stats.resolved_profile.name
        self._meta["dynamicAdaptation"] = bool(outcome.stats.dynamic_adaptation_enabled)
        return self._type_solution

    # Pythonic alias
    solve = resolve

    # ---- Solution accessors ----

    def get_relaxed_solution(self) -> Solution | None:
        return self._relaxed_solution

    @property
    def relaxed_solution(self) -> Solution | None:
        return self._relaxed_solution

    def get_solution(self) -> Solution:
        if self._optimal_solution is None:
            raise SolutionNotAvailableException(
                "No integer solution available (problem not solved or not feasible/optimal)"
            )
        return self._optimal_solution

    @property
    def solution(self) -> Solution:
        return self.get_solution()

    def get_values_solution(self) -> np.ndarray:
        return self.get_solution().values

    @property
    def values_solution(self) -> np.ndarray:
        return self.get_values_solution()

    def get_solution_as_json(self, *details: SolutionDetail) -> JsonSolution:
        self._meta["title"] = self._title
        solutions: list[Solution | None] = [None, None]
        if self._type_solution in (SolutionType.OPTIMAL, SolutionType.FEASIBLE):
            solutions = [self.get_solution(), self.get_relaxed_solution()]
        status = self._type_solution if self._type_solution is not None else SolutionType.VUOTUM
        return JsonSolution(
            self._meta,
            self._original_problem.goal_type,
            status,
            solutions,
            dual_solution=None,
            details=details,
        )
