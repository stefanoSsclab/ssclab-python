"""Public Linear Programming (LP) solver facade."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Iterable, Sequence, overload
import numpy as np

from ._core.lp_solver import LpOutcome, LpSolver
from .config import Epsilons, SolverConfig, SolverStats
from .exceptions import LPException, SolutionNotAvailableException
from .io.json_parser import JsonProblem, parse_json_problem
from .io.mps_parser import parse_mps_problem
from .io.problem_builder import build_from_constraints
from .io.text_parser import parse_text_problem
from .model import (
    Constraint,
    LinearObjectiveFunction,
    ListConstraints,
    PLProblem,
)
from .solution import DualSolution, JsonSolution, Solution
from .types import (
    Epsilon,
    FormatType,
    GoalType,
    SolutionDetail,
    SolutionType,
)


def _format_duration(elapsed_ms: float) -> str:
    total_ms = int(round(elapsed_ms))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


class LP:
    """Modern Linear Programming (LP) solver backed by sparse matrices, LP presolve,
    optional Ruiz equilibration scaling, and bounded-variable Revised Dual Simplex
    in Cython (Sparse LU with Markowitz ordering, PFI eta updates, DSE, BFRT, Harris).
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
                self._init_from_problem(parse_json_problem(src, is_milp=False))
                return
            if isinstance(src, Path):
                self._init_from_problem(parse_text_problem(src, is_milp=False))
                return
            if isinstance(src, str):
                self._init_from_problem(parse_text_problem(src, is_milp=False))
                return
            if isinstance(src, Sequence):
                self._init_from_problem(parse_text_problem(src, is_milp=False))
                return
            raise TypeError(f"Unsupported input type for LP: {type(src).__name__}")

        if len(args) == 2 and not kwargs:
            first, second = args
            if isinstance(second, FormatType):
                if first is None:
                    raise LPException("Problem input must not be None")
                if second == FormatType.MPS:
                    self._init_from_problem(parse_mps_problem(first, is_milp=False))
                    return
                if second == FormatType.TEXT:
                    self._init_from_problem(parse_text_problem(first, is_milp=False))
                    return
                if second == FormatType.JSON:
                    self._init_from_problem(parse_json_problem(first, is_milp=False))
                    return
                raise LPException(f"Unsupported FormatType: {second}")
            if isinstance(first, LinearObjectiveFunction):
                if second is None:
                    raise LPException("Constraints must not be None")
                cons_list = second.constraints if isinstance(second, ListConstraints) else list(second)
                self._init_from_problem(build_from_constraints(first, cons_list, is_milp=False))
                return
            if first is None:
                raise LPException("First argument must not be None")
            raise TypeError(
                f"Unsupported arguments for LP: ({type(first).__name__}, {type(second).__name__})"
            )

        raise TypeError("Invalid arguments for LP(...). Use a supported signature or LP.from_*() factories.")

    def _init_from_problem(self, problem: PLProblem) -> None:
        self._original_problem: PLProblem = problem
        self._target: GoalType = problem.goal_type
        self._epsilons: Epsilons = Epsilons()
        self._meta: dict[str, Any] = {}
        self._num_max_iteration: int = 100_000_000
        self._just_take_feasible_solution: bool = False
        self._type_solution: SolutionType | None = None
        self._solution: Solution | None = None
        self._dual_solution: DualSolution | None = None
        self._title: str | None = None
        self._last_stats: SolverStats | None = None

    # ---- Named constructors (Pythonic factories) ----

    @classmethod
    def _from_problem(cls, problem: PLProblem) -> LP:
        return cls(_problem=problem)

    @classmethod
    def from_text(cls, text_or_lines: str | Iterable[str]) -> LP:
        """Create an LP from a text formulation string or iterable of lines."""
        if text_or_lines is None:
            raise LPException("text_or_lines must not be None")
        return cls._from_problem(parse_text_problem(text_or_lines, is_milp=False))

    @classmethod
    def from_file(cls, path: str | Path) -> LP:
        """Create an LP from a text formulation file."""
        if path is None:
            raise LPException("path must not be None")
        return cls._from_problem(parse_text_problem(Path(path), is_milp=False))

    @classmethod
    def from_mps(cls, mps_text: str) -> LP:
        """Create an LP from an MPS formulation string."""
        if mps_text is None:
            raise LPException("mps_text must not be None")
        return cls._from_problem(parse_mps_problem(mps_text, is_milp=False))

    @classmethod
    def from_mps_file(cls, path: str | Path) -> LP:
        """Create an LP from an MPS file."""
        if path is None:
            raise LPException("path must not be None")
        return cls._from_problem(parse_mps_problem(Path(path), is_milp=False))

    @classmethod
    def from_json(cls, source: JsonProblem | str | Path | dict[str, Any]) -> LP:
        """Create an LP from a JSON string, file Path, dict, or JsonProblem."""
        if source is None:
            raise LPException("JSON source must not be None")
        return cls._from_problem(parse_json_problem(source, is_milp=False))

    @classmethod
    def from_constraints(
        cls,
        fo: LinearObjectiveFunction,
        constraints: Sequence[Constraint] | ListConstraints,
    ) -> LP:
        """Create an LP from matrix-form objective function and constraints."""
        if fo is None:
            raise LPException("LinearObjectiveFunction must not be None")
        if constraints is None:
            raise LPException("Constraints must not be None")
        cons_list = constraints.constraints if isinstance(constraints, ListConstraints) else list(constraints)
        return cls._from_problem(build_from_constraints(fo, cons_list, is_milp=False))

    # ---- Configuration ----

    def set_epsilon(self, epsilon: Epsilon | float) -> LP:
        if epsilon is None:
            raise LPException("epsilon must not be None")
        self._epsilons.epsilon = epsilon
        return self

    @property
    def epsilon(self) -> Epsilon | float:
        return self._epsilons.epsilon

    def set_c_epsilon(self, epsilon: Epsilon | float) -> LP:
        if epsilon is None:
            raise LPException("c_epsilon must not be None")
        self._epsilons.cepsilon = epsilon
        return self

    @property
    def c_epsilon(self) -> Epsilon | float:
        return self._epsilons.cepsilon

    def set_num_max_iteration(self, num_max_iteration: int) -> LP:
        if num_max_iteration <= 0:
            raise LPException("num_max_iteration must be a positive integer")
        self._num_max_iteration = int(num_max_iteration)
        return self

    @property
    def num_max_iteration(self) -> int:
        return self._num_max_iteration

    def set_just_take_feasible_solution(self, flag: bool) -> LP:
        self._just_take_feasible_solution = bool(flag)
        return self

    @property
    def just_take_feasible_solution(self) -> bool:
        return self._just_take_feasible_solution

    def set_title(self, title: str | None) -> LP:
        self._title = title
        return self

    @property
    def title(self) -> str | None:
        return self._title

    @property
    def goal_type(self) -> GoalType:
        return self._target

    @property
    def stats(self) -> SolverStats | None:
        return self._last_stats

    # ---- Solving ----

    def resolve(self) -> SolutionType:
        """Solve the LP problem and return the resulting SolutionType."""
        self._meta["threads"] = 1
        self._meta["cepsilon"] = (
            self._epsilons.cepsilon.name
            if isinstance(self._epsilons.cepsilon, Epsilon)
            else str(self._epsilons.cepsilon)
        )

        t0 = time.perf_counter()
        self._solution = None
        self._dual_solution = None
        self._type_solution = SolutionType.VUOTUM

        max_iter = min(self._num_max_iteration, 2_147_483_647)
        canonical_model = self._original_problem.to_mip_model(is_milp=False)
        config = SolverConfig.from_epsilons(
            epsilons=self._epsilons,
            num_threads=1,
            max_simplexes=1,
            max_lp_iterations=max_iter,
            just_take_feasible=self._just_take_feasible_solution,
        )

        solver = LpSolver(canonical_model, config)
        outcome: LpOutcome = solver.solve()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self._last_stats = outcome.stats
        self._type_solution = outcome.status

        if (
            self._type_solution in (SolutionType.OPTIMUM, SolutionType.FEASIBLE)
            and outcome.solution_values is not None
        ):
            self._solution = Solution(
                self._type_solution,
                self._original_problem,
                outcome.solution_values,
                is_feasible_solution=self._just_take_feasible_solution,
            )
            if (
                self._type_solution == SolutionType.OPTIMUM
                and not self._just_take_feasible_solution
                and outcome.dual_values is not None
                and outcome.reduced_costs is not None
            ):
                self._dual_solution = DualSolution(
                    self._type_solution,
                    self._original_problem,
                    outcome.solution_values,
                    outcome.dual_values,
                    outcome.reduced_costs,
                )

        self._meta["iterationsLP"] = outcome.iterations
        self._meta["optimizationDuration"] = _format_duration(elapsed_ms)
        if self._type_solution in (SolutionType.OPTIMUM, SolutionType.FEASIBLE):
            self._meta["averageError"] = outcome.mean_error
            self._meta["maxError"] = outcome.max_error

        return self._type_solution

    # Pythonic alias
    solve = resolve

    # ---- Solution accessors ----

    def get_solution(self) -> Solution:
        if self._solution is None:
            raise SolutionNotAvailableException(
                "No primal solution available (problem not solved or not feasible/optimal)"
            )
        return self._solution

    @property
    def solution(self) -> Solution:
        return self.get_solution()

    def get_dual_solution(self) -> DualSolution:
        if self._dual_solution is None:
            raise SolutionNotAvailableException(
                "No dual solution available (problem not solved, non-optimal, or feasible-only mode)"
            )
        return self._dual_solution

    @property
    def dual_solution(self) -> DualSolution:
        return self.get_dual_solution()

    def get_values_solution(self) -> np.ndarray:
        return self.get_solution().values

    @property
    def values_solution(self) -> np.ndarray:
        return self.get_values_solution()

    def get_solution_as_json(self, *details: SolutionDetail) -> JsonSolution:
        self._meta["title"] = self._title
        solutions: list[Solution | None] = [None]
        if self._type_solution in (SolutionType.OPTIMAL, SolutionType.FEASIBLE):
            solutions = [self.get_solution()]
        status = self._type_solution if self._type_solution is not None else SolutionType.VUOTUM
        return JsonSolution(
            self._meta,
            self._target,
            status,
            solutions,
            dual_solution=self._dual_solution,
            details=details,
        )
