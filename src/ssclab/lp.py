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
    """Linear Programming (LP) solver for continuous optimization problems.

    Solves linear programs of the form:

    ```text
    min / max  c^T x
    subject to A x (<=, >=, =) b
               l <= x <= u
    ```

    Backed by sparse CSR/CSC linear algebra, LP presolve, optional Ruiz
    equilibration scaling, and bounded-variable Revised Dual Simplex in
    Cython (Sparse Markowitz LU factorization, PFI eta updates, Dual Steepest
    Edge pricing, Bound-Flipping Ratio Test, and Harris ratio test).

    Problems can be constructed directly via the overloaded constructor or
    using the explicit factory methods (`from_text`, `from_file`, `from_mps`,
    `from_mps_file`, `from_json`, `from_constraints`).

    Attributes:
        NaN: Convenience `math.nan` constant used as a placeholder RHS in
            matrix-form bound declarations (`ConsType.UPPER`, `ConsType.LOWER`).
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
        """Initialize an LP problem from text, file path, MPS, JSON, or matrix form.

        Supported call patterns:
            - `LP(text_or_lines)` — algebraic text formulation (string or sequence of lines).
            - `LP(path)` — path to an algebraic text formulation file.
            - `LP(source, fmt)` — string or `Path` parsed according to `FormatType` (`TEXT`, `MPS`, or `JSON`).
            - `LP(fo, constraints)` — matrix formulation from `LinearObjectiveFunction` and constraints.
            - `LP(json_problem)` — `JsonProblem` wrapper.

        Raises:
            LPException: If a required input argument is `None` or the formulation is invalid.
            ParseException: If the text, MPS, or JSON input contains syntax errors.
            TypeError: If the argument types do not match any supported overload.
        """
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
        self._num_max_iteration: int = 20_000_000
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
        """Create an LP from an algebraic text formulation.

        Supports objective declarations (`min:` / `max:`), named or unnamed
        linear constraints, double-sided inequalities (`a <= expr <= b`),
        bracketed arithmetic expressions, inline variable bounds, and wildcards.

        Args:
            text_or_lines: Algebraic LP model as a single multi-line string or
                an iterable of lines.

        Returns:
            A configured `LP` solver instance ready to be solved.

        Raises:
            LPException: If `text_or_lines` is `None`.
            ParseException: If the text formulation has syntax errors.
        """
        if text_or_lines is None:
            raise LPException("text_or_lines must not be None")
        return cls._from_problem(parse_text_problem(text_or_lines, is_milp=False))

    @classmethod
    def from_file(cls, path: str | Path) -> LP:
        """Create an LP from a text file containing an algebraic formulation.

        Args:
            path: Path to the UTF-8 text file.

        Returns:
            A configured `LP` solver instance.

        Raises:
            LPException: If `path` is `None`.
            ParseException: If the file cannot be parsed.
        """
        if path is None:
            raise LPException("path must not be None")
        return cls._from_problem(parse_text_problem(Path(path), is_milp=False))

    @classmethod
    def from_mps(cls, mps_text: str) -> LP:
        """Create an LP from an MPS (Mathematical Programming System) string.

        Supports fixed- and free-format MPS with `OBJSENSE`, `ROWS`, `COLUMNS`,
        `RHS`, `RANGES`, and `BOUNDS` sections.

        Args:
            mps_text: Full MPS formulation as a string.

        Returns:
            A configured `LP` solver instance.

        Raises:
            LPException: If `mps_text` is `None`.
            ParseException: If the MPS content is malformed.
        """
        if mps_text is None:
            raise LPException("mps_text must not be None")
        return cls._from_problem(parse_mps_problem(mps_text, is_milp=False))

    @classmethod
    def from_mps_file(cls, path: str | Path) -> LP:
        """Create an LP from an MPS file on disk.

        Args:
            path: Path to the `.mps` file.

        Returns:
            A configured `LP` solver instance.

        Raises:
            LPException: If `path` is `None`.
            ParseException: If the MPS file is malformed.
        """
        if path is None:
            raise LPException("path must not be None")
        return cls._from_problem(parse_mps_problem(Path(path), is_milp=False))

    @classmethod
    def from_json(cls, source: JsonProblem | str | Path | dict[str, Any]) -> LP:
        """Create an LP from a JSON problem specification.

        Args:
            source: A `JsonProblem`, raw JSON string, path to a `.json` file,
                or already-parsed Python `dict`.

        Returns:
            A configured `LP` solver instance.

        Raises:
            LPException: If `source` is `None`.
            ParseException: If the JSON document is syntactically or structurally invalid.
        """
        if source is None:
            raise LPException("JSON source must not be None")
        return cls._from_problem(parse_json_problem(source, is_milp=False))

    @classmethod
    def from_constraints(
        cls,
        fo: LinearObjectiveFunction,
        constraints: Sequence[Constraint] | ListConstraints,
    ) -> LP:
        """Create an LP from matrix-form objective and constraint objects.

        Args:
            fo: Linear objective function (`c` vector and `GoalType.MIN` / `GoalType.MAX`).
            constraints: Sequence or `ListConstraints` containing linear constraints
                and optional bound declarations (`ConsType.UPPER`, `ConsType.LOWER`).

        Returns:
            A configured `LP` solver instance.

        Raises:
            LPException: If `fo` or `constraints` is `None` or dimensions are inconsistent.
        """
        if fo is None:
            raise LPException("LinearObjectiveFunction must not be None")
        if constraints is None:
            raise LPException("Constraints must not be None")
        cons_list = constraints.constraints if isinstance(constraints, ListConstraints) else list(constraints)
        return cls._from_problem(build_from_constraints(fo, cons_list, is_milp=False))

    # ---- Configuration ----

    def set_epsilon(self, epsilon: Epsilon | float) -> LP:
        """Set the core numerical tolerance used by the simplex solver.

        Controls primal and dual feasibility tolerances during simplex iterations.

        Args:
            epsilon: Tolerance preset (`Epsilon`) or positive floating-point value.

        Returns:
            `self` for fluent method chaining.

        Raises:
            LPException: If `epsilon` is `None`.
        """
        if epsilon is None:
            raise LPException("epsilon must not be None")
        self._epsilons.epsilon = epsilon
        return self

    @property
    def epsilon(self) -> Epsilon | float:
        """Core simplex numerical tolerance."""
        return self._epsilons.epsilon

    def set_c_epsilon(self, epsilon: Epsilon | float) -> LP:
        """Set the post-solve constraint feasibility verification tolerance.

        Args:
            epsilon: Tolerance preset (`Epsilon`) or positive floating-point value.

        Returns:
            `self` for fluent method chaining.

        Raises:
            LPException: If `epsilon` is `None`.
        """
        if epsilon is None:
            raise LPException("c_epsilon must not be None")
        self._epsilons.cepsilon = epsilon
        return self

    @property
    def c_epsilon(self) -> Epsilon | float:
        """Post-solve constraint feasibility verification tolerance."""
        return self._epsilons.cepsilon

    def set_num_max_iteration(self, num_max_iteration: int) -> LP:
        """Set the maximum number of simplex iterations allowed before terminating.

        Args:
            num_max_iteration: Positive integer iteration limit.

        Returns:
            `self` for fluent method chaining.

        Raises:
            LPException: If `num_max_iteration` is not positive.
        """
        if num_max_iteration <= 0:
            raise LPException("num_max_iteration must be a positive integer")
        self._num_max_iteration = int(num_max_iteration)
        return self

    @property
    def num_max_iteration(self) -> int:
        """Maximum number of simplex iterations allowed."""
        return self._num_max_iteration

    def set_just_take_feasible_solution(self, flag: bool) -> LP:
        """Stop as soon as any primal-feasible basic solution is found (Phase I only).

        When enabled, the solver returns `SolutionType.FEASIBLE` upon finding a
        feasible point without optimizing the objective function, and no dual
        solution is computed.

        Args:
            flag: `True` to stop at the first feasible solution; `False` to optimize.

        Returns:
            `self` for fluent method chaining.
        """
        self._just_take_feasible_solution = bool(flag)
        return self

    @property
    def just_take_feasible_solution(self) -> bool:
        """Whether the solver stops at the first feasible solution instead of optimizing."""
        return self._just_take_feasible_solution

    def set_title(self, title: str | None) -> LP:
        """Assign an optional human-readable title included in JSON metadata output.

        Args:
            title: Problem title, or `None` to clear it.

        Returns:
            `self` for fluent method chaining.
        """
        self._title = title
        return self

    @property
    def title(self) -> str | None:
        """Optional problem title used in JSON solution metadata."""
        return self._title

    @property
    def goal_type(self) -> GoalType:
        """Optimization sense of the problem (`GoalType.MIN` or `GoalType.MAX`)."""
        return self._target

    @property
    def stats(self) -> SolverStats | None:
        """Diagnostic statistics from the most recent solve, or `None` if not yet solved."""
        return self._last_stats

    # ---- Solving ----

    def resolve(self) -> SolutionType:
        """Solve the LP problem using the Revised Dual Simplex engine.

        Populates the primal solution (when optimal or feasible), the exact
        original-space dual solution (when optimal), and `stats`.

        Returns:
            Termination status as a `SolutionType` (`OPTIMAL`, `INFEASIBLE`,
            `UNBOUNDED`, `FEASIBLE`, or `MAX_ITERATIONS`).
        """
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
        """Return the primal solution from the last solve.

        Returns:
            The primal `Solution` containing optimal variable values and
            evaluated constraints.

        Raises:
            SolutionNotAvailableException: If the problem has not been solved
                or did not terminate with an optimal or feasible solution.
        """
        if self._solution is None:
            raise SolutionNotAvailableException(
                "No primal solution available (problem not solved or not feasible/optimal)"
            )
        return self._solution

    @property
    def solution(self) -> Solution:
        """Primal solution from the last solve (property alias for `get_solution`)."""
        return self.get_solution()

    def get_dual_solution(self) -> DualSolution:
        """Return the dual solution in the coordinate space of the original LP.

        Provides shadow prices (dual multipliers), reduced costs, dual
        objective value (verifying strong duality), and dual constraints.

        Returns:
            The `DualSolution` associated with the optimal primal solution.

        Raises:
            SolutionNotAvailableException: If the problem has not been solved,
                is not optimal, or was solved in feasible-only mode.
        """
        if self._dual_solution is None:
            raise SolutionNotAvailableException(
                "No dual solution available (problem not solved, non-optimal, or feasible-only mode)"
            )
        return self._dual_solution

    @property
    def dual_solution(self) -> DualSolution:
        """Dual solution from the last optimal solve (property alias for `get_dual_solution`)."""
        return self.get_dual_solution()

    def get_values_solution(self) -> np.ndarray:
        """Return the optimal primal decision variable values as a 1-D NumPy array.

        Returns:
            Array of `float64` values ordered as the problem variables.

        Raises:
            SolutionNotAvailableException: If no primal solution is available.
        """
        return self.get_solution().values

    @property
    def values_solution(self) -> np.ndarray:
        """Optimal primal variable values as a 1-D `float64` NumPy array."""
        return self.get_values_solution()

    def get_solution_as_json(self, *details: SolutionDetail) -> JsonSolution:
        """Build a structured JSON representation of the LP solve result.

        Args:
            *details: Optional `SolutionDetail` flags controlling which extra
                sections are included (e.g., `INCLUDE_META`, `INCLUDE_BOUNDS`,
                `INCLUDE_CONSTRAINT`, `INCLUDE_DUAL_SOLUTION`).

        Returns:
            A `JsonSolution` builder that can be formatted, converted to `dict`
            or JSON string, or saved to a file.
        """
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
