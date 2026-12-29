"""Core enumerations for ssclab LP/MILP modeling and solving."""

from __future__ import annotations

from enum import Enum


class GoalType(Enum):
    """Optimization sense for the linear objective function (`MAX` or `MIN`)."""

    MAX = "max"
    MIN = "min"

    def __str__(self) -> str:
        return self.value


class ConsType(Enum):
    """Constraint relation or matrix-form variable/SOS declaration type.

    Linear row relations: `EQ` (`=`), `LE` (`<=`), `GE` (`>=`).
    Variable bounds and domain declarations: `UPPER`, `LOWER`, `INT`, `BIN`, `SEMICONT`.
    Special Ordered Set declarations: `SOS1`, `SOS1_BIN`, `SOS1_BIN_FORCE`,
    `SOS1_INT`, `SOS2`, `SOS2_BIN`, `SOS2_BIN_FORCE`, `SOS2_INT`.
    """

    EQ = "eq"
    LE = "le"
    GE = "ge"
    INT = "integer"
    BIN = "binary"
    UPPER = "upper"
    LOWER = "lower"
    SEMICONT = "semicont"
    SOS1 = "sos1"
    SOS1_BIN = "sos1:bin"
    SOS1_BIN_FORCE = "sos1:bin:force"
    SOS1_INT = "sos1:int"
    SOS2 = "sos2"
    SOS2_BIN = "sos2:bin"
    SOS2_BIN_FORCE = "sos2:bin:force"
    SOS2_INT = "sos2:int"

    @property
    def is_sos(self) -> bool:
        """Whether this `ConsType` represents an SOS1 or SOS2 declaration."""
        return self in (
            ConsType.SOS1,
            ConsType.SOS1_BIN,
            ConsType.SOS1_BIN_FORCE,
            ConsType.SOS1_INT,
            ConsType.SOS2,
            ConsType.SOS2_BIN,
            ConsType.SOS2_BIN_FORCE,
            ConsType.SOS2_INT,
        )

    def __str__(self) -> str:
        return self.value


class VarType(Enum):
    """Decision variable domain type (`REAL`, `INTEGER`, or `BINARY`)."""

    REAL = "continuous"
    INTEGER = "integer"
    BINARY = "binary"

    def __str__(self) -> str:
        return self.value


class SosType(Enum):
    """Special Ordered Set (`SOS1` / `SOS2`) group variant.

    - `SOS1*`: at most one variable in the group may be nonzero.
    - `SOS2*`: at most two adjacent variables in the group may be nonzero.
    - `*_BIN`: member variables are binary (`{0, 1}`).
    - `*_BIN_FORCE`: binary members with exact sum (`1` for SOS1, `2` for SOS2).
    - `*_INT`: member variables are general integers.
    """

    SOS1 = "sos1"
    SOS1_BIN = "sos1:bin"
    SOS1_BIN_FORCE = "sos1:bin:force"
    SOS1_INT = "sos1:int"
    SOS2 = "sos2"
    SOS2_BIN = "sos2:bin"
    SOS2_BIN_FORCE = "sos2:bin:force"
    SOS2_INT = "sos2:int"

    @property
    def order(self) -> int:
        """SOS order: `1` for SOS1 variants, `2` for SOS2 variants."""
        return 1 if self.name.startswith("SOS1") else 2

    @property
    def is_forced(self) -> bool:
        """Whether the SOS group enforces an exact unit/pair sum (`*_FORCE`)."""
        return self in (SosType.SOS1_BIN_FORCE, SosType.SOS2_BIN_FORCE)

    @property
    def is_binary(self) -> bool:
        """Whether member variables are restricted to `{0, 1}`."""
        return self in (
            SosType.SOS1_BIN,
            SosType.SOS1_BIN_FORCE,
            SosType.SOS2_BIN,
            SosType.SOS2_BIN_FORCE,
        )

    @property
    def is_integer(self) -> bool:
        """Whether member variables are restricted to general integer values (`*_INT`)."""
        return self in (SosType.SOS1_INT, SosType.SOS2_INT)


class SolutionType(Enum):
    """Termination status returned by `LP.resolve()` and `MILP.resolve()`.

    Includes both classical SSC names (`OPTIMUM`, `VUOTUM`, `ILLIMITATUM`,
    `MAX_ITERATIUM`, `MAX_NUM_SIMPLEX`, `FEASIBLE`) and standard English aliases
    (`OPTIMAL`, `INFEASIBLE`, `UNBOUNDED`, `UNLIMITED`, `MAX_ITERATIONS`).
    """

    OPTIMUM = "optimal solution"
    ILLIMITATUM = "Solution unlimited/optimal unlimited"
    MAX_ITERATIUM = "Reached the maximum number of iterations"
    MAX_NUM_SIMPLEX = "reached the maximum number of simplex"
    VUOTUM = "no Solutions / Empty"
    FEASIBLE = "Feasible solution"

    # Standard aliases matching Java SolutionType static constants
    OPTIMAL = OPTIMUM
    INFEASIBLE = VUOTUM
    UNBOUNDED = ILLIMITATUM
    UNLIMITED = ILLIMITATUM
    MAX_ITERATIONS = MAX_ITERATIUM

    def __str__(self) -> str:
        return self.value


class StrategyProfile(Enum):
    """Algorithmic search strategy profiles for the Branch-and-Cut MILP solver.

    Profiles adjust only algorithmic knobs (cuts, probing, strong branching,
    plunging, RINS frequency, and node selection balance); numerical tolerances
    are never modified.
    """

    AUTO = "AUTO"
    BALANCED = "BALANCED"
    CUTS_HEAVY = "CUTS_HEAVY"
    PRIMAL_HEURISTIC = "PRIMAL_HEURISTIC"
    FAST_BRANCH = "FAST_BRANCH"
    STRONG_BRANCH_DEEP = "STRONG_BRANCH_DEEP"

    def __str__(self) -> str:
        return self.value


class FormatType(Enum):
    """Input problem format selector."""

    TEXT = "text"
    MPS = "mps"
    JSON = "json"


class SolutionDetail(Enum):
    """Optional sections to include in JSON solution output."""

    INCLUDE_BOUNDS = "bounds"
    INCLUDE_RELAXED = "relaxed"
    INCLUDE_CONSTRAINT = "constraint"
    INCLUDE_META = "meta"
    INCLUDE_TYPEVAR = "typevar"
    INCLUDE_DUAL_SOLUTION = "dual_solution"


class Epsilon(Enum):
    """Predefined numerical tolerance presets (matching Java EPSILON)."""

    ZERO = 0.0
    _1E_M16 = 1e-16
    _1E_M15 = 1e-15
    _1E_M14 = 1e-14
    _1E_M13 = 1e-13
    _1E_M12 = 1e-12
    _1E_M11 = 1e-11
    _1E_M10 = 1e-10
    _1E_M9 = 1e-9
    _1E_M8 = 1e-8
    _1E_M7 = 1e-7
    _1E_M6 = 1e-6
    _1E_M5 = 1e-5
    _1E_M4 = 1e-4
    _1E_M3 = 1e-3
    _1E_M2 = 1e-2

    # Java-familiar alias
    _ZERO = ZERO

    @property
    def numeric_value(self) -> float:
        """Floating-point value of this tolerance preset."""
        return float(self.value)


# Alias for Java-familiar naming
EPSILON = Epsilon
