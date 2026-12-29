"""LP/MILP problem representation: public model classes, PLProblem, and canonical MipModel."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, Sequence
import numpy as np

from .config import SolverConfig
from .exceptions import LPException
from .types import ConsType, GoalType, SosType, VarType


# Internal MipModel variable type codes (int8 for Cython interop)
VAR_CONTINUOUS = 0
VAR_INTEGER = 1
VAR_BINARY = 2

SOS_TYPE_1 = 1
SOS_TYPE_2 = 2


@dataclass
class Variable:
    """Decision variable metadata, bounds, domain type, and optimal value.

    Attributes:
        name: Variable identifier (e.g., `"x1"`, `"X1"`).
        var_type: Domain type (`VarType.REAL`, `VarType.INTEGER`, or `VarType.BINARY`).
        lower: Lower bound (`0.0` by default; `-math.inf` if unbounded below).
        upper: Upper bound (`math.inf` by default).
        is_free: `True` if the variable is unbounded below (`lower == -math.inf`).
        value: Numerical value assigned to the variable in a solved `Solution`.
        is_semicont: `True` if the variable is semi-continuous (`x == 0` or
            `lower_semicont <= x <= upper_semicont`).
        lower_semicont: Strictly positive lower bound of the active semi-continuous interval.
        upper_semicont: Upper bound of the active semi-continuous interval.
    """

    name: str = ""
    var_type: VarType = VarType.REAL
    lower: float = 0.0
    upper: float = math.inf
    is_free: bool = False
    value: float = 0.0
    _is_lower_modified: bool = field(default=False, repr=False)
    is_semicont: bool = False
    lower_semicont: float = 0.0
    upper_semicont: float = math.inf

    @property
    def is_upper_infinite(self) -> bool:
        """Whether the upper bound is infinite."""
        return math.isinf(self.upper)

    @property
    def is_lower_infinite(self) -> bool:
        """Whether the lower bound is infinite."""
        return math.isinf(self.lower)

    def reset_upper_lower(self) -> None:
        """Reset variable bounds to the standard LP default `[0, +inf)`."""
        self.lower = 0.0
        self.upper = math.inf
        self.is_free = False
        self._is_lower_modified = False

    def reset_lower(self) -> None:
        """Reset only the lower bound to `0.0` and clear the free-variable flag."""
        self.lower = 0.0
        self.is_free = False
        self._is_lower_modified = False

    def set_lower(self, lower: float | None) -> None:
        """Set the variable lower bound.

        Args:
            lower: Finite lower bound, or `None` / `math.nan` for `-math.inf` (unbounded below).
        """
        if lower is None or math.isnan(lower):
            self.lower = -math.inf
        else:
            self.lower = float(lower)
        self._is_lower_modified = True

    def set_upper(self, upper: float | None) -> None:
        """Set the variable upper bound.

        Args:
            upper: Finite upper bound, or `None` / `math.nan` for `+math.inf` (unbounded above).
        """
        if upper is None or math.isnan(upper):
            self.upper = math.inf
        else:
            self.upper = float(upper)

    def configure_free(self) -> None:
        """Validate bound consistency and finalize the `is_free` flag.

        If no explicit lower bound was set and `upper < 0`, the lower bound is
        extended to `-math.inf`.

        Raises:
            LPException: If `lower > upper`.
        """
        if self._is_lower_modified:
            if self.lower > self.upper:
                raise LPException(
                    f"Invalid variable bounds for '{self.name}': lower ({self.lower}) > upper ({self.upper})"
                )
        else:
            if self.upper < 0.0:
                self.lower = -math.inf
        if math.isinf(self.lower):
            self.is_free = True

    def clone(self) -> Variable:
        """Return an independent copy of this `Variable`."""
        return Variable(
            name=self.name,
            var_type=self.var_type,
            lower=self.lower,
            upper=self.upper,
            is_free=self.is_free,
            value=self.value,
            _is_lower_modified=self._is_lower_modified,
            is_semicont=self.is_semicont,
            lower_semicont=self.lower_semicont,
            upper_semicont=self.upper_semicont,
        )


class LinearObjectiveFunction:
    """Linear objective function `c^T x` with optimization sense (`MIN` or `MAX`).

    Attributes:
        goal_type: Optimization sense (`GoalType.MIN` or `GoalType.MAX`).
        c: 1-D `float64` NumPy array of objective coefficients.
    """

    def __init__(self, coefficients: Sequence[float] | np.ndarray, goal_type: GoalType) -> None:
        """Initialize a linear objective function.

        Args:
            coefficients: 1-D sequence or NumPy array of objective coefficients `c`.
            goal_type: Optimization sense (`GoalType.MAX` or `GoalType.MIN`).

        Raises:
            LPException: If `coefficients` is `None`, not 1-D, or `goal_type` is invalid.
        """
        if goal_type is None or not isinstance(goal_type, GoalType):
            raise LPException("GoalType must be GoalType.MAX or GoalType.MIN")
        if coefficients is None:
            raise LPException("Objective coefficients must not be None")
        self.goal_type: GoalType = goal_type
        self.c: np.ndarray = np.asarray(coefficients, dtype=np.float64).copy()
        if self.c.ndim != 1:
            raise LPException("Objective coefficients must be a 1-D vector")

    @property
    def type(self) -> GoalType:
        """Optimization sense (`GoalType.MIN` or `GoalType.MAX`)."""
        return self.goal_type


class Constraint:
    """Matrix-form linear constraint, variable bound, integrality, or SOS declaration.

    Represents a row `a^T x <rel> rhs` for standard linear constraints (`LE`,
    `GE`, `EQ`), or a vector-encoded declaration for variable bounds (`UPPER`,
    `LOWER`), domain types (`INT`, `BIN`, `SEMICONT`), and Special Ordered Sets
    (`SOS1*`, `SOS2*`) where `rhs` is typically `math.nan`.

    Attributes:
        a: 1-D `float64` NumPy array of coefficients (or bound/weight entries).
        rel: Relation or declaration type (`ConsType`).
        rhs: Right-hand side scalar (`math.nan` for non-row declarations).
        name: Optional constraint name.
    """

    def __init__(
        self,
        a: Sequence[float] | np.ndarray,
        rel: ConsType,
        rhs: float,
        name: str | None = None,
    ) -> None:
        """Initialize a matrix-form constraint or declaration.

        Args:
            a: 1-D sequence or array of coefficients (one entry per decision variable).
            rel: Constraint relation or declaration type (`ConsType`).
            rhs: Right-hand side value (use `math.nan` or `LP.NaN` for bound/type/SOS rows).
            name: Optional constraint identifier used in solution reporting.

        Raises:
            LPException: If `a` is `None`, not 1-D, or `rel` is not a `ConsType`.
        """
        if a is None:
            raise LPException("Constraint LHS coefficients must not be None")
        if rel is None or not isinstance(rel, ConsType):
            raise LPException("Constraint relation must be a ConsType")
        self.a: np.ndarray = np.asarray(a, dtype=np.float64).copy()
        if self.a.ndim != 1:
            raise LPException("Constraint LHS coefficients must be a 1-D vector")
        self.rel: ConsType = rel
        self.rhs: float = float(rhs)
        self.name: str | None = name


class ListConstraints:
    """Mutable collection of `Constraint` objects for matrix-form problem construction."""

    def __init__(self, constraints: Iterable[Constraint] | None = None) -> None:
        """Initialize an empty or pre-populated constraint list.

        Args:
            constraints: Optional iterable of initial `Constraint` instances.
        """
        self._items: list[Constraint] = list(constraints) if constraints is not None else []

    def add(self, constraint: Constraint) -> ListConstraints:
        """Append a `Constraint` to the list.

        Args:
            constraint: The constraint or declaration to add.

        Returns:
            `self` for fluent method chaining.
        """
        self._items.append(constraint)
        return self

    @property
    def constraints(self) -> list[Constraint]:
        """Underlying list of `Constraint` objects."""
        return self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, idx: int) -> Constraint:
        return self._items[idx]


@dataclass
class SosGroupVar:
    name: str
    index: int


@dataclass
class SosGroup:
    """Special Ordered Set (`SOS1` or `SOS2`) group of ordered variables in a `PLProblem`.

    In an `SOS1` group at most one variable may be nonzero; in an `SOS2` group
    at most two adjacent variables (in the order stored in `vars`) may be nonzero.

    Attributes:
        sos_type: SOS variant (`SosType`).
        vars: Ordered list of variable references participating in the SOS group.
    """

    sos_type: SosType
    vars: list[SosGroupVar] = field(default_factory=list)

    def add_var(self, name: str, index: int) -> None:
        """Append a variable to this SOS group in adjacency order.

        Args:
            name: Variable name.
            index: Zero-based column index in the parent `PLProblem`.
        """
        self.vars.append(SosGroupVar(name=name, index=index))

    def __len__(self) -> int:
        return len(self.vars)

    def clone(self) -> SosGroup:
        """Return a deep copy of this `SosGroup`."""
        return SosGroup(
            sos_type=self.sos_type,
            vars=[SosGroupVar(v.name, v.index) for v in self.vars],
        )


@dataclass
class InternalConstraint:
    """Normalized linear constraint (`EQ`, `LE`, or `GE`) stored inside `PLProblem`.

    Represents `ai^T x <rel> bi`.

    Attributes:
        ai: 1-D `float64` NumPy array of left-hand side coefficients.
        bi: Right-hand side scalar.
        rel: Relation type (`ConsType.EQ`, `ConsType.LE`, or `ConsType.GE`).
        name: Optional constraint name.
    """

    ai: np.ndarray
    bi: float
    rel: ConsType
    name: str | None = None

    def __init__(
        self,
        ai: Sequence[float] | np.ndarray,
        bi: float,
        rel: ConsType,
        name: str | None = None,
    ) -> None:
        """Initialize a normalized linear constraint.

        Args:
            ai: 1-D sequence or array of LHS coefficients.
            bi: Right-hand side scalar.
            rel: Must be `ConsType.EQ`, `ConsType.LE`, or `ConsType.GE`.
            name: Optional constraint name.

        Raises:
            LPException: If `rel` is not `EQ`, `LE`, or `GE`.
        """
        if rel not in (ConsType.EQ, ConsType.LE, ConsType.GE):
            raise LPException(f"InternalConstraint relation must be EQ, LE, or GE, got {rel}")
        self.ai = np.asarray(ai, dtype=np.float64).copy()
        self.bi = float(bi)
        self.rel = rel
        self.name = name

    def clone(self) -> InternalConstraint:
        """Return a deep copy of this `InternalConstraint`."""
        return InternalConstraint(self.ai.copy(), self.bi, self.rel, self.name)


class PLProblem:
    """Parsed high-level LP/MILP formulation in original user coordinates.

    Acts as the intermediate model produced by all parsers (text, MPS, JSON,
    matrix) before conversion to the canonical minimization `MipModel`.

    Attributes:
        variables: Ordered list of decision `Variable` definitions.
        c: 1-D `float64` NumPy array of original objective coefficients.
        goal_type: Optimization sense (`GoalType.MAX` or `GoalType.MIN`).
        constraints: List of normalized `InternalConstraint` rows.
        sos_groups: List of `SosGroup` declarations (for MILP models).
    """

    def __init__(self, num_vars: int, goal_type: GoalType = GoalType.MAX) -> None:
        """Initialize a `PLProblem` with `num_vars` default-named variables (`X1`, `X2`, ...).

        Args:
            num_vars: Number of decision variables.
            goal_type: Optimization sense (`GoalType.MAX` by default).
        """
        self.variables: list[Variable] = [Variable(name=f"X{j + 1}") for j in range(num_vars)]
        self.c: np.ndarray = np.zeros(num_vars, dtype=np.float64)
        self.goal_type: GoalType = goal_type
        self.constraints: list[InternalConstraint] = []
        self.sos_groups: list[SosGroup] = []

    @property
    def num_vars(self) -> int:
        """Number of decision variables in the formulation."""
        return len(self.variables)

    @property
    def num_constraints(self) -> int:
        """Number of linear constraints in the formulation."""
        return len(self.constraints)

    def set_var_name(self, index: int, name: str) -> None:
        """Rename the decision variable at `index`."""
        self.variables[index].name = name

    def set_obj_coeff(self, index: int, value: float) -> None:
        """Set the objective coefficient for variable `index`."""
        self.c[index] = float(value)

    def add_constraint(self, constraint: InternalConstraint) -> None:
        """Append a normalized `InternalConstraint` to the model."""
        self.constraints.append(constraint)

    def clone_variables(self) -> list[Variable]:
        """Return a list of cloned `Variable` objects."""
        return [v.clone() for v in self.variables]

    def configure_free(self) -> None:
        """Finalize bound consistency and free-variable flags for all variables."""
        for var in self.variables:
            var.configure_free()

    def configure_binary(self) -> None:
        """Enforce `[0, 1]` bounds on all variables marked `VarType.BINARY`."""
        for var in self.variables:
            if var.var_type == VarType.BINARY:
                var.set_upper(1.0)
                var.set_lower(0.0)

    def configure_semicont(self) -> None:
        """Validate and normalize bounds for all semi-continuous variables.

        Raises:
            LPException: If a semi-continuous variable has non-positive bounds
                or an active interval containing zero.
        """
        for var in self.variables:
            if var.is_semicont:
                upper = var.upper
                lower = var.lower
                var.reset_lower()
                var.upper_semicont = upper
                var.lower_semicont = lower

                if lower == 0.0 or upper == 0.0:
                    raise LPException(
                        f"Semicontinuous variable '{var.name}' cannot have zero bound (lower={lower}, upper={upper})"
                    )
                if lower <= 0.0 or upper <= 0.0:
                    raise LPException(
                        f"Semicontinuous variable '{var.name}' must have positive bounds (lower={lower}, upper={upper})"
                    )
                if (math.isinf(lower) or lower <= 0.0) and (math.isinf(upper) or upper >= 0.0):
                    raise LPException(
                        f"Semicontinuous variable '{var.name}' interval cannot contain zero"
                    )

    @property
    def has_sos_groups(self) -> bool:
        """Whether the formulation contains at least one SOS1/SOS2 group."""
        return len(self.sos_groups) > 0

    def to_mip_model(self, is_milp: bool = False) -> MipModel:
        """Convert this `PLProblem` into the canonical minimization `MipModel`.

        Maximization objectives are negated internally while recording
        `maximize=True` so objective values can be mapped back cleanly.

        Args:
            is_milp: When `True`, preserves integer, binary, semi-continuous,
                and SOS constraints; when `False`, treats all variables as continuous.

        Returns:
            Canonical sparse `MipModel` ready for the solver engine.
        """
        n = self.num_vars
        m = self.num_constraints
        maximize = self.goal_type == GoalType.MAX

        obj = np.zeros(n, dtype=np.float64)
        lb = np.zeros(n, dtype=np.float64)
        ub = np.zeros(n, dtype=np.float64)
        var_type = np.zeros(n, dtype=np.int8)
        is_semicont = np.zeros(n, dtype=np.bool_)
        semi_lower = np.zeros(n, dtype=np.float64)
        semi_upper = np.full(n, math.inf, dtype=np.float64)
        var_names: list[str] = []

        for j, v in enumerate(self.variables):
            cj = float(self.c[j])
            obj[j] = -cj if maximize else cj
            var_names.append(v.name)

            if is_milp:
                if v.var_type == VarType.BINARY:
                    var_type[j] = VAR_BINARY
                elif v.var_type == VarType.INTEGER:
                    var_type[j] = VAR_INTEGER
                else:
                    var_type[j] = VAR_CONTINUOUS

                if v.is_semicont:
                    is_semicont[j] = True
                    semi_lower[j] = v.lower_semicont
                    semi_upper[j] = v.upper_semicont
                    lb[j] = 0.0
                    ub[j] = v.upper_semicont
                else:
                    lb[j] = v.lower
                    ub[j] = v.upper
            else:
                var_type[j] = VAR_CONTINUOUS
                lb[j] = v.lower
                ub[j] = v.upper

        row_col_idx: list[np.ndarray] = []
        row_val: list[np.ndarray] = []
        row_lhs = np.empty(m, dtype=np.float64)
        row_rhs = np.empty(m, dtype=np.float64)

        for i, ic in enumerate(self.constraints):
            ai = ic.ai
            nz_mask = ai != 0.0
            cols = np.nonzero(nz_mask)[0].astype(np.int32)
            vals = ai[cols].astype(np.float64)
            row_col_idx.append(cols)
            row_val.append(vals)

            bi = ic.bi
            if ic.rel == ConsType.LE:
                row_lhs[i] = -math.inf
                row_rhs[i] = bi
            elif ic.rel == ConsType.GE:
                row_lhs[i] = bi
                row_rhs[i] = math.inf
            else:
                row_lhs[i] = bi
                row_rhs[i] = bi

        sos_constraints: list[SosConstraint] = []
        if is_milp and self.sos_groups:
            for sg in self.sos_groups:
                indices = np.array([gv.index for gv in sg.vars], dtype=np.int32)
                sos_type = SOS_TYPE_1 if sg.sos_type.order == 1 else SOS_TYPE_2
                sos_constraints.append(
                    SosConstraint(
                        sos_type=sos_type,
                        forced=sg.sos_type.is_forced,
                        binary=sg.sos_type.is_binary,
                        var_indices=indices,
                    )
                )

        return MipModel(
            num_vars=n,
            num_rows=m,
            maximize=maximize,
            obj=obj,
            obj_offset=0.0,
            lb=lb,
            ub=ub,
            var_type=var_type,
            is_semicont=is_semicont,
            semi_lower=semi_lower,
            semi_upper=semi_upper,
            var_names=var_names,
            row_col_idx=row_col_idx,
            row_val=row_val,
            row_lhs=row_lhs,
            row_rhs=row_rhs,
            sos_constraints=sos_constraints,
        )


@dataclass(frozen=True)
class SosConstraint:
    """Canonical `SOS1`/`SOS2` constraint stored inside `MipModel`.

    Attributes:
        sos_type: SOS order (`1` for SOS1, `2` for SOS2).
        forced: If `True`, enforces exact unit/pair sum (`sum(x) == 1` for SOS1,
            `sum(x) == 2` for SOS2).
        binary: If `True`, member variables are restricted to `{0, 1}`.
        var_indices: Ordered `int32` NumPy array of column indices.
    """

    sos_type: int  # SOS_TYPE_1 or SOS_TYPE_2
    forced: bool
    binary: bool
    var_indices: np.ndarray  # int32


class MipModel:
    """Canonical internal minimization LP/MILP model.

    Always represents:

    ```text
    min  obj^T x + obj_offset
    s.t. row_lhs[i] <= sum_k row_val[i][k] * x[row_col_idx[i][k]] <= row_rhs[i]
         lb[j] <= x[j] <= ub[j]
    ```

    plus integrality, semicontinuity, and SOS1/SOS2 constraints.
    """

    def __init__(
        self,
        num_vars: int,
        num_rows: int,
        maximize: bool,
        obj: np.ndarray,
        obj_offset: float,
        lb: np.ndarray,
        ub: np.ndarray,
        var_type: np.ndarray,
        is_semicont: np.ndarray,
        semi_lower: np.ndarray,
        semi_upper: np.ndarray,
        var_names: Sequence[str],
        row_col_idx: Sequence[np.ndarray],
        row_val: Sequence[np.ndarray],
        row_lhs: np.ndarray,
        row_rhs: np.ndarray,
        sos_constraints: Sequence[SosConstraint] | None = None,
    ) -> None:
        self.num_vars = int(num_vars)
        self.num_rows = int(num_rows)
        self.maximize = bool(maximize)
        self.obj = np.ascontiguousarray(obj, dtype=np.float64)
        self.obj_offset = float(obj_offset)
        self.lb = np.ascontiguousarray(lb, dtype=np.float64)
        self.ub = np.ascontiguousarray(ub, dtype=np.float64)
        self.var_type = np.ascontiguousarray(var_type, dtype=np.int8)
        self.is_semicont = np.ascontiguousarray(is_semicont, dtype=np.bool_)
        self.semi_lower = np.ascontiguousarray(semi_lower, dtype=np.float64)
        self.semi_upper = np.ascontiguousarray(semi_upper, dtype=np.float64)
        self.var_names = tuple(var_names)
        self.row_col_idx = [np.ascontiguousarray(c, dtype=np.int32) for c in row_col_idx]
        self.row_val = [np.ascontiguousarray(v, dtype=np.float64) for v in row_val]
        self.row_lhs = np.ascontiguousarray(row_lhs, dtype=np.float64)
        self.row_rhs = np.ascontiguousarray(row_rhs, dtype=np.float64)
        self.sos_constraints: tuple[SosConstraint, ...] = (
            tuple(sos_constraints) if sos_constraints is not None else ()
        )
        self.is_semicont_u8: np.ndarray = np.ascontiguousarray(self.is_semicont, dtype=np.bool_).view(np.uint8)
        self._csr_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._locks_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._prop_csc_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def get_csr_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return cached flat contiguous CSR arrays (row_ptr, col_idx, val)."""
        if self._csr_cache is None:
            m = self.num_rows
            row_ptr = np.empty(m + 1, dtype=np.int32)
            row_ptr[0] = 0
            total_nnz = 0
            for i in range(m):
                total_nnz += len(self.row_col_idx[i])
                row_ptr[i + 1] = total_nnz
            if total_nnz > 0:
                col_idx = np.concatenate(self.row_col_idx).astype(np.int32, copy=False)
                vals = np.concatenate(self.row_val).astype(np.float64, copy=False)
                col_idx = np.ascontiguousarray(col_idx, dtype=np.int32)
                vals = np.ascontiguousarray(vals, dtype=np.float64)
            else:
                col_idx = np.empty(0, dtype=np.int32)
                vals = np.empty(0, dtype=np.float64)
            self._csr_cache = (row_ptr, col_idx, vals)
        return self._csr_cache

    def get_locks(self) -> tuple[np.ndarray, np.ndarray]:
        """Return cached variable (up_locks, down_locks) computed in C nogil."""
        if self._locks_cache is None:
            from ._core._milp_kernels import compute_locks_fast

            row_ptr, col_idx, vals = self.get_csr_arrays()
            self._locks_cache = compute_locks_fast(
                self.num_vars,
                self.num_rows,
                row_ptr,
                col_idx,
                vals,
                self.row_lhs,
                self.row_rhs,
            )
        return self._locks_cache

    def get_propagation_csc(
        self, max_rows_to_index: int, max_row_len: int = 64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return cached sparse column-to-row index (col_ptr, col_rows) for rows 0..limit-1 with 2 <= nnz <= max_row_len."""
        limit = min(self.num_rows, int(max_rows_to_index))
        max_len = int(max_row_len)
        key = (limit, max_len)
        cached = self._prop_csc_cache.get(key)
        if cached is not None:
            return cached

        n = self.num_vars
        counts = np.zeros(n, dtype=np.int32)
        for r in range(limit):
            cols = self.row_col_idx[r]
            k = len(cols)
            if 2 <= k <= max_len:
                for c in cols:
                    counts[int(c)] += 1

        col_ptr = np.empty(n + 1, dtype=np.int32)
        col_ptr[0] = 0
        if n > 0:
            np.cumsum(counts, out=col_ptr[1:])
        total = int(col_ptr[n])
        col_rows = np.empty(total, dtype=np.int32)
        if total > 0:
            cursor = col_ptr[:-1].copy()
            for r in range(limit):
                cols = self.row_col_idx[r]
                k = len(cols)
                if 2 <= k <= max_len:
                    for c in cols:
                        ci = int(c)
                        pos = int(cursor[ci])
                        col_rows[pos] = r
                        cursor[ci] = pos + 1

        res = (col_ptr, col_rows)
        self._prop_csc_cache[key] = res
        return res

    def evaluate_original_objective(self, x: np.ndarray) -> float:
        """Evaluate the original (un-negated) objective function at point `x`."""
        val = self.obj_offset + float(np.dot(self.obj, x[: self.num_vars]))
        return -val if self.maximize else val

    def to_original_objective(self, internal_obj: float) -> float:
        """Convert an internal minimization objective value back to the original sense."""
        if math.isinf(internal_obj) or math.isnan(internal_obj):
            return internal_obj
        return -internal_obj if self.maximize else internal_obj

    def to_internal_objective(self, original_obj: float) -> float:
        """Convert an original-sense objective value into the internal minimization sense."""
        if math.isinf(original_obj) or math.isnan(original_obj):
            return original_obj
        return -original_obj if self.maximize else original_obj

    def has_integer_or_binary_vars(self) -> bool:
        """Return `True` if the model contains at least one integer or binary variable."""
        return bool(np.any(self.var_type != VAR_CONTINUOUS))

    def has_pure_integer_objective(self) -> bool:
        """Return `True` if every feasible integer solution must have an integer objective value.

        Checks objective integrality directly and detects implied-integer
        continuous variables linked via unit-coefficient equality rows.
        """
        if abs(self.obj_offset - round(self.obj_offset)) > 1e-12:
            return False

        # Fast check: are all nonzero objective variables integer/binary with integer coefficients?
        need_implied = False
        for j in range(self.num_vars):
            cj = float(self.obj[j])
            if abs(cj) > 1e-12:
                if abs(cj - round(cj)) > 1e-12:
                    return False
                if self.var_type[j] == VAR_CONTINUOUS:
                    need_implied = True
        if not need_implied:
            return True

        # Detect implied-integer continuous variables via equality rows with integer coefficients and integer RHS
        is_int_like = self.var_type != VAR_CONTINUOUS
        for _pass in range(2):
            changed = False
            for i in range(self.num_rows):
                lhs = float(self.row_lhs[i])
                rhs = float(self.row_rhs[i])
                if math.isinf(lhs) or math.isinf(rhs) or abs(rhs - lhs) > 1e-12:
                    continue
                if abs(rhs - round(rhs)) > 1e-12:
                    continue
                cols = self.row_col_idx[i]
                vals = self.row_val[i]
                cont_col = -1
                cont_coeff = 0.0
                valid = True
                for k in range(len(cols)):
                    a = float(vals[k])
                    if abs(a - round(a)) > 1e-12:
                        valid = False
                        break
                    c = int(cols[k])
                    if not is_int_like[c]:
                        if cont_col != -1 or self.is_semicont[c]:
                            valid = False
                            break
                        cont_col = c
                        cont_coeff = a
                if valid and cont_col != -1 and abs(abs(cont_coeff) - 1.0) <= 1e-12:
                    is_int_like[cont_col] = True
                    changed = True
            if not changed:
                break

        for j in range(self.num_vars):
            if abs(float(self.obj[j])) > 1e-12 and not is_int_like[j]:
                return False
        return True

    def snap_integers(self, x: np.ndarray) -> None:
        """Round integer/binary entries of `x` in place to exact nearest integers.

        Also snaps near-zero semi-continuous variables (`abs(x[j]) <= 1e-12`) to `0.0`.

        Args:
            x: Candidate primal solution vector modified in place.
        """
        from ._core._milp_kernels import snap_integers_fast

        if not x.flags["C_CONTIGUOUS"] or x.dtype != np.float64:
            for j in range(self.num_vars):
                if self.var_type[j] != VAR_CONTINUOUS:
                    v = float(np.rint(x[j]))
                    x[j] = 0.0 if v == 0.0 else v
                if self.is_semicont[j] and abs(x[j]) <= 1e-12:
                    x[j] = 0.0
            return
        snap_integers_fast(x, self.var_type, self.is_semicont_u8, self.num_vars)

    def verify_feasibility(self, x: np.ndarray | None, cfg: SolverConfig) -> bool:
        """Verify primal feasibility of `x` against bounds, rows, integrality, semi-continuity, and SOS constraints.

        Args:
            x: Candidate primal vector of length at least `num_vars`.
            cfg: `SolverConfig` providing `feas_check_tol` and `int_tol`.

        Returns:
            `True` if `x` satisfies all model constraints within tolerance, `False` otherwise.
        """
        if x is None or len(x) < self.num_vars:
            return False
        from ._core._milp_kernels import verify_feasibility_fast

        p_tol = cfg.feas_check_tol
        i_tol = cfg.int_tol
        x_arr = np.ascontiguousarray(x, dtype=np.float64)
        row_ptr, col_idx, vals = self.get_csr_arrays()
        if not verify_feasibility_fast(
            x_arr,
            self.num_vars,
            self.num_rows,
            self.lb,
            self.ub,
            self.var_type,
            self.is_semicont_u8,
            self.semi_lower,
            self.semi_upper,
            row_ptr,
            col_idx,
            vals,
            self.row_lhs,
            self.row_rhs,
            p_tol,
            i_tol,
        ):
            return False

        for sos in self.sos_constraints:
            if not self._verify_sos(sos, x_arr, p_tol, i_tol):
                return False
        return True

    @staticmethod
    def _verify_sos(sos: SosConstraint, x: np.ndarray, p_tol: float, i_tol: float) -> bool:
        nz_count = 0
        first_nz = -1
        last_nz = -1
        total = 0.0
        for k, idx in enumerate(sos.var_indices):
            v = float(x[int(idx)])
            if sos.binary and abs(v) > i_tol and abs(v - 1.0) > i_tol:
                return False
            total += v
            if abs(v) > p_tol:
                nz_count += 1
                if first_nz < 0:
                    first_nz = k
                last_nz = k

        if sos.sos_type == SOS_TYPE_1:
            if nz_count > 1:
                return False
            if sos.forced and abs(total - 1.0) > p_tol:
                return False
        else:
            if nz_count > 2 or (nz_count == 2 and (last_nz - first_nz) > 1):
                return False
            if sos.forced and abs(total - 2.0) > p_tol:
                return False
        return True

    def to_sparse_matrix(self):
        """Build a Cython SparseMatrix representing this MipModel (>= 1 row)."""
        from ._core.sparse_matrix import SparseMatrix

        if self.num_rows == 0:
            return SparseMatrix(
                self.num_vars,
                1,
                [np.empty(0, dtype=np.int32)],
                [np.empty(0, dtype=np.float64)],
            )
        return SparseMatrix(self.num_vars, self.num_rows, self.row_col_idx, self.row_val)

    def copy_lb(self) -> np.ndarray:
        """Return a copy of the variable lower-bound vector `lb`."""
        return self.lb.copy()

    def copy_ub(self) -> np.ndarray:
        """Return a copy of the variable upper-bound vector `ub`."""
        return self.ub.copy()
