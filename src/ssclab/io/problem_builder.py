"""Builders that construct validated PLProblem instances from parsed representations."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence
import numpy as np

from ssclab.exceptions import LPException
from ssclab.model import (
    Constraint,
    InternalConstraint,
    LinearObjectiveFunction,
    PLProblem,
    SosGroup,
)
from ssclab.types import ConsType, GoalType, SosType, VarType


@dataclass
class ArrayProblem:
    """Auxiliary variable metadata collected during text parsing."""

    dimension: int
    array_int: list[int] = field(init=False)
    array_bin: list[int] = field(init=False)
    array_sec: list[int] = field(init=False)
    array_upper: list[float | None] = field(init=False)
    array_lower: list[float | None] = field(init=False)
    array_sos: list[VarType | None] = field(init=False)
    list_sos_group: list[SosGroup] = field(default_factory=list)
    is_milp: bool = False

    def __post_init__(self) -> None:
        self.array_int = [0] * self.dimension
        self.array_bin = [0] * self.dimension
        self.array_sec = [0] * self.dimension
        self.array_upper = [None] * self.dimension
        self.array_lower = [None] * self.dimension
        self.array_sos = [None] * self.dimension


_CONS_TO_SOS: dict[ConsType, SosType] = {
    ConsType.SOS1: SosType.SOS1,
    ConsType.SOS1_BIN: SosType.SOS1_BIN,
    ConsType.SOS1_BIN_FORCE: SosType.SOS1_BIN_FORCE,
    ConsType.SOS1_INT: SosType.SOS1_INT,
    ConsType.SOS2: SosType.SOS2,
    ConsType.SOS2_BIN: SosType.SOS2_BIN,
    ConsType.SOS2_BIN_FORCE: SosType.SOS2_BIN_FORCE,
    ConsType.SOS2_INT: SosType.SOS2_INT,
}


def build_from_text_parsed(
    fo: LinearObjectiveFunction,
    constraints: Sequence[InternalConstraint],
    var_names: Sequence[str],
    array_prob: ArrayProblem,
    is_milp: bool,
) -> PLProblem:
    """Build PLProblem from the output of the text parser."""
    n = len(fo.c)
    pl = PLProblem(n, goal_type=fo.goal_type)

    if array_prob.list_sos_group:
        pl.sos_groups = list(array_prob.list_sos_group)

    for j, name in enumerate(var_names):
        pl.set_var_name(j, name)
        pl.set_obj_coeff(j, float(fo.c[j]))

    for cons in constraints:
        pl.add_constraint(cons)

    for j in range(n):
        xj = pl.variables[j]
        lower_val = array_prob.array_lower[j]
        upper_val = array_prob.array_upper[j]
        if array_prob.array_sos[j] == VarType.BINARY:
            if upper_val is not None or lower_val is not None:
                upper_val = None
                lower_val = None
        if upper_val is not None:
            xj.set_upper(upper_val)
        if lower_val is not None:
            xj.set_lower(lower_val)

    if not is_milp and array_prob.is_milp:
        raise LPException("Integer, binary, semicontinuous, or SOS variables are not allowed in LP; use MILP.")

    for j in range(n):
        xj = pl.variables[j]
        if array_prob.array_int[j] == 1:
            if xj.var_type == VarType.BINARY or array_prob.array_sos[j] == VarType.BINARY:
                raise LPException(f"Variable '{xj.name}' cannot be both integer and binary")
            xj.var_type = VarType.INTEGER
        if array_prob.array_bin[j] == 1:
            if xj.var_type == VarType.INTEGER or array_prob.array_sos[j] == VarType.INTEGER:
                raise LPException(f"Variable '{xj.name}' cannot be both binary and integer")
            xj.var_type = VarType.BINARY
        if array_prob.array_sec[j] == 1:
            if xj.var_type == VarType.BINARY or array_prob.array_sos[j] == VarType.BINARY:
                raise LPException(f"Variable '{xj.name}' cannot be both semicontinuous and binary")
            xj.is_semicont = True

    pl.configure_free()
    return pl


def build_from_constraints(
    fo: LinearObjectiveFunction,
    constraints: Sequence[Constraint],
    is_milp: bool = False,
    var_names: Sequence[str] | None = None,
) -> PLProblem:
    """Build PLProblem from matrix-form LinearObjectiveFunction + Constraint sequence."""
    n = len(fo.c)
    for cons in constraints:
        if len(cons.a) != n:
            raise LPException(
                f"Constraint coefficient length ({len(cons.a)}) does not match objective dimension ({n})"
            )

    pl = PLProblem(n, goal_type=fo.goal_type)
    if var_names is None:
        for j in range(n):
            pl.set_var_name(j, f"X{j + 1}")
    else:
        for j in range(n):
            pl.set_var_name(j, var_names[j])

    for j in range(n):
        pl.set_obj_coeff(j, float(fo.c[j]))

    is_set_upper = False
    is_set_lower = False
    is_set_binary = False
    is_set_integer = False
    is_set_semicont = False
    sos_specs: list[tuple[SosType, np.ndarray]] = []

    for cons in constraints:
        rel = cons.rel
        if rel in (ConsType.EQ, ConsType.GE, ConsType.LE):
            if math.isnan(cons.rhs):
                raise LPException("Constraint RHS cannot be NaN")
            if np.any(np.isnan(cons.a)):
                raise LPException("Constraint coefficients cannot contain NaN")
            pl.add_constraint(InternalConstraint(cons.a, cons.rhs, rel, name=cons.name))
        elif rel in (ConsType.LOWER, ConsType.UPPER):
            if rel == ConsType.UPPER:
                if is_set_upper:
                    raise LPException("Duplicate UPPER bound constraint row")
                is_set_upper = True
            else:
                if is_set_lower:
                    raise LPException("Duplicate LOWER bound constraint row")
                is_set_lower = True
            for j in range(n):
                val = float(cons.a[j])
                if rel == ConsType.UPPER:
                    pl.variables[j].set_upper(val)
                else:
                    pl.variables[j].set_lower(val)
        elif rel in (ConsType.BIN, ConsType.INT, ConsType.SEMICONT):
            if not is_milp:
                raise LPException("Integer, binary, or semicontinuous variables are not allowed in LP; use MILP.")
            if rel == ConsType.BIN:
                if is_set_binary:
                    raise LPException("Duplicate BIN constraint row")
                is_set_binary = True
            elif rel == ConsType.INT:
                if is_set_integer:
                    raise LPException("Duplicate INT constraint row")
                is_set_integer = True
            elif rel == ConsType.SEMICONT:
                if is_set_semicont:
                    raise LPException("Duplicate SEMICONT constraint row")
                is_set_semicont = True

            for j in range(n):
                tv = float(cons.a[j])
                xj = pl.variables[j]
                if not math.isnan(tv) and tv == 1.0:
                    if rel == ConsType.INT:
                        if xj.var_type == VarType.BINARY:
                            raise LPException(f"Variable {j + 1} cannot be both integer and binary")
                        xj.var_type = VarType.INTEGER
                    elif rel == ConsType.BIN:
                        if xj.var_type == VarType.INTEGER:
                            raise LPException(f"Variable {j + 1} cannot be both binary and integer")
                        xj.var_type = VarType.BINARY
                    elif rel == ConsType.SEMICONT:
                        if xj.var_type == VarType.BINARY:
                            raise LPException(f"Variable {j + 1} cannot be both semicontinuous and binary")
                        xj.is_semicont = True
                elif math.isnan(tv) or tv != 0.0:
                    raise LPException(f"Indicator row {rel.name} must contain only 0.0 or 1.0 values")
        elif rel.is_sos:
            if not is_milp:
                raise LPException("SOS constraints are not allowed in LP; use MILP.")
            sos_specs.append((_CONS_TO_SOS[rel], cons.a))

    _apply_sos_groups(pl, sos_specs)
    pl.configure_free()
    return pl


def _apply_sos_groups(pl: PLProblem, sos_specs: Sequence[tuple[SosType, np.ndarray]]) -> None:
    if not sos_specs:
        return
    n = pl.num_vars
    in_sos = [False] * n
    groups: list[SosGroup] = []

    for sos_type, weights in sos_specs:
        members: list[tuple[int, float]] = []
        for j in range(n):
            w = float(weights[j])
            if math.isnan(w) or w == 0.0:
                continue
            if w < 0.0:
                raise LPException(f"SOS weight/order must be positive (> 0) for variable {pl.variables[j].name}")
            if in_sos[j]:
                raise LPException(f"Variable '{pl.variables[j].name}' cannot belong to multiple SOS groups")
            members.append((j, w))

        if sos_type.order == 1 and len(members) < 2:
            raise LPException("SOS1 group must contain at least 2 variables")
        if sos_type.order == 2 and len(members) < 3:
            raise LPException("SOS2 group must contain at least 3 variables")

        members.sort(key=lambda item: item[1])

        group = SosGroup(sos_type)
        for idx, _w in members:
            in_sos[idx] = True
            xj = pl.variables[idx]
            if sos_type.is_binary:
                if xj.var_type == VarType.INTEGER:
                    raise LPException(f"Variable '{xj.name}' cannot be both binary (SOS) and integer")
                if xj.is_semicont:
                    raise LPException(f"Variable '{xj.name}' cannot be both binary (SOS) and semicontinuous")
                xj.var_type = VarType.BINARY
            elif sos_type.is_integer:
                if xj.var_type == VarType.BINARY:
                    raise LPException(f"Variable '{xj.name}' cannot be both integer (SOS) and binary")
                xj.var_type = VarType.INTEGER
            group.add_var(xj.name, idx)
        groups.append(group)

    if groups:
        pl.sos_groups = groups
