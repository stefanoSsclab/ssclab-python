"""JSON problem wrapper and parser (port of JsonProblem + scanjson/*)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import numpy as np

from ssclab.exceptions import LPException, ParseException
from ssclab.io.problem_builder import build_from_constraints
from ssclab.model import Constraint, LinearObjectiveFunction, PLProblem
from ssclab.types import ConsType, GoalType


_JSON_SOS_MAP: dict[str, ConsType] = {
    "SOS1": ConsType.SOS1,
    "SOS1:BIN": ConsType.SOS1_BIN,
    "SOS1:BIN:FORCE": ConsType.SOS1_BIN_FORCE,
    "SOS1:INT": ConsType.SOS1_INT,
    "SOS2": ConsType.SOS2,
    "SOS2:BIN": ConsType.SOS2_BIN,
    "SOS2:BIN:FORCE": ConsType.SOS2_BIN_FORCE,
    "SOS2:INT": ConsType.SOS2_INT,
}

_VALID_JSON_VAR_TYPES = frozenset({"integer", "binary", "semicont", "integer-semicont"})


class JsonProblem:
    """Wrapper representing an LP or MILP problem formulated in JSON.

    Accepts a raw JSON string, a `pathlib.Path` to a `.json` file, or an
    already-parsed Python `dict`. Pass a `JsonProblem` directly to
    `LP(json_problem)`, `MILP(json_problem)`, `LP.from_json()`, or
    `MILP.from_json()`.

    Attributes:
        source: Original JSON string, file `Path`, or `dict`.
    """

    def __init__(self, source: str | Path | dict[str, Any]) -> None:
        """Initialize a `JsonProblem` wrapper.

        Args:
            source: Raw JSON text, path to a UTF-8 `.json` file, or Python `dict`.

        Raises:
            LPException: If `source` is `None`.
        """
        if source is None:
            raise LPException("JsonProblem source must not be None")
        self.source = source

    def load(self) -> dict[str, Any]:
        """Parse and return the root JSON object as a Python dictionary.

        Returns:
            Parsed JSON root `dict`.

        Raises:
            ParseException: If the input is not a valid JSON object or has invalid syntax.
        """
        if isinstance(self.source, dict):
            return self.source
        if isinstance(self.source, Path):
            raw = self.source.read_text(encoding="utf-8")
        elif isinstance(self.source, str):
            raw = self.source
        else:
            raise ParseException("JsonProblem source must be a JSON string, Path, or dict")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ParseException(f"Invalid JSON syntax: {exc}") from exc
        if not isinstance(data, dict):
            raise ParseException("JSON problem root must be a JSON object")
        return data


def _find_section(root: dict[str, Any], upper_name: str) -> Any:
    for k, v in root.items():
        if k.upper() == upper_name:
            return v
    return None


def _as_number(val: Any, ctx: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ParseException(f"Expected numeric value in {ctx}, got {val!r}")
    return float(val)


def parse_json_problem(source: JsonProblem | str | Path | dict[str, Any], is_milp: bool = False) -> PLProblem:
    """Parse an LP/MILP formulation from JSON into a PLProblem."""
    jp = source if isinstance(source, JsonProblem) else JsonProblem(source)
    data = jp.load()

    fo_obj = _find_section(data, "OBJECTIVE")
    cons_arr = _find_section(data, "CONSTRAINTS")
    bounds_obj = _find_section(data, "BOUNDS")
    vars_obj = _find_section(data, "VARIABLES")
    sos_arr = _find_section(data, "SOS")

    # 1. Validate OBJECTIVE
    if not isinstance(fo_obj, dict):
        raise ParseException("Missing or invalid 'objective' section in JSON")
    if "type" not in fo_obj or "coefficients" not in fo_obj:
        raise ParseException("JSON 'objective' must contain 'type' and 'coefficients'")
    obj_type_raw = fo_obj["type"]
    if not isinstance(obj_type_raw, str) or obj_type_raw.upper() not in ("MAX", "MIN"):
        raise ParseException(f"Invalid objective type '{obj_type_raw}' (expected 'max' or 'min')")
    fo_coeffs = fo_obj["coefficients"]
    if not isinstance(fo_coeffs, dict):
        raise ParseException("JSON 'objective.coefficients' must be an object")

    # 2. Validate CONSTRAINTS and collect variable names
    if not isinstance(cons_arr, list) or len(cons_arr) == 0:
        raise ParseException("Missing or empty 'constraints' section in JSON")

    var_set: set[str] = set()
    for item in cons_arr:
        if not isinstance(item, dict):
            raise ParseException(f"Each constraint must be a JSON object: {item!r}")
        if "coefficients" not in item or "relation" not in item or "rhs" not in item:
            raise ParseException(f"Constraint missing 'coefficients', 'relation', or 'rhs': {item!r}")
        coef = item["coefficients"]
        rel = item["relation"]
        if not isinstance(coef, dict):
            raise ParseException(f"Constraint 'coefficients' must be an object: {item!r}")
        if rel not in ("eq", "le", "ge"):
            raise ParseException(f"Invalid constraint relation '{rel}' (expected 'eq', 'le', or 'ge')")
        _as_number(item["rhs"], "constraint.rhs")
        for k in coef:
            var_set.add(k.upper())

    # 3. Validate BOUNDS and collect variable names
    if bounds_obj is not None:
        if not isinstance(bounds_obj, dict):
            raise ParseException("JSON 'bounds' section must be an object")
        for vname, bspec in bounds_obj.items():
            var_set.add(vname.upper())
            if not isinstance(bspec, dict):
                raise ParseException(f"Bound specification for '{vname}' must be an object")
            for k in bspec:
                if k not in ("upper", "lower"):
                    raise ParseException(f"Invalid bound key '{k}' for variable '{vname}'")

    # 4. Validate VARIABLES
    typed_vars: set[str] = set()
    if vars_obj is not None:
        if not isinstance(vars_obj, dict):
            raise ParseException("JSON 'variables' section must be an object")
        for vname, vtype in vars_obj.items():
            typed_vars.add(vname.upper())
            if not isinstance(vtype, str) or vtype not in _VALID_JSON_VAR_TYPES:
                raise ParseException(f"Invalid variable type '{vtype}' for '{vname}'")

    # 5. Validate SOS
    if sos_arr is not None:
        if not isinstance(sos_arr, list):
            raise ParseException("The 'sos' section must be a JSON array")
        for sos_obj in sos_arr:
            if not isinstance(sos_obj, dict):
                raise ParseException("Each element of the 'sos' array must be a JSON object")
            if "type" not in sos_obj or "variables" not in sos_obj:
                raise ParseException(f"Each SOS object must contain 'type' and 'variables': {sos_obj!r}")
            for k in sos_obj:
                if k not in ("type", "variables", "name"):
                    raise ParseException(f"Invalid key '{k}' in SOS object")
            if not isinstance(sos_obj["type"], str):
                raise ParseException("The 'type' property in SOS object must be a string")
            raw_sos_type = sos_obj["type"].strip().upper()
            if raw_sos_type not in _JSON_SOS_MAP:
                raise ParseException(f"Invalid SOS type '{sos_obj['type']}'")
            if not isinstance(sos_obj["variables"], list):
                raise ParseException("The 'variables' property in SOS object must be an array")
            for item in sos_obj["variables"]:
                if not isinstance(item, str) or not item.strip():
                    raise ParseException("SOS variable names must be non-empty strings")
                typed_vars.add(item.strip().upper())

    if not var_set:
        raise ParseException("No variables found in JSON problem")

    for tv in typed_vars:
        if tv not in var_set:
            raise ParseException(f"Variable '{tv}' declared in variables/sos not found in constraints/bounds")

    list_var = sorted(var_set)
    var_to_idx = {v: idx for idx, v in enumerate(list_var)}
    dim = len(list_var)

    # Build objective
    c = np.zeros(dim, dtype=np.float64)
    for vname, val in fo_coeffs.items():
        u = vname.upper()
        if u not in var_to_idx:
            raise ParseException(f"Objective variable '{vname}' not found in constraints/bounds")
        c[var_to_idx[u]] = _as_number(val, f"objective.coefficients.{vname}")
    goal = GoalType.MAX if obj_type_raw.upper() == "MAX" else GoalType.MIN
    fo = LinearObjectiveFunction(c, goal)

    # Build Constraint list
    constraints: list[Constraint] = []
    rel_map = {"eq": ConsType.EQ, "le": ConsType.LE, "ge": ConsType.GE}
    for item in cons_arr:
        ai = np.zeros(dim, dtype=np.float64)
        for vname, val in item["coefficients"].items():
            ai[var_to_idx[vname.upper()]] = _as_number(val, f"constraint.coefficients.{vname}")
        rhs = _as_number(item["rhs"], "constraint.rhs")
        cname = item.get("name")
        if cname is not None and isinstance(cname, str) and cname.strip() == "":
            cname = None
        constraints.append(Constraint(ai, rel_map[item["relation"]], rhs, name=cname))

    if bounds_obj is not None:
        upper = np.full(dim, math.nan, dtype=np.float64)
        lower = np.zeros(dim, dtype=np.float64)
        for vname, bspec in bounds_obj.items():
            idx = var_to_idx[vname.upper()]
            if "upper" in bspec:
                if bspec["upper"] is None:
                    upper[idx] = math.nan
                else:
                    uv = _as_number(bspec["upper"], f"bounds.{vname}.upper")
                    upper[idx] = uv
                    if uv < 0.0:
                        lower[idx] = math.nan
            if "lower" in bspec:
                if bspec["lower"] is None:
                    lower[idx] = math.nan
                else:
                    lower[idx] = _as_number(bspec["lower"], f"bounds.{vname}.lower")
        constraints.append(Constraint(lower, ConsType.LOWER, math.nan))
        constraints.append(Constraint(upper, ConsType.UPPER, math.nan))

    if vars_obj is not None:
        integer = np.zeros(dim, dtype=np.float64)
        binary = np.zeros(dim, dtype=np.float64)
        semic = np.zeros(dim, dtype=np.float64)
        for vname, vtype in vars_obj.items():
            idx = var_to_idx[vname.upper()]
            if vtype == "integer":
                integer[idx] = 1.0
            elif vtype == "binary":
                binary[idx] = 1.0
            elif vtype == "semicont":
                semic[idx] = 1.0
            elif vtype == "integer-semicont":
                integer[idx] = 1.0
                semic[idx] = 1.0
        constraints.append(Constraint(integer, ConsType.INT, math.nan))
        constraints.append(Constraint(semic, ConsType.SEMICONT, math.nan))
        constraints.append(Constraint(binary, ConsType.BIN, math.nan))

    if sos_arr is not None:
        for sos_obj in sos_arr:
            raw_type = sos_obj["type"].strip().upper()
            sos_rel = _JSON_SOS_MAP[raw_type]
            sos_name = sos_obj.get("name")
            if sos_name is not None and isinstance(sos_name, str) and sos_name.strip() == "":
                sos_name = None
            weights = np.zeros(dim, dtype=np.float64)
            order = 1.0
            for raw_v in sos_obj["variables"]:
                vname = raw_v.strip().upper()
                if vname not in var_to_idx:
                    raise ParseException(f"Unknown variable '{raw_v}' in SOS declaration")
                idx = var_to_idx[vname]
                if weights[idx] > 0.0:
                    raise ParseException(f"Duplicate variable '{raw_v}' in SOS declaration")
                weights[idx] = order
                order += 1.0
            constraints.append(Constraint(weights, sos_rel, math.nan, name=sos_name))

    return build_from_constraints(fo, constraints, is_milp=is_milp, var_names=list_var)
