"""MPS (Mathematical Programming System) parser (port of ScanMPS + CreatePLProblem.createFromMPS)."""

from __future__ import annotations

import math
from pathlib import Path
import re
import numpy as np

from ssclab.exceptions import LPException, ParseException
from ssclab.model import InternalConstraint, PLProblem, SosGroup
from ssclab.types import ConsType, GoalType, SosType, VarType


_VALID_SECTIONS = frozenset(
    {"NAME", "OBJSENSE", "OBJNAME", "ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "SOS", "ENDATA"}
)

_FORTRAN_EXP_RE = re.compile(r"^[+-]?\d+\.?\d*[+-]\d+$")


def _strip_quotes(s: str) -> str:
    t = s.strip()
    if len(t) >= 2 and ((t[0] == "'" and t[-1] == "'") or (t[0] == '"' and t[-1] == '"')):
        return t[1:-1]
    return t


def _parse_mps_double(s: str, line_num: int) -> float:
    cleaned = s.strip().replace("D", "E").replace("d", "e")
    if _FORTRAN_EXP_RE.match(cleaned):
        idx = max(cleaned.rfind("+"), cleaned.rfind("-"))
        if idx > 0 and cleaned[idx - 1] not in ("e", "E"):
            cleaned = cleaned[:idx] + "E" + cleaned[idx:]
    try:
        return float(cleaned)
    except ValueError as exc:
        raise ParseException(f"Invalid numeric value '{s}' at MPS line {line_num}") from exc


def _is_numeric(s: str) -> bool:
    if not s:
        return False
    cleaned = s.strip().replace("D", "E").replace("d", "e")
    if _FORTRAN_EXP_RE.match(cleaned):
        idx = max(cleaned.rfind("+"), cleaned.rfind("-"))
        if idx > 0 and cleaned[idx - 1] not in ("e", "E"):
            cleaned = cleaned[:idx] + "E" + cleaned[idx:]
    try:
        float(cleaned)
        return True
    except ValueError:
        return False


class _MpsScanner:
    def __init__(self, lines: list[str]) -> None:
        self.problem_name: str = ""
        self.objective_row_name: str | None = None
        self.specified_obj_name: str | None = None
        self.goal_type: GoalType = GoalType.MIN

        self.active_rhs_set: str | None = None
        self.active_range_set: str | None = None
        self.active_bound_set: str | None = None

        self.var_index: dict[str, int] = {}
        self.row_types: dict[str, str] = {}
        self.matrix_a: dict[str, dict[str, float]] = {}
        self.rhs_values: dict[str, float] = {}
        self.range_values: dict[str, float] = {}

        self.upper_bounds: dict[str, float] = {}
        self.lower_bounds: dict[str, float] = {}
        self.free_vars: set[str] = set()
        self.minus_inf_vars: set[str] = set()

        self.integer_vars: set[str] = set()
        self.binary_vars: set[str] = set()
        self.semicont_vars: set[str] = set()
        self.intorg_vars: set[str] = set()

        self.sos_groups: list[SosGroup] = []
        self._declared_sos_vars: set[str] = set()
        self._current_sos_type: str | None = None
        self._current_sos_set_name: str | None = None
        self._current_sos_members: list[tuple[str, float, int]] = []

        self.is_milp: bool = False
        self._parse(lines)

    def _parse(self, lines: list[str]) -> None:
        current_section = ""
        in_integer_block = False
        rows_section_found = False
        columns_section_found = False
        endata_found = False
        visited_sections: set[str] = set()
        line_number = 0

        for line in lines:
            line_number += 1
            if not line or line.startswith("*") or not line.strip():
                continue

            if endata_found:
                raise ParseException(f"Unexpected data after ENDATA at line {line_number}")

            if line[0] not in (" ", "\t"):
                header_tokens = line.strip().split()
                keyword = header_tokens[0].upper()
                if keyword not in _VALID_SECTIONS:
                    raise ParseException(f"Invalid MPS section header '{header_tokens[0]}' at line {line_number}")
                if keyword in visited_sections and keyword != "SOS":
                    raise ParseException(f"Duplicate MPS section '{keyword}' at line {line_number}")
                visited_sections.add(keyword)

                if keyword == "COLUMNS" and not rows_section_found:
                    raise ParseException(f"COLUMNS section before ROWS at line {line_number}")
                if keyword in ("RHS", "RANGES", "BOUNDS", "SOS") and not columns_section_found:
                    raise ParseException(f"{keyword} section before COLUMNS at line {line_number}")

                if current_section == "SOS":
                    self._finalize_current_sos_group(line_number)

                current_section = keyword
                if keyword == "NAME":
                    if len(header_tokens) > 1:
                        self.problem_name = header_tokens[1]
                elif keyword == "OBJSENSE":
                    if len(header_tokens) > 1:
                        self._parse_obj_sense(header_tokens[1])
                elif keyword == "OBJNAME":
                    if len(header_tokens) > 1:
                        self.specified_obj_name = header_tokens[1]
                elif keyword == "ROWS":
                    rows_section_found = True
                elif keyword == "COLUMNS":
                    columns_section_found = True
                elif keyword == "ENDATA":
                    endata_found = True
                elif keyword == "SOS":
                    self.is_milp = True
                continue

            trimmed = line.strip()
            if not trimmed:
                continue
            if not current_section:
                raise ParseException(f"MPS data line before any section header at line {line_number}: {line}")

            if current_section == "NAME":
                if not self.problem_name:
                    self.problem_name = trimmed.split()[0]
            elif current_section == "OBJSENSE":
                self._parse_obj_sense(trimmed.split()[0])
            elif current_section == "OBJNAME":
                self.specified_obj_name = trimmed.split()[0]
            elif current_section == "ROWS":
                self._parse_rows_line(trimmed, line_number)
            elif current_section == "COLUMNS":
                in_integer_block = self._parse_columns_line(trimmed, in_integer_block, line_number)
            elif current_section == "RHS":
                self._parse_rhs_line(trimmed, line_number)
            elif current_section == "RANGES":
                self._parse_ranges_line(trimmed, line_number)
            elif current_section == "BOUNDS":
                self._parse_bounds_line(trimmed, line_number)
            elif current_section == "SOS":
                self._parse_sos_line(trimmed, line_number)
            else:
                raise ParseException(f"Unexpected line in section {current_section} at line {line_number}")

        if current_section == "SOS":
            self._finalize_current_sos_group(line_number)
        if "SOS" in visited_sections and not self.sos_groups:
            raise ParseException("Empty SOS section in MPS input")
        if not endata_found:
            raise ParseException("Missing ENDATA marker in MPS input")
        if not rows_section_found:
            raise ParseException("Missing ROWS section in MPS input")
        if not columns_section_found or not self.var_index:
            raise ParseException("Missing COLUMNS section or no variables defined in MPS input")

        if self.specified_obj_name is not None:
            if self.row_types.get(self.specified_obj_name) != "N":
                raise ParseException(f"Specified OBJNAME '{self.specified_obj_name}' is not an N-type row")
            self.objective_row_name = self.specified_obj_name
        elif self.objective_row_name is None:
            raise ParseException("No objective row (type N) found in ROWS section")

        # MPS default for INTORG vars without explicit BOUNDS -> binary [0, 1]
        for int_var in self.intorg_vars:
            if (
                int_var not in self.upper_bounds
                and int_var not in self.lower_bounds
                and int_var not in self.free_vars
                and int_var not in self.minus_inf_vars
            ):
                self.binary_vars.add(int_var)
                self.lower_bounds[int_var] = 0.0
                self.upper_bounds[int_var] = 1.0
            else:
                self.integer_vars.add(int_var)

        for v_name in self.var_index:
            lb = self.lower_bounds.get(v_name)
            ub = self.upper_bounds.get(v_name)
            if lb is not None and ub is not None and lb > ub:
                raise ParseException(f"Invalid bounds for '{v_name}': lower ({lb}) > upper ({ub})")

    def _parse_obj_sense(self, sense: str) -> None:
        s = sense.strip().upper()
        if s.startswith("MAX"):
            self.goal_type = GoalType.MAX
        elif s.startswith("MIN"):
            self.goal_type = GoalType.MIN

    def _parse_rows_line(self, line: str, line_num: int) -> None:
        tokens = line.split()
        if len(tokens) < 2:
            raise ParseException(f"Invalid ROWS line {line_num}: {line}")
        rtype = tokens[0].upper()
        row_name = tokens[1]
        if rtype not in ("N", "L", "G", "E"):
            raise ParseException(f"Invalid row type '{rtype}' at line {line_num}")
        if row_name in self.row_types:
            raise ParseException(f"Duplicate row name '{row_name}' at line {line_num}")
        self.row_types[row_name] = rtype
        self.matrix_a[row_name] = {}
        if rtype == "N" and self.objective_row_name is None:
            self.objective_row_name = row_name

    def _parse_columns_line(self, line: str, in_integer_block: bool, line_num: int) -> bool:
        tokens = line.split()
        if not tokens:
            return in_integer_block

        is_marker = False
        marker_action: str | None = None
        for tok in tokens:
            t = _strip_quotes(tok).upper()
            if t == "MARKER":
                is_marker = True
            elif t == "INTORG":
                marker_action = "INTORG"
            elif t == "INTEND":
                marker_action = "INTEND"

        if is_marker:
            if marker_action == "INTORG":
                self.is_milp = True
                return True
            if marker_action == "INTEND":
                return False
            return in_integer_block

        if len(tokens) < 3:
            raise ParseException(f"Invalid COLUMNS line {line_num}: {line}")

        col_name = tokens[0]
        if col_name not in self.var_index:
            self.var_index[col_name] = len(self.var_index)
        if in_integer_block:
            self.intorg_vars.add(col_name)
            self.is_milp = True

        i = 1
        while i + 1 < len(tokens):
            row_name = tokens[i]
            val = _parse_mps_double(tokens[i + 1], line_num)
            if row_name not in self.row_types:
                raise ParseException(f"Undeclared row '{row_name}' in COLUMNS at line {line_num}")
            self.matrix_a[row_name][col_name] = val
            i += 2

        return in_integer_block

    def _parse_rhs_line(self, line: str, line_num: int) -> None:
        tokens = line.split()
        if len(tokens) < 2:
            raise ParseException(f"Invalid RHS line {line_num}: {line}")
        if tokens[0] in self.row_types:
            start_idx = 0
            set_name = None
        else:
            set_name = tokens[0]
            start_idx = 1

        if set_name is not None:
            if self.active_rhs_set is None:
                self.active_rhs_set = set_name
            elif self.active_rhs_set != set_name:
                return

        i = start_idx
        while i + 1 < len(tokens):
            row_name = tokens[i]
            val = _parse_mps_double(tokens[i + 1], line_num)
            if row_name not in self.row_types:
                raise ParseException(f"Undeclared row '{row_name}' in RHS at line {line_num}")
            self.rhs_values[row_name] = val
            i += 2

    def _parse_ranges_line(self, line: str, line_num: int) -> None:
        tokens = line.split()
        if len(tokens) < 2:
            raise ParseException(f"Invalid RANGES line {line_num}: {line}")
        if tokens[0] in self.row_types:
            start_idx = 0
            set_name = None
        else:
            set_name = tokens[0]
            start_idx = 1

        if set_name is not None:
            if self.active_range_set is None:
                self.active_range_set = set_name
            elif self.active_range_set != set_name:
                return

        i = start_idx
        while i + 1 < len(tokens):
            row_name = tokens[i]
            val = _parse_mps_double(tokens[i + 1], line_num)
            if row_name not in self.row_types:
                raise ParseException(f"Undeclared row '{row_name}' in RANGES at line {line_num}")
            self.range_values[row_name] = val
            i += 2

    def _parse_bounds_line(self, line: str, line_num: int) -> None:
        tokens = line.split()
        if len(tokens) < 2:
            raise ParseException(f"Invalid BOUNDS line {line_num}: {line}")

        bound_type = tokens[0].upper()
        set_name: str | None = None
        value: float | None = None

        if len(tokens) == 2:
            col_name = tokens[1]
        elif len(tokens) == 3:
            if _is_numeric(tokens[2]):
                col_name = tokens[1]
                value = _parse_mps_double(tokens[2], line_num)
            else:
                set_name = tokens[1]
                col_name = tokens[2]
        else:
            set_name = tokens[1]
            col_name = tokens[2]
            value = _parse_mps_double(tokens[3], line_num)

        if set_name is not None:
            if self.active_bound_set is None:
                self.active_bound_set = set_name
            elif self.active_bound_set != set_name:
                return

        if col_name not in self.var_index:
            self.var_index[col_name] = len(self.var_index)

        if bound_type == "LO":
            if value is None:
                raise ParseException(f"Missing value for LO bound at line {line_num}")
            self.lower_bounds[col_name] = value
        elif bound_type == "UP":
            if value is None:
                raise ParseException(f"Missing value for UP bound at line {line_num}")
            self.upper_bounds[col_name] = value
        elif bound_type == "FX":
            if value is None:
                raise ParseException(f"Missing value for FX bound at line {line_num}")
            self.lower_bounds[col_name] = value
            self.upper_bounds[col_name] = value
        elif bound_type == "FR":
            self.free_vars.add(col_name)
            self.lower_bounds[col_name] = -math.inf
            self.upper_bounds[col_name] = math.inf
        elif bound_type == "MI":
            self.minus_inf_vars.add(col_name)
            self.lower_bounds[col_name] = -math.inf
        elif bound_type == "PL":
            self.upper_bounds[col_name] = math.inf
        elif bound_type == "BV":
            self.binary_vars.add(col_name)
            self.lower_bounds[col_name] = 0.0
            self.upper_bounds[col_name] = 1.0
            self.is_milp = True
        elif bound_type == "UI":
            if value is None:
                raise ParseException(f"Missing value for UI bound at line {line_num}")
            self.upper_bounds[col_name] = value
            self.integer_vars.add(col_name)
            self.is_milp = True
        elif bound_type == "LI":
            if value is None:
                raise ParseException(f"Missing value for LI bound at line {line_num}")
            self.lower_bounds[col_name] = value
            self.integer_vars.add(col_name)
            self.is_milp = True
        elif bound_type == "SC":
            if value is None:
                raise ParseException(f"Missing value for SC bound at line {line_num}")
            self.upper_bounds[col_name] = value
            self.semicont_vars.add(col_name)
            self.is_milp = True
        else:
            raise ParseException(f"Unknown MPS bound type '{bound_type}' at line {line_num}")

    def _parse_sos_line(self, line: str, line_num: int) -> None:
        tokens = line.strip().split()
        if not tokens:
            return
        t0 = tokens[0].upper()
        is_set_header = False
        detected_type: str | None = None
        detected_name: str | None = None

        if t0 in ("S1", "SOS1", "S2", "SOS2"):
            is_set_header = True
            detected_type = "S2" if "2" in t0 else "S1"
            detected_name = tokens[1] if len(tokens) > 1 else f"SOS_{len(self.sos_groups) + 1}"
        elif len(tokens) >= 2 and tokens[1].upper() in ("S1", "SOS1", "S2", "SOS2"):
            is_set_header = True
            detected_type = "S2" if "2" in tokens[1].upper() else "S1"
            detected_name = tokens[0]

        if is_set_header:
            self._finalize_current_sos_group(line_num)
            self._current_sos_type = detected_type
            self._current_sos_set_name = detected_name
            self._current_sos_members.clear()
            return

        if self._current_sos_type is None:
            raise ParseException(f"SOS member before set header at line {line_num}")

        i = 0
        while i < len(tokens):
            raw_name = tokens[i]
            if raw_name in self.var_index:
                var_name = raw_name
            elif raw_name.upper() in self.var_index:
                var_name = raw_name.upper()
            else:
                raise ParseException(f"Unknown variable '{raw_name}' in SOS section at line {line_num}")

            if var_name in self._declared_sos_vars or any(m[0] == var_name for m in self._current_sos_members):
                raise ParseException(f"Duplicate SOS variable '{var_name}' at line {line_num}")

            if i + 1 < len(tokens) and _is_numeric(tokens[i + 1]):
                weight = _parse_mps_double(tokens[i + 1], line_num)
                i += 2
            else:
                weight = float(len(self._current_sos_members) + 1)
                i += 1
            self._current_sos_members.append((var_name, weight, line_num))

    def _finalize_current_sos_group(self, line_num: int) -> None:
        if self._current_sos_type is None:
            return
        if self._current_sos_type == "S1" and len(self._current_sos_members) < 2:
            raise ParseException("SOS1 group must contain at least 2 variables")
        if self._current_sos_type == "S2" and len(self._current_sos_members) < 3:
            raise ParseException("SOS2 group must contain at least 3 variables")

        self._current_sos_members.sort(key=lambda item: item[1])

        all_binary = True
        all_integer = True
        for vname, _w, _ln in self._current_sos_members:
            is_bin = vname in self.binary_vars or (
                vname in self.intorg_vars
                and vname not in self.integer_vars
                and vname not in self.upper_bounds
                and vname not in self.lower_bounds
            )
            is_int = (vname in self.integer_vars) or is_bin
            if not is_bin:
                all_binary = False
            if not is_int:
                all_integer = False

        if self._current_sos_type == "S1":
            sos_type = SosType.SOS1_BIN if all_binary else (SosType.SOS1_INT if all_integer else SosType.SOS1)
        else:
            sos_type = SosType.SOS2_BIN if all_binary else (SosType.SOS2_INT if all_integer else SosType.SOS2)

        group = SosGroup(sos_type)
        for vname, _w, _ln in self._current_sos_members:
            group.add_var(vname, self.var_index[vname])
            self._declared_sos_vars.add(vname)

        self.sos_groups.append(group)
        self.is_milp = True
        self._current_sos_type = None
        self._current_sos_set_name = None
        self._current_sos_members.clear()

    @property
    def is_milp_problem(self) -> bool:
        return self.is_milp or bool(self.sos_groups)


def parse_mps_problem(source: str | Path, is_milp: bool = False) -> PLProblem:
    """Parse an MPS formulation (string or Path) into a PLProblem."""
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    elif isinstance(source, str):
        text = source
    else:
        raise ParseException("MPS source must be a string or Path")

    if not text or not text.strip():
        raise ParseException("MPS input is empty")

    mps = _MpsScanner(text.splitlines())
    if not is_milp and mps.is_milp_problem:
        raise LPException("Integer, binary, semicontinuous, or SOS variables are not allowed in LP; use MILP.")

    n = len(mps.var_index)
    pl = PLProblem(n, goal_type=mps.goal_type)

    for vname, idx in mps.var_index.items():
        pl.set_var_name(idx, vname)

    assert mps.objective_row_name is not None
    obj_coeffs = mps.matrix_a.get(mps.objective_row_name, {})
    for vname, val in obj_coeffs.items():
        idx = mps.var_index.get(vname)
        if idx is not None:
            pl.set_obj_coeff(idx, val)

    for row_name, rtype in mps.row_types.items():
        if row_name == mps.objective_row_name:
            continue
        rt = rtype.upper()
        if rt not in ("L", "G", "E"):
            continue
        cons_type = ConsType.LE if rt == "L" else (ConsType.GE if rt == "G" else ConsType.EQ)
        b_value = mps.rhs_values.get(row_name, 0.0)
        row_coeffs = mps.matrix_a.get(row_name, {})

        ai = np.zeros(n, dtype=np.float64)
        for vname, val in row_coeffs.items():
            idx = mps.var_index.get(vname)
            if idx is not None:
                ai[idx] = val

        if row_name in mps.range_values:
            r = mps.range_values[row_name]
            if rt == "L":
                b_high = b_value
                b_low = b_value - abs(r)
            elif rt == "G":
                b_low = b_value
                b_high = b_value + abs(r)
            else:
                if r >= 0.0:
                    b_low = b_value
                    b_high = b_value + r
                else:
                    b_low = b_value + r
                    b_high = b_value
            pl.add_constraint(InternalConstraint(ai, b_high, ConsType.LE, name=f"{row_name}_UP"))
            pl.add_constraint(InternalConstraint(ai, b_low, ConsType.GE, name=f"{row_name}_LOW"))
        else:
            pl.add_constraint(InternalConstraint(ai, b_value, cons_type, name=row_name))

    for vname, idx in mps.var_index.items():
        xj = pl.variables[idx]
        if vname in mps.binary_vars:
            xj.var_type = VarType.BINARY
        elif vname in mps.integer_vars:
            xj.var_type = VarType.INTEGER

        if vname in mps.semicont_vars:
            if xj.var_type == VarType.BINARY:
                raise LPException(f"Variable '{vname}' cannot be both binary and semicontinuous")
            xj.is_semicont = True

        if vname in mps.free_vars:
            xj.set_lower(-math.inf)
            xj.set_upper(math.inf)
        elif vname in mps.minus_inf_vars:
            xj.set_lower(-math.inf)
            if vname in mps.upper_bounds:
                xj.set_upper(mps.upper_bounds[vname])
        else:
            if vname in mps.upper_bounds:
                xj.set_upper(mps.upper_bounds[vname])
            if vname in mps.lower_bounds:
                xj.set_lower(mps.lower_bounds[vname])

    if mps.sos_groups:
        pl.sos_groups = list(mps.sos_groups)

    pl.configure_free()
    return pl
