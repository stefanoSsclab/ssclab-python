"""Text-format LP/MILP parser (port of CsvSplitter + scantext/*)."""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Iterable, Sequence
import numpy as np

from ssclab.exceptions import LPException, ParseException
from ssclab.io.expr_eval import eval_bracket_expr
from ssclab.io.problem_builder import ArrayProblem, build_from_text_parsed
from ssclab.model import InternalConstraint, LinearObjectiveFunction, PLProblem, SosGroup
from ssclab.types import ConsType, GoalType, SosType, VarType


# Note: Java \p{Alpha} matches ASCII letters [A-Za-z]
_ALPHA = r"[A-Za-z]"
_IDENT = r"[A-Za-z]+\w*"
_NUM_OR_EXPR = r"(?:[+-]?\s*(?:\d+\.?\d*|\[[^\[\]]+?\]))"
_BOUND_SIDE_NUM = r"(?:(?:([+-]?)\s*(\d+\.?\d*|\[[^\[\]]+?\]))|(\.))"

_RE_HAS_REL = re.compile(r"(.+)((<\s*=)|(>\s*=)|(=))(.+)")
_RE_BOUND_MIN = re.compile(
    r"\s*([A-Za-z]+\w*\s*:)?\s*(((([+-]?)\s*(\d+\.?\d*|\[([^\[\]]+?)\]))|(\.))\s*<\s*=)?"
    r"\s*([A-Za-z]+\w*)\s*(<\s*=\s*((([+-]?)\s*(\d+\.?\d*|\[([^\[\]]+?)\]))|(\.)))?\s*"
)
_RE_BOUND_MAX = re.compile(
    r"\s*([A-Za-z]+\w*\s*:)?\s*(((([+-]?)\s*(\d+\.?\d*|\[([^\[\]]+?)\]))|(\.))\s*>\s*=)?"
    r"\s*([A-Za-z]+\w*)\s*(>\s*=\s*((([+-]?)\s*(\d+\.?\d*|\[([^\[\]]+?)\]))|(\.)))?\s*"
)
_RE_DOUBLE_LE = re.compile(r"\s*([A-Za-z]+\w*\s*:)?(.+)(<\s*=)(.+)(<\s*=)(.+)")
_RE_DOUBLE_GE = re.compile(r"\s*([A-Za-z]+\w*\s*:)?(.+)(>\s*=)(.+)(>\s*=)(.+)")

_RE_FO_LINE = re.compile(r"\s*(min|max)\s*:(.+)", re.IGNORECASE)
_RE_FO_ZERO = re.compile(r"\s*(min|max)\s*:\s*([+-]?)\s*((\d+)(\.)?(\d*))\s*", re.IGNORECASE)
_RE_FO1 = re.compile(
    r"\s*(min|max)\s*:\s*([+-]?)\s*(((\d+)(\.)?(\d*))|(\[([^\[\]]+?)\]))?\s*(([A-Za-z]+)(\w*))\s*",
    re.IGNORECASE,
)
_RE_FO2 = re.compile(r"[+-]\s*((\d+\.?\d*)|(\[([^\[\]]+?)\]))?\s*([A-Za-z]+\w*)\s*", re.IGNORECASE)

_RE_CONS_NAME_PREFIX = re.compile(r"\s*([A-Za-z]+\w*\s*:\s*)", re.IGNORECASE)
_RE_CONS_REL_OP = re.compile(r"[><]?\s*=")
_RE_CONS_TERM_VAR = re.compile(r"(([+-])\s*(\d+\.?\d*)?\s*([A-Za-z]+\w*)\s*)", re.IGNORECASE)
_RE_CONS_TERM_NUM = re.compile(r"(([+-])\s*(\d+)(\.?)(\d*))\s*", re.IGNORECASE)
_RE_CONS_TERM_BRACK_VAR = re.compile(r"(([+-]?)\s*\[([^\[\]]+?)\]\s*([A-Za-z]+\w*)\s*)", re.IGNORECASE)
_RE_CONS_TERM_BRACK_NUM = re.compile(r"([+-]?)\s*\[([^\[\]]+?)\]\s*", re.IGNORECASE)

_RE_INT_BIN_SEC_LINE = re.compile(r"\s*((bin)|(sec)|(int))\s+(([A-Za-z]+)(\w*))\s*(.*)", re.IGNORECASE)
_RE_INT_BIN_SEC_HEAD = re.compile(r"\s*((bin)|(sec)|(int))\s+", re.IGNORECASE)
_RE_SOS_LINE = re.compile(
    r"\s*((sos[12])|(sos[12]\s*:\s*bin(\s*:\s*force)?)|(sos[12]\s*:\s*int))\s+(([A-Za-z]+)(\w*))\s*(.*)",
    re.IGNORECASE,
)
_RE_SOS_HEAD_1 = re.compile(r"\s*(sos[12]\s*:\s*bin\s*:\s*force)\s+", re.IGNORECASE)
_RE_SOS_HEAD_2 = re.compile(r"\s*((sos[12]\s*:\s*bin)|(sos[12]\s*:\s*int))\s+", re.IGNORECASE)
_RE_SOS_HEAD_3 = re.compile(r"\s*(sos[12])\s+", re.IGNORECASE)
_RE_VAR_WILDCARD = re.compile(r"\s*([A-Za-z]+\w*)\**\s*")

_RE_UPPER_EXTRACT = re.compile(
    r"\s*(((([+-]?)\s*(\d+\.?\d*|\[[^\[\]]+?\]))|(\.))\s*(>|<)\s*=)?"
    r"\s*([A-Za-z]+\w*)\s*((>|<)\s*=\s*((([+-]?)\s*(\d+\.?\d*|\[[^\[\]]+?\]))|(\.)))?\s*",
    re.IGNORECASE,
)

_RESERVED_VAR_NAMES = frozenset({"BIN", "INT", "SEC", "TYPE", "RHS", "ALL"})


def _split_outside_brackets(line: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(line):
        if ch == "[":
            depth += 1
        elif ch == "]" and depth > 0:
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(line[start:i])
            start = i + 1
    parts.append(line[start:])
    return parts


def _ensure_leading_sign(expr: str) -> str:
    trimmed = expr.strip()
    if trimmed and not trimmed.startswith("+") and not trimmed.startswith("-"):
        return "+" + trimmed
    return trimmed


def _splitter_bounds(lines: Sequence[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        if _RE_HAS_REL.fullmatch(line):
            if line.endswith(","):
                raise ParseException(f"Syntax error in constraint/bound line (trailing comma): {line}")
            tokens = _split_outside_brackets(line)
            for token in tokens:
                if len(tokens) > 1:
                    m_min = _RE_BOUND_MIN.fullmatch(token)
                    m_max = _RE_BOUND_MAX.fullmatch(token)
                    if m_min is not None:
                        if m_min.group(2) is None and m_min.group(10) is None:
                            raise ParseException(f"Syntax error in bound line: {line}")
                    elif m_max is not None:
                        if m_max.group(2) is None and m_max.group(10) is None:
                            raise ParseException(f"Syntax error in bound line: {line}")
                    else:
                        raise ParseException(f"Syntax error in comma-separated bound line: {line}")
                out.append(token)
        else:
            out.append(line)
    return out


def _splitter_bounds_and_double(lines: Sequence[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        if _RE_HAS_REL.fullmatch(line):
            if "," in line:
                out.extend(_split_outside_brackets(line))
            elif _RE_BOUND_MIN.fullmatch(line) or _RE_BOUND_MAX.fullmatch(line):
                out.append(line)
            else:
                m_dbl = _RE_DOUBLE_LE.fullmatch(line) or _RE_DOUBLE_GE.fullmatch(line)
                if m_dbl is not None:
                    grp1 = m_dbl.group(1) or ""
                    left = _ensure_leading_sign(m_dbl.group(2))
                    op1 = m_dbl.group(3)
                    middle = _ensure_leading_sign(m_dbl.group(4))
                    op2 = m_dbl.group(5)
                    right = _ensure_leading_sign(m_dbl.group(6))
                    out.append(f"{grp1}{left} {op1} {middle}")
                    out.append(f"{grp1}{middle} {op2} {right}")
                else:
                    out.append(line)
        else:
            out.append(line)
    return out


def _check_syntax_fo(fo_string: str) -> None:
    m_zero = _RE_FO_ZERO.fullmatch(fo_string)
    m_fo1 = _RE_FO1.match(fo_string)
    if m_zero is not None:
        end = m_zero.end()
    elif m_fo1 is not None:
        end = m_fo1.end()
    else:
        raise ParseException(f"Invalid objective function syntax: {fo_string}")

    resto = fo_string[end:]
    while resto != "":
        m2 = _RE_FO2.match(resto)
        if m2 is not None:
            resto = resto[m2.end():]
        else:
            raise ParseException(f"Invalid token in objective function: {resto}")


def _check_syntax_constraint(line: str) -> None:
    if "[]" in line:
        raise ParseException(f"Empty bracket expression in constraint: {line}")
    m_name = _RE_CONS_NAME_PREFIX.match(line)
    end = m_name.end() if m_name is not None else 0
    resto2 = line[end:].strip()

    matches = list(_RE_CONS_REL_OP.finditer(resto2))
    separation = _RE_CONS_REL_OP.split(resto2)
    if len(matches) != 1 or len(separation) != 2 or separation[0].strip() == "" or separation[1].strip() == "":
        raise ParseException(f"Invalid constraint syntax: {line}")

    for side in separation:
        s = _ensure_leading_sign(side)
        while s != "":
            m_v = _RE_CONS_TERM_VAR.match(s)
            m_n = _RE_CONS_TERM_NUM.match(s)
            m_bv = _RE_CONS_TERM_BRACK_VAR.match(s)
            m_bn = _RE_CONS_TERM_BRACK_NUM.match(s)
            if m_v is not None:
                s = s[m_v.end():]
            elif m_n is not None:
                s = s[m_n.end():]
            elif m_bv is not None and s[0] in "+-":
                s = s[m_bv.end():]
            elif m_bn is not None and s[0] in "+-":
                s = s[m_bn.end():]
            else:
                raise ParseException(f"Invalid constraint syntax: {line}")


def _check_syntax_constraint_double(line: str, versus: str) -> None:
    pat = _RE_DOUBLE_LE if versus == "<" else _RE_DOUBLE_GE
    m = pat.fullmatch(line)
    if m is not None:
        grp1 = m.group(1) or ""
        v1 = f"{grp1}{m.group(2)}{m.group(3)}{m.group(4)}"
        v2 = f"{grp1}{m.group(4)}{m.group(5)}{m.group(6)}"
        try:
            _check_syntax_constraint(v1)
            _check_syntax_constraint(v2)
        except ParseException as exc:
            raise ParseException(f"Invalid double constraint syntax: {line}") from exc


def _check_syntax_int(line: str) -> None:
    m = _RE_INT_BIN_SEC_HEAD.match(line)
    if m is None:
        raise ParseException(f"Invalid variable declaration: {line}")
    resto = line[m.end():].strip()
    if resto:
        for tok in re.split(r"\s*,\s*", resto):
            if not _RE_VAR_WILDCARD.fullmatch(tok):
                raise ParseException(f"Invalid variable declaration '{line}', error in '{tok}'")


def _check_syntax_sos(line: str) -> None:
    m = _RE_SOS_HEAD_1.match(line) or _RE_SOS_HEAD_2.match(line) or _RE_SOS_HEAD_3.match(line)
    if m is None:
        raise ParseException(f"Invalid SOS declaration: {line}")
    resto = line[m.end():].strip()
    if resto:
        for tok in re.split(r"\s*,\s*", resto):
            if not _RE_VAR_WILDCARD.fullmatch(tok):
                raise ParseException(f"Invalid SOS declaration '{line}', error in '{tok}'")


def _check_syntax_text(lines: Sequence[str]) -> str:
    line_fo = ""
    exist_fo = False
    for line in lines:
        if line.strip() == "":
            continue
        if _RE_FO_LINE.fullmatch(line):
            if exist_fo:
                raise ParseException(f"Duplicate objective function line: [{line}]")
            _check_syntax_fo(line)
            line_fo = line
            exist_fo = True
        elif _RE_BOUND_MIN.fullmatch(line):
            pass
        elif _RE_BOUND_MAX.fullmatch(line):
            pass
        elif _RE_DOUBLE_LE.fullmatch(line):
            _check_syntax_constraint_double(line, "<")
        elif _RE_DOUBLE_GE.fullmatch(line):
            _check_syntax_constraint_double(line, ">")
        elif _RE_HAS_REL.fullmatch(line):
            _check_syntax_constraint(line)
        elif _RE_INT_BIN_SEC_LINE.fullmatch(line):
            _check_syntax_int(line)
        elif _RE_SOS_LINE.fullmatch(line):
            _check_syntax_sos(line)
        else:
            raise ParseException(f"Unrecognized syntax in line: {line}")
    if not exist_fo:
        raise ParseException("Missing objective function (min: or max:) in problem text")
    return line_fo


def _validate_var_name(nome_var: str, line: str, check_sos_prefix: bool = True) -> None:
    if nome_var in _RESERVED_VAR_NAMES or (check_sos_prefix and nome_var.startswith("SOS")):
        raise ParseException(f"Reserved keyword '{nome_var}' cannot be used as a variable name [{line}]")
    if (not check_sos_prefix) and nome_var in ("SOS1", "SOS2"):
        raise ParseException(f"Reserved keyword '{nome_var}' cannot be used as a variable name [{line}]")


def _scan_vars_from_text(lines: Sequence[str]) -> list[str]:
    var_names: list[str] = []
    seen: set[str] = set()

    for line in lines:
        if line.strip() == "":
            continue
        has_rel = _RE_CONS_REL_OP.search(line) is not None
        if not has_rel:
            if _RE_FO_LINE.fullmatch(line):
                continue
            if re.fullmatch(r"\s*(bin|int|sec)\s+(.+)", line, re.IGNORECASE):
                continue
            if re.fullmatch(r"\s*(sos[12])(.+)", line, re.IGNORECASE):
                continue

        if _RE_BOUND_MIN.fullmatch(line) or _RE_BOUND_MAX.fullmatch(line):
            cleaned = re.sub(r"\s*([A-Za-z]+\w*\s*:)\s*", "", line, count=1)
            m = _RE_UPPER_EXTRACT.fullmatch(cleaned)
            if m is not None:
                nome_var = m.group(8).upper()
                _validate_var_name(nome_var, cleaned, check_sos_prefix=False)
                if nome_var not in seen:
                    seen.add(nome_var)
                    var_names.append(nome_var)
        elif _RE_HAS_REL.fullmatch(line):
            line2 = line
            if re.fullmatch(r"\s*([A-Za-z]+\w*\s*:)(.+)", line2):
                line2 = line2.split(":", 1)[1]
            sides = _RE_CONS_REL_OP.split(line2)
            for side in sides[:2]:
                resto = _ensure_leading_sign(side)
                while resto != "":
                    m_v = _RE_CONS_TERM_VAR.match(resto)
                    m_bv = _RE_CONS_TERM_BRACK_VAR.match(resto)
                    m_n = _RE_CONS_TERM_NUM.match(resto)
                    m_bn = _RE_CONS_TERM_BRACK_NUM.match(resto)
                    if m_v is not None:
                        nome_var = m_v.group(4).upper()
                        _validate_var_name(nome_var, line)
                        if nome_var not in seen:
                            seen.add(nome_var)
                            var_names.append(nome_var)
                        resto = resto[m_v.end():]
                    elif m_bv is not None:
                        nome_var = m_bv.group(4).upper()
                        _validate_var_name(nome_var, line)
                        if nome_var not in seen:
                            seen.add(nome_var)
                            var_names.append(nome_var)
                        resto = resto[m_bv.end():]
                    elif m_n is not None:
                        resto = resto[m_n.end():]
                    elif m_bn is not None:
                        resto = resto[m_bn.end():]
                    else:
                        raise ParseException(f"Syntax error scanning variables in constraint [{line}]")

    var_names.sort()
    return var_names


def _scan_fo_from_line(fo_string: str, list_var: Sequence[str]) -> LinearObjectiveFunction:
    if "[]" in fo_string:
        raise ParseException(f"Empty bracket expression in objective function [{fo_string}]")

    var_to_idx = {v: idx for idx, v in enumerate(list_var)}
    list_cj = np.zeros(len(list_var), dtype=np.float64)
    target_fo: str | None = None
    end = 0

    m_zero = re.fullmatch(r"\s*(min|max)\s*:\s*(([+-]?)\s*(\d+\.?\d*))\s*", fo_string, re.IGNORECASE)
    if m_zero is not None:
        end = m_zero.end()
        target_fo = m_zero.group(1).upper()
        cj = float(m_zero.group(4))
        if cj != 0.0:
            raise ParseException(f"Constant non-zero objective function not supported: {fo_string}")

    m_first = re.match(
        r"\s*(min|max)\s*:\s*(([+-]?)\s*(\d+\.?\d*)?\s*([A-Za-z]+\w*))\s*", fo_string, re.IGNORECASE
    )
    if m_first is not None:
        end = m_first.end()
        target_fo = m_first.group(1).upper()
        segno = m_first.group(3) or "+"
        num_str = m_first.group(4) or "1"
        cj = float(segno + num_str)
        nome_var = m_first.group(5).upper()
        if nome_var not in var_to_idx:
            raise ParseException(f"Variable '{nome_var}' in objective function not found in constraints/bounds")
        list_cj[var_to_idx[nome_var]] += cj

    m_eva = re.match(
        r"\s*(min|max)\s*:\s*(([+-]?)\s*(\[([^\[\]]+?)\])\s*([A-Za-z]+\w*))\s*", fo_string, re.IGNORECASE
    )
    if m_eva is not None:
        end = m_eva.end()
        target_fo = m_eva.group(1).upper()
        segno = m_eva.group(3) or "+"
        expr_str = m_eva.group(5)
        cj = eval_bracket_expr(expr_str)
        if segno == "-":
            cj = -cj
        nome_var = m_eva.group(6).upper()
        if nome_var not in var_to_idx:
            raise ParseException(f"Variable '{nome_var}' in objective function not found in constraints/bounds")
        list_cj[var_to_idx[nome_var]] += cj

    resto = fo_string[end:]
    pat_rest = re.compile(
        r"(([+-])\s*(?:(\d+\.?\d*)|\[([^\[\]]+?)\])?\s*([A-Za-z]+\w*)\s*)", re.IGNORECASE
    )
    for m in pat_rest.finditer(resto):
        segno = m.group(2) or "+"
        num_str = m.group(3)
        expr_str = m.group(4)
        if expr_str is not None:
            cj = eval_bracket_expr(expr_str)
            if segno == "-":
                cj = -cj
        else:
            cj = float(segno + (num_str if num_str is not None else "1"))
        nome_var = m.group(5).upper()
        if nome_var not in var_to_idx:
            raise ParseException(f"Variable '{nome_var}' in objective function not found in constraints/bounds")
        list_cj[var_to_idx[nome_var]] += cj

    goal = GoalType.MAX if target_fo == "MAX" else GoalType.MIN
    return LinearObjectiveFunction(list_cj, goal)


def _scan_constraints_from_lines(
    lines: Sequence[str], list_var: Sequence[str]
) -> tuple[list[InternalConstraint], ArrayProblem]:
    dim = len(list_var)
    var_to_idx = {v: idx for idx, v in enumerate(list_var)}
    constraints: list[InternalConstraint] = []
    arrays_prob = ArrayProblem(dim)

    def _scan_upper(line: str) -> None:
        cleaned = re.sub(r"\s*([A-Za-z]+\w*\s*:)\s*", "", line, count=1)
        minore = bool(re.fullmatch(r"(.+)<\s*=(.+)", cleaned))
        m = _RE_UPPER_EXTRACT.fullmatch(cleaned)
        if m is None:
            return
        segno1, num1, punto1 = m.group(4), m.group(5), m.group(6)
        segno2, num2, punto2 = m.group(13), m.group(14), m.group(15)
        if num1 is None and punto1 is None and num2 is None and punto2 is None:
            raise ParseException(f"Invalid bound declaration: {line}")

        nome_var = m.group(8).upper()
        if nome_var not in var_to_idx:
            raise ParseException(f"Variable '{nome_var}' in bound '{line}' not declared")
        index = var_to_idx[nome_var]

        segno1 = segno1 or "+"
        segno2 = segno2 or "+"

        a1 = 0.0
        if punto1 is not None:
            a1 = math.nan
        elif num1 is not None and "[" in num1:
            a1 = eval_bracket_expr(num1)
            if segno1 == "-":
                a1 = -a1
        elif num1 is not None:
            a1 = float(segno1 + num1)

        a2 = 0.0
        if punto2 is not None:
            a2 = math.nan
        elif num2 is not None and "[" in num2:
            a2 = eval_bracket_expr(num2)
            if segno2 == "-":
                a2 = -a2
        elif num2 is not None:
            a2 = float(segno2 + num2)

        if minore:
            if num1 is not None or punto1 is not None:
                if arrays_prob.array_lower[index] is None:
                    arrays_prob.array_lower[index] = a1
                else:
                    raise ParseException(f"Duplicate lower bound for variable '{nome_var}'")
            if num2 is not None or punto2 is not None:
                if arrays_prob.array_upper[index] is None:
                    arrays_prob.array_upper[index] = a2
                else:
                    raise ParseException(f"Duplicate upper bound for variable '{nome_var}'")
        else:
            if num1 is not None or punto1 is not None:
                if arrays_prob.array_upper[index] is None:
                    arrays_prob.array_upper[index] = a1
                else:
                    raise ParseException(f"Duplicate upper bound for variable '{nome_var}'")
            if num2 is not None or punto2 is not None:
                if arrays_prob.array_lower[index] is None:
                    arrays_prob.array_lower[index] = a2
                else:
                    raise ParseException(f"Duplicate lower bound for variable '{nome_var}'")

    def _scan_int_bin_sec(line: str) -> None:
        s = line.strip()
        arrays_prob.is_milp = True

        if re.match(r"^int\s+.+", s, re.IGNORECASE):
            target_arr = arrays_prob.array_int
            kind = "int"
        elif re.match(r"^bin\s+.+", s, re.IGNORECASE):
            target_arr = arrays_prob.array_bin
            kind = "bin"
        elif re.match(r"^sec\s+.+", s, re.IGNORECASE):
            target_arr = arrays_prob.array_sec
            kind = "sec"
        else:
            return

        if re.fullmatch(rf"{kind}\s+all\s*", s, re.IGNORECASE):
            for j in range(dim):
                target_arr[j] = 1
            return

        body = re.sub(rf"^{kind}\s+", "", s, flags=re.IGNORECASE).strip()
        tokens = [t for t in re.split(r"\s*,\s*", body) if t]
        if not tokens:
            raise ParseException(f"Empty variable list in '{line}'")

        for tok in tokens:
            if tok.endswith("*"):
                prefix = tok.replace("*", "").upper()
                found = False
                for vname in list_var:
                    if vname.startswith(prefix):
                        found = True
                        idx = var_to_idx[vname]
                        if target_arr[idx] == 1:
                            raise ParseException(f"Variable '{vname}' declared {kind} more than once")
                        target_arr[idx] = 1
                if not found:
                    raise ParseException(f"No variables matching wildcard '{prefix}*'")
            else:
                vname = tok.upper()
                if vname not in var_to_idx:
                    raise ParseException(f"Variable '{tok}' declared {kind} not found in constraints")
                idx = var_to_idx[vname]
                if target_arr[idx] == 1:
                    raise ParseException(f"Variable '{tok}' declared {kind} more than once")
                target_arr[idx] = 1

    def _scan_sos(line: str) -> None:
        s = line.strip()
        s_low = s.lower()
        arrays_prob.is_milp = True

        if re.fullmatch(r"sos[12]\s*:\s*bin(\s*:\s*force)?\s*.*", s_low):
            if re.match(r"sos1\s*:\s*bin\s*:\s*force\b", s_low):
                type_sos = SosType.SOS1_BIN_FORCE
            elif re.match(r"sos2\s*:\s*bin\s*:\s*force\b", s_low):
                type_sos = SosType.SOS2_BIN_FORCE
            elif re.match(r"sos1\s*:\s*bin\b", s_low):
                type_sos = SosType.SOS1_BIN
            else:
                type_sos = SosType.SOS2_BIN
            body = re.sub(r"^\s*sos[12]\s*:\s*bin(\s*:\s*force)?\s+", "", s, flags=re.IGNORECASE).strip()
            var_domain = VarType.BINARY
        elif re.fullmatch(r"sos[12]\s*:\s*int\s*.*", s_low):
            type_sos = SosType.SOS1_INT if re.match(r"sos1\s*:\s*int\b", s_low) else SosType.SOS2_INT
            body = re.sub(r"^\s*sos[12]\s*:\s*int\s+", "", s, flags=re.IGNORECASE).strip()
            var_domain = VarType.INTEGER
        elif re.match(r"^sos[12]\s+.*", s_low):
            type_sos = SosType.SOS1 if re.match(r"^sos1\s+", s_low) else SosType.SOS2
            body = re.sub(r"^\s*sos[12]\s+", "", s, flags=re.IGNORECASE).strip()
            var_domain = VarType.REAL
        else:
            return

        group = SosGroup(type_sos)
        tokens = [t for t in re.split(r"\s*,\s*", body) if t]
        if not tokens:
            raise ParseException(f"Empty variable list in SOS declaration: {line}")

        for tok in tokens:
            if tok.endswith("*"):
                if type_sos.order == 2:
                    raise ParseException("Wildcard '*' is not supported in SOS2 declarations (ordering matters)")
                prefix = tok.replace("*", "").upper()
                for vname in list_var:
                    if vname.startswith(prefix):
                        idx = var_to_idx[vname]
                        if arrays_prob.array_sos[idx] is not None:
                            raise ParseException(f"Variable '{vname}' cannot belong to multiple SOS groups")
                        arrays_prob.array_sos[idx] = var_domain
                        if var_domain == VarType.BINARY:
                            arrays_prob.array_bin[idx] = 1
                        elif var_domain == VarType.INTEGER:
                            arrays_prob.array_int[idx] = 1
                        group.add_var(vname, idx)
                if len(group) == 0:
                    raise ParseException(f"No variables matching wildcard '{prefix}*'")
            else:
                vname = tok.upper()
                if vname not in var_to_idx:
                    raise ParseException(f"Variable '{tok}' in SOS declaration not found in problem")
                idx = var_to_idx[vname]
                if arrays_prob.array_sos[idx] is not None:
                    raise ParseException(f"Variable '{tok}' cannot belong to multiple SOS groups")
                arrays_prob.array_sos[idx] = var_domain
                if var_domain == VarType.BINARY:
                    arrays_prob.array_bin[idx] = 1
                elif var_domain == VarType.INTEGER:
                    arrays_prob.array_int[idx] = 1
                group.add_var(vname, idx)

        if type_sos.order == 1 and len(group) < 2:
            raise ParseException("SOS1 group must contain at least 2 variables")
        if type_sos.order == 2 and len(group) < 3:
            raise ParseException("SOS2 group must contain at least 3 variables")
        arrays_prob.list_sos_group.append(group)

    def _scan_full_constraint(line: str) -> None:
        ai = np.zeros(dim, dtype=np.float64)
        b = 0.0
        name: str | None = None
        line2 = line
        if re.fullmatch(r"\s*([A-Za-z]+\w*\s*:)(.+)", line2):
            parts = line2.split(":", 1)
            name = parts[0].strip()
            line2 = parts[1]

        if re.fullmatch(r"(.+)>\s*=(.+)", line2):
            rel = ConsType.GE
        elif re.fullmatch(r"(.+)<\s*=(.+)", line2):
            rel = ConsType.LE
        elif "=" in line2:
            rel = ConsType.EQ
        else:
            raise ParseException(f"Missing relation operator in constraint: {line}")

        sides = _RE_CONS_REL_OP.split(line2)
        for side_idx in range(2):
            resto = _ensure_leading_sign(sides[side_idx])
            while resto != "":
                m_v = _RE_CONS_TERM_VAR.match(resto)
                m_bv = _RE_CONS_TERM_BRACK_VAR.match(resto)
                m_n = _RE_CONS_TERM_NUM.match(resto)
                m_bn = _RE_CONS_TERM_BRACK_NUM.match(resto)
                if m_v is not None:
                    segno = m_v.group(2) or "+"
                    num_str = m_v.group(3) or "1"
                    aj = float(segno + num_str)
                    vname = m_v.group(4).upper()
                    if vname not in var_to_idx:
                        raise ParseException(f"Unknown variable '{vname}' in constraint")
                    idx = var_to_idx[vname]
                    ai[idx] += aj if side_idx == 0 else -aj
                    resto = resto[m_v.end():]
                elif m_bv is not None:
                    segno = m_bv.group(2) or "+"
                    aj = eval_bracket_expr(m_bv.group(3))
                    if segno == "-":
                        aj = -aj
                    vname = m_bv.group(4).upper()
                    if vname not in var_to_idx:
                        raise ParseException(f"Unknown variable '{vname}' in constraint")
                    idx = var_to_idx[vname]
                    ai[idx] += aj if side_idx == 0 else -aj
                    resto = resto[m_bv.end():]
                elif m_n is not None:
                    bi = float(re.sub(r"\s", "", m_n.group(0)))
                    b += -bi if side_idx == 0 else bi
                    resto = resto[m_n.end():]
                elif m_bn is not None:
                    segno = m_bn.group(1) or "+"
                    bi = eval_bracket_expr(m_bn.group(2))
                    if segno == "-":
                        bi = -bi
                    b += -bi if side_idx == 0 else bi
                    resto = resto[m_bn.end():]
                else:
                    raise ParseException(f"Syntax error in constraint: {line}")

        constraints.append(InternalConstraint(ai, b, rel, name=name))

    for line in lines:
        if line.strip() == "":
            continue
        if _RE_FO_LINE.fullmatch(line):
            continue
        if _RE_BOUND_MIN.fullmatch(line) or _RE_BOUND_MAX.fullmatch(line):
            _scan_upper(line)
        elif _RE_SOS_LINE.match(line):
            _scan_sos(line)
        elif _RE_INT_BIN_SEC_LINE.match(line):
            _scan_int_bin_sec(line)
        elif _RE_HAS_REL.fullmatch(line):
            _scan_full_constraint(line)
        else:
            raise ParseException(f"Unrecognized line: {line}")

    return constraints, arrays_prob


def parse_text_problem(source: str | Path | Iterable[str], is_milp: bool = False) -> PLProblem:
    """Parse an LP/MILP problem from text (string, Path, or iterable of lines)."""
    if isinstance(source, Path):
        raw_text = source.read_text(encoding="utf-8")
        raw_lines = raw_text.splitlines()
    elif isinstance(source, str):
        raw_lines = source.splitlines()
    else:
        raw_lines = list(source)
        if not raw_lines:
            raise LPException("Problem text list cannot be empty")
        raw_lines = "\n".join(raw_lines).splitlines()

    lines_bounds = _splitter_bounds(raw_lines)
    line_fo = _check_syntax_text(lines_bounds)

    lines_expanded = _splitter_bounds_and_double(raw_lines)
    list_var = _scan_vars_from_text(lines_expanded)
    fo = _scan_fo_from_line(line_fo, list_var)
    constraints, array_prob = _scan_constraints_from_lines(lines_expanded, list_var)

    return build_from_text_parsed(fo, constraints, list_var, array_prob, is_milp=is_milp)
