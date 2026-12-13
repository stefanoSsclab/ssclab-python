"""Safe mathematical expression evaluator for bracketed coefficients `[expr]`."""

from __future__ import annotations

import ast
import math
import operator

from ssclab.exceptions import ParseException


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCS = {
    "abs": abs,
    "acos": math.acos,
    "asin": math.asin,
    "atan": math.atan,
    "atan2": math.atan2,
    "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
    "ceil": math.ceil,
    "cos": math.cos,
    "cosh": math.cosh,
    "exp": math.exp,
    "floor": math.floor,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "max": max,
    "min": min,
    "pow": math.pow,
    "round": round,
    "sin": math.sin,
    "sinh": math.sinh,
    "sqrt": math.sqrt,
    "tan": math.tan,
    "tanh": math.tanh,
}

_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        key = node.id.lower()
        if key in _CONSTS:
            return float(_CONSTS[key])
        raise ValueError(f"Unknown symbol '{node.id}'")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id.lower()
        if fname not in _FUNCS or node.keywords:
            raise ValueError(f"Unsupported function '{node.func.id}'")
        args = [_eval_node(arg) for arg in node.args]
        return float(_FUNCS[fname](*args))
    raise ValueError("Unsupported expression syntax")


def eval_bracket_expr(expr_str: str) -> float:
    """Safely evaluate a numeric expression inside `[...]` (exp4j-compatible)."""
    cleaned = expr_str.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        raise ParseException(f"Invalid empty bracket expression: [{expr_str}]")
    # exp4j uses ^ for exponentiation
    py_expr = cleaned.replace("^", "**")
    try:
        tree = ast.parse(py_expr, mode="eval")
        val = _eval_node(tree)
    except Exception as exc:
        raise ParseException(f"Error evaluating expression [{expr_str}]: {exc}") from exc
    if math.isnan(val) or math.isinf(val):
        raise ParseException(f"Expression [{expr_str}] evaluated to non-finite value: {val}")
    return val
