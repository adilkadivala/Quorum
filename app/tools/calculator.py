"""Safe arithmetic/statistics evaluator. No eval(), no names beyond a whitelist."""

from __future__ import annotations

import ast
import math
import operator
import statistics

from pydantic import BaseModel, Field

MAX_EXPR_CHARS = 500
MAX_EXPONENT = 1000
MAX_ABS_VALUE = 1e300


class CalculateInput(BaseModel):
    expression: str = Field(
        ...,
        max_length=MAX_EXPR_CHARS,
        description=(
            "Arithmetic expression, e.g. '(42.1 - 37.5) / 37.5 * 100' or "
            "'cagr(100, 180, 5)'. Supports + - * / // % **, lists, and the "
            "functions listed in the tool description."
        ),
    )


class CalculateOutput(BaseModel):
    expression: str
    result: float | int | list[float | int]


def _percent_change(old: float, new: float) -> float:
    if old == 0:
        raise ValueError("percent_change: old value is 0")
    return (new - old) / abs(old) * 100


def _cagr(start: float, end: float, years: float) -> float:
    if start <= 0 or years <= 0:
        raise ValueError("cagr: start and years must be > 0")
    return ((end / start) ** (1 / years) - 1) * 100


FUNCTIONS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "mean": statistics.fmean,
    "median": statistics.median,
    "stdev": statistics.stdev,
    "pstdev": statistics.pstdev,
    "percent_change": _percent_change,
    "cagr": _cagr,
}
CONSTANTS = {"pi": math.pi, "e": math.e}

_BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _check(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if abs(value) > MAX_ABS_VALUE:
            raise ValueError("result too large")
    return value


def _eval(node: ast.AST):
    match node:
        case ast.Expression(body=body):
            return _eval(body)
        case ast.Constant(value=v) if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
        case ast.Name(id=name) if name in CONSTANTS:
            return CONSTANTS[name]
        case ast.BinOp(left=l, op=op, right=r) if type(op) in _BIN:
            left, right = _eval(l), _eval(r)
            if isinstance(op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > MAX_EXPONENT:
                raise ValueError(f"exponent larger than {MAX_EXPONENT}")
            return _check(_BIN[type(op)](left, right))
        case ast.UnaryOp(op=op, operand=x) if type(op) in _UNARY:
            return _UNARY[type(op)](_eval(x))
        case ast.List(elts=elts) | ast.Tuple(elts=elts):
            return [_eval(e) for e in elts]
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in FUNCTIONS:
            return _check(FUNCTIONS[name](*[_eval(a) for a in args]))
    raise ValueError(f"unsupported syntax: {ast.dump(node)[:80]}")


def calculate(expression: str) -> CalculateOutput:
    """Validate and evaluate an expression. Raises ValueError on bad input."""
    inp = CalculateInput(expression=expression)
    try:
        tree = ast.parse(inp.expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"syntax error: {exc.msg}") from exc
    try:
        result = _eval(tree)
    except (ZeroDivisionError, OverflowError, statistics.StatisticsError, TypeError) as exc:
        raise ValueError(str(exc)) from exc
    if isinstance(result, float):
        result = round(result, 10)
    return CalculateOutput(expression=inp.expression, result=result)
