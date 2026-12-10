"""Safe arithmetic evaluation. Parses with `ast` and never calls `eval`."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable

Number = int | float

MAX_EXPRESSION_LENGTH = 300
MAX_EXPONENT = 1000
MAX_INT_BITS = 10_000

_BINARY_OPS: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FUNCTIONS: dict[str, Callable[..., Number]] = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "floor": math.floor,
    "ceil": math.ceil,
}

_CONSTANTS: dict[str, Number] = {"pi": math.pi, "e": math.e, "tau": math.tau}


class CalculationError(ValueError):
    """Raised for expressions that are invalid, unsupported or unsafe."""


def evaluate(expression: str) -> Number:
    """Evaluate an arithmetic expression such as ``2 * (3 + 4) ** 2 / sqrt(16)``."""
    expression = expression.strip().replace("^", "**")
    if not expression:
        raise CalculationError("expression is empty")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise CalculationError(f"expression is longer than {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"invalid expression: {exc.msg}") from None
    try:
        return _eval(tree.body)
    except ZeroDivisionError:
        raise CalculationError("division by zero") from None
    except TypeError:
        raise CalculationError("wrong number of arguments to a function") from None
    except (OverflowError, ValueError) as exc:
        if isinstance(exc, CalculationError):
            raise
        raise CalculationError(f"math error: {exc}") from None


def _eval(node: ast.expr) -> Number:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int | float):
            raise CalculationError(f"unsupported value: {node.value!r}")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalculationError(f"unknown name: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise CalculationError(f"exponent larger than {MAX_EXPONENT} is not allowed")
            big = isinstance(left, int) and isinstance(right, int) and right > 0
            if big and int(left).bit_length() * int(right) > MAX_INT_BITS:
                raise CalculationError("result is too large")
        return _check(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise CalculationError("unsupported function call")
        if node.keywords:
            raise CalculationError("keyword arguments are not supported")
        return _check(_FUNCTIONS[node.func.id](*(_eval(arg) for arg in node.args)))
    raise CalculationError(f"unsupported syntax: {type(node).__name__}")


def _check(result: object) -> Number:
    """Reject results that are not plain real numbers or that grow without bound."""
    if isinstance(result, bool) or not isinstance(result, int | float):
        raise CalculationError("result is not a real number")
    if isinstance(result, int) and result.bit_length() > MAX_INT_BITS:
        raise CalculationError("result is too large")
    return result
