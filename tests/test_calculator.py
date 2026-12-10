import math

import pytest

from jarvis.calculator import CalculationError, evaluate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("1 + 2 * 3", 7),
        ("(1 + 2) * 3", 9),
        ("2 ** 10", 1024),
        ("2 ^ 10", 1024),
        ("-3 + +5", 2),
        ("7 // 2", 3),
        ("7 % 4", 3),
        ("10 / 4", 2.5),
        ("sqrt(16) + abs(-2)", 6.0),
        ("round(2.567, 2)", 2.57),
        ("floor(2.7) + ceil(2.1)", 5),
        ("log10(1000)", 3.0),
    ],
)
def test_evaluates_arithmetic(expression: str, expected: float) -> None:
    assert evaluate(expression) == pytest.approx(expected)


def test_constants() -> None:
    assert evaluate("2 * pi") == pytest.approx(math.tau)
    assert evaluate("e") == pytest.approx(math.e)


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("", "empty"),
        ("1 / 0", "division by zero"),
        ("__import__('os')", "unsupported function call"),
        ("x + 1", "unknown name"),
        ("(1).__class__", "unsupported syntax"),
        ("'a' * 3", "unsupported value"),
        ("True + 1", "unsupported value"),
        ("[1, 2]", "unsupported syntax"),
        ("2 ** 5000", "exponent"),
        ("(10 ** 1000) ** 1000", "too large"),
        ("(-8) ** 0.5", "not a real number"),
        ("sqrt()", "wrong number of arguments"),
        ("round(y)", "unknown name"),
        ("round(1.5, ndigits=1)", "keyword arguments"),
        ("sqrt(-1)", "math error"),
        ("exp(1000)", "math error"),
        ("1 +", "invalid expression"),
        ("1" * 301, "longer than"),
    ],
)
def test_rejects_invalid_or_unsafe_input(expression: str, message: str) -> None:
    with pytest.raises(CalculationError, match=message):
        evaluate(expression)
