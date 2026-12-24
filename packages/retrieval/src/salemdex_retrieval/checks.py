"""Checks on plain values, such as numbers and names."""

import math
from numbers import Real


def check_positive_int(value: object, *, name: str) -> None:
    """Check that `value` is an `int` of at least 1. A `bool` is refused.

    Args:
        value: The value to check.
        name: What to call the value in the error message.

    Raises:
        ValueError: `value` isn't an `int`, or is below 1.
    """
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def check_positive_float(value: object, *, name: str) -> None:
    """Check that `value` is a `float` above 0. An `int` is refused.

    Args:
        value: The value to check.
        name: What to call the value in the error message.

    Raises:
        ValueError: `value` isn't a `float`, or isn't above 0.
    """
    if type(value) is not float or not value > 0:
        raise ValueError(f"{name} must be a positive float, got {value!r}")


def check_non_negative_int(value: object, *, name: str) -> None:
    """Check that `value` is an `int` of at least 0. A `bool` is refused.

    Args:
        value: The value to check.
        name: What to call the value in the error message.

    Raises:
        ValueError: `value` isn't an `int`, or is below 0.
    """
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def to_finite_float(value: object, *, name: str) -> float:
    """Return `value` as a `float`, checked to be a finite number.

    An `int` or a numpy number is accepted, but not a `bool`.

    Args:
        value: The value to check.
        name: What to call the value in the error message.

    Returns:
        The number.

    Raises:
        TypeError: `value` isn't a number.
        ValueError: `value` is NaN or infinite.
    """
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} is {value!r}; expected a float")
    # JSON has no NaN or infinity, and a NaN compares false with everything
    if not math.isfinite(value):
        raise ValueError(f"{name} is {value!r}; expected a finite number")
    return float(value)


def to_stripped_str(value: object, *, name: str) -> str:
    """Return `value` stripped, checked to have some text.

    Args:
        value: The value to check.
        name: What to call the value in the error message.

    Returns:
        The text, without spaces at either end.

    Raises:
        TypeError: `value` isn't a `str`.
        ValueError: `value` is blank.
    """
    if not isinstance(value, str):
        raise TypeError(f"{name} is {value!r}; expected a str")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} is {value!r}; expected some text")
    return stripped
