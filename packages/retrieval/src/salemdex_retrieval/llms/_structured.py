"""Turns a dataclass into a JSON Schema, and an LLM's reply into that dataclass.

A supported dataclass has fields of these types: `str`, `int`, `bool`, a `Literal` of
strings, another such dataclass, or a `list[X]` or `tuple[X, ...]` of these. To support
another type, add it to both `_field_schema` and `_value_from`.

Error messages name fields and types, never the reply's text, which may quote a
document.
"""

import json
from collections.abc import Callable
from dataclasses import is_dataclass
from types import EllipsisType
from typing import Literal, TypeAliasType, get_args, get_origin, get_type_hints

from salemdex_retrieval.errors import LlmOutputError


def json_schema_of(output_type: type) -> dict[str, object]:
    """Return the JSON Schema of `output_type`.

    Every field is required and no other is allowed, in nested dataclasses too.

    Args:
        output_type: A supported dataclass.

    Returns:
        The schema, ready to be sent as JSON.

    Raises:
        TypeError: `output_type` isn't a dataclass, or has a field of an unsupported
            type.
    """
    if not is_dataclass(output_type):
        raise TypeError(f"expected a dataclass, got {output_type}")
    hints = get_type_hints(output_type)
    return {
        "type": "object",
        "properties": {
            field: _field_schema(hint, name=field) for field, hint in hints.items()
        },
        "required": list(hints),
        "additionalProperties": False,
    }


def parse_text[T](text: str, *, output_type: type[T]) -> T:
    """Return `text`, a model's whole reply in JSON, as an `output_type`.

    Values aren't converted: `"false"` isn't accepted for `False`, nor `true` for 1.

    Args:
        text: The reply.
        output_type: A supported dataclass.

    Returns:
        The value.

    Raises:
        LlmOutputError: `text` is empty, isn't JSON or doesn't fit the type.
    """
    if not text.strip():
        raise LlmOutputError("the reply is empty")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise LlmOutputError("the reply isn't JSON") from error
    return _object_from(data, output_type, name="the reply")


def _field_schema(hint: object, *, name: str) -> dict[str, object]:
    """Return the JSON Schema of the field `name`, whose type is `hint`.

    Raises:
        TypeError: `hint` isn't a supported type.
    """
    if hint is bool:
        return {"type": "boolean"}
    if hint is int:
        return {"type": "integer"}
    if hint is str:
        return {"type": "string"}
    if isinstance(hint, TypeAliasType):
        return _field_schema(hint.__value__, name=name)
    if get_origin(hint) is Literal:
        options = get_args(hint)
        if not all(isinstance(option, str) for option in options):
            raise TypeError(f"{name}: unsupported type {hint}")
        return {"type": "string", "enum": list(options)}
    if get_origin(hint) is list:
        [item_hint] = get_args(hint)
        return {"type": "array", "items": _field_schema(item_hint, name=name)}
    if get_origin(hint) is tuple:
        match get_args(hint):
            case (item_hint, EllipsisType()):
                return {"type": "array", "items": _field_schema(item_hint, name=name)}
    if isinstance(hint, type) and is_dataclass(hint):
        return json_schema_of(hint)
    raise TypeError(f"{name}: unsupported type {hint}")


def _object_from[T](data: object, output_type: type[T], *, name: str) -> T:
    """Return `data`, parsed from JSON, as an `output_type`.

    Raises:
        LlmOutputError: `data` isn't an object with exactly the type's fields, or a
            field doesn't fit.
    """
    if not isinstance(data, dict):
        raise LlmOutputError(f"{name} isn't an object, got {type(data).__name__}")
    hints = get_type_hints(output_type)
    if missing := hints.keys() - data.keys():
        raise LlmOutputError(f"{name} is missing {sorted(missing)}")
    if len(data) > len(hints):
        raise LlmOutputError(f"{name} has fields the type doesn't")
    values = {
        field: _value_from(data[field], hint, name=field)
        for field, hint in hints.items()
    }
    # mypy can't check `**values` against an unknown T
    build: Callable[..., T] = output_type
    return build(**values)


def _value_from(data: object, hint: object, *, name: str) -> object:
    """Return `data` as the value of the field `name`, whose type is `hint`.

    Raises:
        LlmOutputError: `data` doesn't fit `hint`.
        TypeError: `hint` isn't a supported type.
    """
    if hint in (str, bool, int):
        # Not `isinstance`: it takes True for an int
        if type(data) is not hint:
            raise LlmOutputError(f"{name} has the wrong type: {type(data).__name__}")
        return data
    if isinstance(hint, TypeAliasType):
        return _value_from(data, hint.__value__, name=name)
    if get_origin(hint) is Literal:
        options = get_args(hint)
        if data not in options:
            raise LlmOutputError(f"{name} isn't one of {options}")
        return data
    if get_origin(hint) is list:
        if not isinstance(data, list):
            raise LlmOutputError(f"{name} isn't a list, got {type(data).__name__}")
        [item_hint] = get_args(hint)
        return [
            _value_from(element, item_hint, name=f"{name}[{position}]")
            for position, element in enumerate(data)
        ]
    if get_origin(hint) is tuple:
        if not isinstance(data, list):
            raise LlmOutputError(f"{name} isn't a list, got {type(data).__name__}")
        item_hint, _ = get_args(hint)
        return tuple(
            _value_from(element, item_hint, name=f"{name}[{position}]")
            for position, element in enumerate(data)
        )
    if isinstance(hint, type) and is_dataclass(hint):
        return _object_from(data, hint, name=name)
    raise TypeError(f"{name}: unsupported type {hint}")
