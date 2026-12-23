"""A dataclass as the JSON Schema an LLM is held to, and its reply read back into one.

The two halves go through the same field types: one added to `_field_schema` goes in
`_value_from` too. Errors about a reply name fields and types, never its text, which may
quote a document.
"""

import json
from collections.abc import Callable
from dataclasses import is_dataclass
from types import EllipsisType
from typing import Literal, TypeAliasType, get_args, get_origin, get_type_hints

from salemdex_retrieval.errors import LlmOutputError


def json_schema_of(output_type: type) -> dict[str, object]:
    """Return the JSON Schema of `output_type`, nested dataclasses written in place.

    Args:
        output_type: A dataclass; `Llm.generate_structured` says which fields it takes.

    Returns:
        An object schema requiring every field and allowing no other, at every level,
        as OpenAI's strict mode demands.

    Raises:
        TypeError: `output_type` isn't a dataclass, or a field's type isn't supported.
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
    """Return the `output_type` that `text`, a model's whole reply, holds as JSON.

    Nothing is converted: "false" isn't taken for `False`, nor `true` for 1.

    Args:
        text: The reply. Whitespace around the JSON is ignored.
        output_type: A type `json_schema_of` accepts.

    Returns:
        The value.

    Raises:
        LlmOutputError: `text` is empty, isn't JSON, or doesn't fit the type.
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
    """Return the `output_type` that `data`, parsed from JSON, holds.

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
    """Return the value of the field `name`, whose type is `hint`, from `data`.

    Raises:
        LlmOutputError: `data` isn't a `hint`.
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
