"""The base class of everything a schema declares."""

from typing import Any, ClassVar

from salemdex_retrieval.errors import SchemaError


class Declaration:
    """Something declared in a schema's class body, named after its attribute.

    One object can be declared only once. Subclasses set `_kind` to the word that error
    messages use for them, such as "field".
    """

    _kind: ClassVar[str]

    def __init__(self) -> None:
        """Start without a name. Declaring it in a class body gives it one."""
        self._name: str | None = None

    def __set_name__(self, owner: type[Any], name: str) -> None:
        """Take the name of the attribute it's declared as.

        Raises:
            SchemaError: It already has a name.
        """
        if self._name is not None:
            raise SchemaError(
                f"this {type(self).__name__}(...) is already the {self._kind} {self._name!r}; "
                f"declare a new {type(self).__name__}(...) for {name!r} "
                f"in {owner.__name__}"
            )
        self._name = name

    @property
    def name(self) -> str:
        """The name it was declared under.

        Raises:
            SchemaError: It wasn't declared in a class body.
        """
        if self._name is None:
            type_name = type(self).__name__
            raise SchemaError(
                f"{type_name} has no name; declare it in a schema class body, "
                f"e.g. my_{self._kind} = {type_name}(...)"
            )
        return self._name
