"""The errors of a wrongly declared schema, of what doesn't fit one, of bad statements,
of models that can't be loaded, and of rewrites that fail.

They live apart from `schema.py` and `chunks.py` so every module can raise them without
importing the others.
"""


class SchemaError(Exception):
    """Raised when a schema, a field or a vector is declared against the rules."""


class SchemaMismatchError(ValueError):
    """Raised when a chunk, a filter or a stored index doesn't fit its schema.

    A chunk's field values don't match the schema's fields, a filter uses a field
    that isn't one of them, or what a backend holds contradicts the schema (a stored
    point, a payload index of the wrong type). The schema itself is fine (that would be
    a `SchemaError`), so retrying the same call can't help.
    """


class StatementError(ValueError):
    """Raised when a statement is wrong as a whole, or for the engine preparing it.

    Its stages come in an order its steps don't allow: the steps refuse it, by type
    (mypy) or when called (a second `with_query`), and `replay` refuses one built at
    run time (from config, by an agent). Or it doesn't fit the engine: it names a
    source, reranker or rewriter the engine didn't register, or its sources can't be
    searched together. An API can answer it as a bad request.
    """


class ModelLoadError(Exception):
    """Raised when a model can't be loaded.

    No local folder or hub model has its name, or what is there isn't a model. Each
    calls for the same fix, correcting the model's name, so they share one error; the
    library's own error is chained as the cause and tells them apart. Neither an
    `OSError` nor a `ValueError`, since each would be wrong for some of the causes.
    """


class RewriteError(Exception):
    """Raised when a rewriter can't give a usable rewrite of the query.

    For the failures a search should survive, since a model is never fully reliable:
    the model timed out or couldn't be reached, its output doesn't parse, it gave too
    few texts, or the prompt is longer than its window. A search then goes on without
    the rewrite. Chain the model's own error as the cause. Any other error is a bug and
    should pass through.
    """
