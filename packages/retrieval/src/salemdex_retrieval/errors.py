"""The errors of a wrongly declared schema, of what doesn't fit one, of bad statements,
of models that can't be loaded, of rewrites that fail, and of LLMs that give no reply.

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
    (mypy) or when called (a second `with_single_query`), and `replay` refuses one built at
    run time (from config, by an agent). Or a union's branches search different
    indexes, or two are identical. Or it doesn't fit the engine: it names an index,
    reranker or rewriter the engine didn't register, or a scan its index doesn't
    have. An API can answer it as a bad request.
    """


class ModelLoadError(Exception):
    """Raised when a model can't be loaded.

    No local folder or hub model has its name, what is there isn't a model, or the GPU
    asked for hasn't the memory for it. The model can't be used as configured, whichever
    it was, so they share one error: its message says which, and the library's own error
    is chained as the cause. Neither an `OSError` nor a `ValueError`, since each would be
    wrong for some of the causes.
    """


class RewriteError(Exception):
    """Raised when a rewriter can't give a usable rewrite of the query.

    For the failures a search should survive, since a model is never fully reliable:
    the model timed out or couldn't be reached, its output doesn't parse, it gave too
    few texts, or the prompt is longer than its window. A search then goes on without
    the rewrite. Chain the model's own error as the cause. Any other error is a bug and
    should pass through.
    """


class LlmError(Exception):
    """Raised when an LLM gives no usable reply.

    The backend couldn't be reached or answered with an error, the call took longer
    than the adapter's timeout, the model refused, or the prompt is longer than the
    model's window. They share one error so a caller catches one; the backend's own
    error is chained as the cause and tells them apart. A reply that comes but can't be
    read as the type asked for is one too, an `LlmOutputError`. Free text always comes
    back, even empty or cut off: the caller judges whether it serves.
    A role adapter turns it into its own error, such as `RewriteError`, so it never
    reaches the engine.
    """


class LlmOutputError(LlmError):
    """Raised when an LLM's reply can't be read as the type asked for.

    It was cut off at the output limit, isn't JSON, or doesn't fit the type. The
    message says which, and never quotes the reply, which may hold document text.
    """
