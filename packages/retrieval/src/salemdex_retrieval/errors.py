"""The errors this package raises."""


class SchemaError(Exception):
    """Raised when a schema, a field or a vector is declared wrongly."""


class SchemaMismatchError(ValueError):
    """Raised when something doesn't fit the schema it's used with.

    For example, a chunk lacks a field, a filter uses a field of another schema, or a
    stored index was built for a different one.
    """


class StatementError(ValueError):
    """Raised when a search statement is wrong.

    Its stages are in a wrong order, a union has identical branches or branches on
    different indexes, or it names an index, scan, reranker or rewriter that isn't
    registered.
    """


class ModelLoadError(Exception):
    """Raised when a model can't be loaded.

    It doesn't exist, isn't a model, or doesn't fit in the GPU's memory. The message
    says which, and the library's own error is chained as the cause.
    """


class RewriteError(Exception):
    """Raised when a rewriter has no usable text to give.

    Raise it for failures of the model, such as a timeout or a reply that can't be read,
    and chain the model's own error as the cause. Let any other error pass through: it's
    a bug.
    """


class LlmError(Exception):
    """Raised when an LLM gives no usable reply.

    The server failed or took too long, the prompt was too long, or the model refused.
    The server's own error, if any, is chained as the cause.
    """


class LlmOutputError(LlmError):
    """Raised when an LLM's reply can't be read as the type asked for.

    It was cut off, isn't JSON or doesn't fit the type. The message says which, and
    never quotes the reply, which may hold document text.
    """
