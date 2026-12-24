"""Embedders that run Hugging Face models. They need the `huggingface` extra."""

import json
import os
from collections.abc import Mapping, Sequence
from typing import Final

from sentence_transformers import SentenceTransformer, SparseEncoder
from sentence_transformers.util import load_file_path
from torch import Tensor

from salemdex_retrieval._huggingface import Device, load_model
from salemdex_retrieval.checks import check_positive_int
from salemdex_retrieval.errors import ModelLoadError

_CONFIG_SENTENCE_TRANSFORMERS_JSON = "config_sentence_transformers.json"


class HuggingFaceDenseEmbedder:
    """A dense embedder that runs a sentence-transformers model in this process.

    If the model declares a prompt for queries or passages, it's used.

    Attributes:
        device: Where the model runs, once `"auto"` is resolved.

    Example:
        embedder = HuggingFaceDenseEmbedder("BAAI/bge-m3", device="auto", batch_size=16)
    """

    def __init__(
        self,
        model: str | os.PathLike[str],
        *,
        revision: str | None = None,
        device: Device,
        batch_size: int,
    ) -> None:
        """Load the model.

        Args:
            model: A hub id or a local folder. A hub model is loaded from the Hugging
                Face cache, and downloaded if it isn't there, unless `HF_HUB_OFFLINE` is
                set.
            revision: The commit, branch or tag of a hub model. If None, the default
                branch is used. A local folder can't have one.
            device: Where the model runs. `"auto"` uses a GPU if there is one with
                enough memory, and the CPU otherwise. It logs a warning if the GPU's
                memory is too small.
            batch_size: How many texts the model handles at once.

        Raises:
            ValueError: `batch_size` isn't a positive `int`, or `device` names a GPU
                that doesn't exist.
            ModelLoadError: The model or its revision can't be found or loaded,
                `revision` is given with a local folder, or the GPU named in `device`
                lacks the memory.
        """
        check_positive_int(batch_size, name="batch_size")
        self._model, resolved = load_model(
            model,
            revision=revision,
            model_class=SentenceTransformer,
            device=device,
        )
        self.device: Final = resolved
        self._batch_size = batch_size

    def embed_queries(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one row of numbers for each query, in the same order.

        Args:
            texts: The queries.

        Returns:
            One row per text, all of the same length.
        """
        if not texts:
            return []

        embeddings = self._model.encode_query(
            list(texts), batch_size=self._batch_size, show_progress_bar=False
        )
        # The shape and the numbers are checked where the rows enter (Dense.query).
        rows: list[list[float]] = embeddings.tolist()
        return rows

    def embed_passages(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one row of numbers for each passage, in the same order.

        Args:
            texts: The passages.

        Returns:
            One row per text, all of the same length.
        """
        if not texts:
            return []

        embeddings = self._model.encode_document(
            list(texts), batch_size=self._batch_size, show_progress_bar=False
        )
        # The shape and the numbers are checked where the rows enter (Dense.value).
        rows: list[list[float]] = embeddings.tolist()
        return rows


class HuggingFaceSparseEmbedder:
    """A sparse embedder that runs a `SparseEncoder` model in this process.

    Its ids are the tokens of the model's vocabulary. The weights already count how rare
    a term is, so use it with a `Sparse(modifier="none")` vector. If the model declares
    a prompt for queries or passages, it's used.

    Attributes:
        device: Where the model runs, once `"auto"` is resolved.

    Example:
        embedder = HuggingFaceSparseEmbedder(
            "naver/splade-v3", device="auto", batch_size=16
        )
    """

    def __init__(
        self,
        model: str | os.PathLike[str],
        *,
        revision: str | None = None,
        device: Device,
        batch_size: int,
    ) -> None:
        """Load the model.

        Args:
            model: A hub id or a local folder. A hub model is loaded from the Hugging
                Face cache, and downloaded if it isn't there, unless `HF_HUB_OFFLINE` is
                set.
            revision: The commit, branch or tag of a hub model. If None, the default
                branch is used. A local folder can't have one.
            device: Where the model runs. `"auto"` uses a GPU if there is one with
                enough memory, and the CPU otherwise. It logs a warning if the GPU's
                memory is too small.
            batch_size: How many texts the model handles at once.

        Raises:
            ValueError: `batch_size` isn't a positive `int`, or `device` names a GPU
                that doesn't exist.
            ModelLoadError: The model or its revision can't be found or loaded,
                `revision` is given with a local folder, the GPU named in `device` lacks
                the memory, or the model isn't a `SparseEncoder`.
        """
        check_positive_int(batch_size, name="batch_size")
        self._model, resolved = load_model(
            model, revision=revision, model_class=SparseEncoder, device=device
        )
        # After loading, so a name that isn't a model gets load_model's error
        _check_is_sparse_encoder(model, revision=revision)
        self.device: Final = resolved
        self._batch_size = batch_size

    def embed_queries(self, texts: Sequence[str]) -> Sequence[Mapping[int, float]]:
        """Return the weights of each query by id, in the same order.

        Args:
            texts: The queries.

        Returns:
            One mapping per text, with only the ids that weigh more than 0.
        """
        # An empty batch comes back as a tensor of another shape: (0,), not (0, vocab)
        if not texts:
            return []

        embeddings = self._model.encode_query(
            list(texts), batch_size=self._batch_size, show_progress_bar=False
        )
        # The ids and the weights are checked where they enter (Sparse.query).
        return _weights_by_row(embeddings, row_count=len(texts))

    def embed_passages(self, texts: Sequence[str]) -> Sequence[Mapping[int, float]]:
        """Return the weights of each passage by id, in the same order.

        Args:
            texts: The passages.

        Returns:
            One mapping per text, with only the ids that weigh more than 0.
        """
        # An empty batch comes back as a tensor of another shape: (0,), not (0, vocab)
        if not texts:
            return []

        embeddings = self._model.encode_document(
            list(texts), batch_size=self._batch_size, show_progress_bar=False
        )
        # The ids and the weights are checked where they enter (Sparse.value).
        return _weights_by_row(embeddings, row_count=len(texts))


def _check_is_sparse_encoder(
    model: str | os.PathLike[str], *, revision: str | None
) -> None:
    """Check that `model` was saved as a `SparseEncoder`.

    Raises:
        ModelLoadError: Its configuration is missing or names another type.
    """
    # The lookup sentence-transformers' own loading uses: a folder, the cache or the hub
    path = load_file_path(
        os.fspath(model), _CONFIG_SENTENCE_TRANSFORMERS_JSON, revision=revision
    )
    with_revision = f"@{revision}" if revision is not None else ""
    if path is None:
        raise ModelLoadError(
            f"{os.fspath(model)!r}{with_revision} has no {_CONFIG_SENTENCE_TRANSFORMERS_JSON}: "
            "not a SparseEncoder"
        )
    with open(path, encoding="utf-8") as file:
        model_type = json.load(file).get("model_type", "SentenceTransformer")
    if model_type != "SparseEncoder":
        raise ModelLoadError(
            f"{os.fspath(model)!r}{with_revision} is a {model_type} model, not a SparseEncoder"
        )


def _weights_by_row(embeddings: Tensor, *, row_count: int) -> list[dict[int, float]]:
    """Return the weights of each row by token id."""
    # Coalesced, as indices() needs: duplicate entries summed, entries sorted
    coalesced = embeddings.coalesce()
    # tolist() is typed Any: annotated here, so mypy checks everything below
    indices: list[list[int]] = coalesced.indices().tolist()
    rows, ids = indices
    weights: list[float] = coalesced.values().tolist()
    # One per row up front: a row the model weighs nothing has no entries at all
    mappings: list[dict[int, float]] = [{} for _ in range(row_count)]
    for row, sparse_id, weight in zip(rows, ids, weights, strict=True):
        mappings[row][sparse_id] = weight
    return mappings
