"""A reranker that runs a Hugging Face model. It needs the `huggingface` extra."""

import os
from collections.abc import Sequence
from typing import Final

from sentence_transformers import CrossEncoder

from salemdex_retrieval._huggingface import Device, load_model
from salemdex_retrieval.checks import check_positive_int
from salemdex_retrieval.errors import ModelLoadError


class HuggingFaceReranker:
    """A reranker that runs a sentence-transformers cross-encoder in this process.

    The model reads the query and a text together. If the two are longer than
    `max_length`, the rest is cut without an error.

    Attributes:
        device: Where the model runs, once `"auto"` is resolved.

    Example:
        reranker = HuggingFaceReranker(
            "BAAI/bge-reranker-v2-m3", device="auto", batch_size=16, max_length=1024
        )
    """

    def __init__(
        self,
        model: str | os.PathLike[str],
        *,
        revision: str | None = None,
        device: Device,
        batch_size: int,
        max_length: int | None = None,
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
            batch_size: How many pairs of query and text the model handles at once.
            max_length: The most tokens to read of a query and a text together. A lower
                limit is faster and uses less memory. If None, the model's own limit is
                used.

        Raises:
            ValueError: `batch_size` or `max_length` isn't a positive `int`,
                `max_length` is above the model's own limit, or `device` names a GPU
                that doesn't exist.
            ModelLoadError: The model or its revision can't be found or loaded,
                `revision` is given with a local folder, the GPU named in `device` lacks
                the memory, or the model gives more than one score per pair.
        """
        if max_length is not None:
            check_positive_int(max_length, name="max_length")
        check_positive_int(batch_size, name="batch_size")
        self._model, resolved = load_model(
            model, revision=revision, model_class=CrossEncoder, device=device
        )
        self.device: Final = resolved
        # A classifier (an NLI model, say) gives a row per pair; refuse it at startup
        # rather than at the first search.
        num_labels = self._model.num_labels
        if num_labels != 1:
            raise ModelLoadError(
                f"model {os.fspath(model)!r} has {num_labels} labels; a reranker needs 1"
            )
        if max_length is not None:
            _limit_length(self._model, max_length=max_length, model=model)
        self._batch_size = batch_size

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one score for each text, in the same order.

        Args:
            query: The query.
            texts: The texts to score.

        Returns:
            One score per text. Higher is better.
        """
        if not texts:
            return []

        pairs = [(query, text) for text in texts]
        # mypy sees CrossEncoder as Any, so nothing here is type-checked; the count and
        # each number are checked where the scores enter (score_texts).
        scores: list[float] = self._model.predict(
            pairs, batch_size=self._batch_size, show_progress_bar=False
        ).tolist()
        return scores


def _limit_length(
    cross_encoder: CrossEncoder, *, max_length: int, model: str | os.PathLike[str]
) -> None:
    """Make `cross_encoder` read at most `max_length` tokens of each pair.

    Raises:
        ValueError: `max_length` is above the model's own limit.
    """
    # Set after loading, once the model's own limit is known; None if it declares none.
    # Above the limit, a long pair would reach positions the model has no embedding
    # for and fail at search time; refused here, at startup, instead
    model_limit = cross_encoder.max_seq_length
    if model_limit is not None and max_length > model_limit:
        raise ValueError(
            f"max_length {max_length} is above the {model_limit} tokens "
            f"model {os.fspath(model)!r} can read"
        )
    cross_encoder.max_seq_length = max_length
