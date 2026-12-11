"""What the Hugging Face adapters share: choosing a device and loading a model.

Behind the `huggingface` extra, like the adapters: importing it loads torch.
"""

import gc
import logging
import os
from collections.abc import Callable
from typing import Literal

import torch

from salemdex_retrieval.errors import ModelLoadError

logger = logging.getLogger(__name__)

# Where a model may be asked to run; "auto" picks the best device PyTorch finds, or the
# CPU when the model doesn't fit in its memory.
type Device = Literal["auto", "cuda", "mps", "cpu"]
# Where a model runs, once "auto" is decided.
type ResolvedDevice = Literal["cuda", "mps", "cpu"]


def resolve_device(device: Device) -> ResolvedDevice:
    """Return the device to try: `device` itself, or the best one for `"auto"`.

    It looks only at which devices there are, not at how much memory they have free:
    whether a model fits is known only by loading it (`load_model`).

    Args:
        device: The device asked for. `"auto"` picks CUDA, then MPS, then the CPU.

    Returns:
        The device to load the model on first.

    Raises:
        ValueError: `device` names a GPU PyTorch can't find.
    """
    cuda_available = torch.cuda.is_available()
    if device == "cuda":
        if not cuda_available:
            raise ValueError(
                "device 'cuda' was asked for, but PyTorch found no CUDA-compatible GPU; use 'auto' or 'cpu'"
            )
        return "cuda"

    mps_available = torch.backends.mps.is_available()
    if device == "mps":
        if not mps_available:
            raise ValueError(
                "device 'mps' was asked for, but PyTorch found no MPS-compatible GPU; use 'auto' or 'cpu'"
            )
        return "mps"

    if device == "auto":
        if cuda_available:
            return "cuda"
        if mps_available:
            return "mps"
    return "cpu"


def load_model[T](
    model: str | os.PathLike[str],
    *,
    revision: str | None = None,
    model_class: Callable[..., T],
    device: Device,
) -> tuple[T, ResolvedDevice]:
    """Return `model` loaded by `model_class` in full precision, and where it runs.

    With `"auto"`, a model that doesn't fit in the GPU's memory is loaded on the CPU
    instead, and a warning logged: it gives the same results, only slower. A device
    asked for by name is never swapped for another.

    Args:
        model: A local folder or a hub id, as sentence-transformers takes it.
        revision: The commit, branch or tag of a hub model to load. Left `None`, the
            hub's default branch loads. Only for a hub id: a local folder has no
            revisions.
        model_class: The sentence-transformers class that loads it, such as
            `SentenceTransformer` or `CrossEncoder`.
        device: Where to run the model, `"auto"` for the best device it fits on.

    Returns:
        The loaded model, and the device it runs on.

    Raises:
        ValueError: `device` names a GPU PyTorch can't find, checked before anything
            loads.
        ModelLoadError: `revision` is given with a local folder, checked before
            anything loads; no local folder or hub model has that name, or the hub
            has no such revision of it; what is there isn't a model; or `device` names
            a GPU without enough memory for it. The error from Hugging Face or
            PyTorch is chained.
    """
    # Checked here: sentence-transformers ignores the revision of a local folder and
    # loads whatever the folder holds, so a caller recording the revision would
    # record the wrong model
    if os.path.isdir(model) and revision is not None:
        raise ModelLoadError(
            f"can't load model from local folder {os.fspath(model)!r} "
            "while providing revision. Either provide the local model alone "
            "or provide the model name with the revision"
        )
    resolved = resolve_device(device)
    try:
        loaded = _load_on(resolved, model, revision=revision, model_class=model_class)
        return loaded, resolved
    except torch.OutOfMemoryError as error:
        if device != "auto":
            raise ModelLoadError(
                f"not enough memory on {resolved!r} to load {os.fspath(model)!r}"
            ) from error

    # Outside the except block: until it ends, the error keeps the half-loaded model in
    # the GPU's memory, where nothing can free it
    gc.collect()
    torch.cuda.empty_cache()
    logger.warning(
        "not enough memory on %s to load model %s; using the CPU, which is slower",
        resolved,
        os.fspath(model),
    )
    return _load_on("cpu", model, revision=revision, model_class=model_class), "cpu"


def _load_on[T](
    device: ResolvedDevice,
    model: str | os.PathLike[str],
    *,
    revision: str | None,
    model_class: Callable[..., T],
) -> T:
    """Return `model` loaded by `model_class` on `device`, in full precision.

    Raises:
        ModelLoadError: No local folder or hub model has that name, or the hub has no
            such revision of it; or what is there isn't a model.
        torch.OutOfMemoryError: `device` hasn't enough memory for the model.
    """
    try:
        return model_class(
            os.fspath(model),
            revision=revision,
            device=device,
            # Full precision on every device: results made on a GPU then match those
            # made on the CPU, so moving the worker doesn't change ranking.
            model_kwargs={"dtype": torch.float32},
        )
    except (OSError, ValueError) as error:
        raise ModelLoadError(
            f"can't load model {os.fspath(model)!r} as a local folder or a hub model"
        ) from error
