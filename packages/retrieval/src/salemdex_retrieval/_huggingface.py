"""Choosing a device and loading a model, for the Hugging Face adapters.

Importing this module loads torch, and needs the `huggingface` extra.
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
    """Return the device to use. It doesn't check that a model fits in its memory.

    Args:
        device: The device asked for. `"auto"` picks CUDA if there is one, then MPS,
            then the CPU.

    Returns:
        The device: `"cuda"`, `"mps"` or `"cpu"`.

    Raises:
        ValueError: `device` is a GPU that PyTorch can't find.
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
    """Load a model in full precision.

    With `"auto"`, a model too large for the GPU is loaded on the CPU instead, and a
    warning is logged. The results are the same, only slower.

    Args:
        model: A local folder or a Hugging Face hub id.
        revision: The commit, branch or tag to load from the hub; None for the default
            branch. It can't be used with a local folder.
        model_class: The sentence-transformers class that loads the model, such as
            `CrossEncoder`.
        device: Where to run the model.

    Returns:
        The model, and the device it runs on.

    Raises:
        ValueError: `device` is a GPU that PyTorch can't find.
        ModelLoadError: The model or the revision doesn't exist, isn't a model, or
            doesn't fit on the GPU asked for, or `revision` is given with a local
            folder.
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
    """Load a model on `device`, in full precision.

    Raises:
        ModelLoadError: The model or the revision doesn't exist, or isn't a model.
        torch.OutOfMemoryError: The model doesn't fit on `device`.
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
