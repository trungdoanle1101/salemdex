"""What the Hugging Face adapters share: settings checked before loading, the device,
falling back to the CPU, loading a hub model by revision, and the error for a model that
can't be loaded. None of these tests uses the network or a GPU: hub models come from a
cache the test fills with tiny models (tests/tiny_models.py), with the hub offline, and a
full GPU is a model class raising PyTorch's error.
"""

import functools
import gc
import logging
import re
import sys
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import huggingface_hub.constants
import pytest
import torch

from salemdex_retrieval._huggingface import (
    Device,
    ResolvedDevice,
    load_model,
    resolve_device,
)
from salemdex_retrieval.embedders.huggingface import (
    HuggingFaceDenseEmbedder,
    HuggingFaceSparseEmbedder,
)
from salemdex_retrieval.errors import ModelLoadError
from salemdex_retrieval.rerankers.huggingface import HuggingFaceReranker
from tests.tiny_models import build_cross_encoder, build_dense, build_splade

ADAPTERS = [
    pytest.param(HuggingFaceDenseEmbedder, id="dense embedder"),
    pytest.param(HuggingFaceSparseEmbedder, id="sparse embedder"),
    pytest.param(HuggingFaceReranker, id="reranker"),
]

# Each adapter, with a function saving a tiny model it loads into a folder
ADAPTERS_WITH_MODELS = [
    pytest.param(HuggingFaceDenseEmbedder, build_dense, id="dense embedder"),
    pytest.param(HuggingFaceSparseEmbedder, build_splade, id="sparse embedder"),
    pytest.param(
        HuggingFaceReranker,
        functools.partial(build_cross_encoder, labels=1),
        id="reranker",
    ),
]

# The sentence-transformers class each adapter's module loads its model with
MODEL_CLASS_NAMES = {
    HuggingFaceDenseEmbedder: "SentenceTransformer",
    HuggingFaceSparseEmbedder: "SparseEncoder",
    HuggingFaceReranker: "CrossEncoder",
}

# A hub id only the test's cache holds, and two commits of it
HUB_ID = "salemdex-test/tiny"
PINNED_COMMIT = "a" * 40
OTHER_COMMIT = "b" * 40


# The device


@pytest.mark.parametrize(
    ("device", "cuda", "mps", "expected"),
    [
        ("auto", True, True, "cuda"),
        ("auto", False, True, "mps"),
        ("auto", False, False, "cpu"),
        ("cpu", True, True, "cpu"),
        ("cuda", True, False, "cuda"),
        ("mps", False, True, "mps"),
    ],
)
def test_the_device_is_the_one_asked_for_or_the_best_one_for_auto(
    device: Device,
    cuda: bool,
    mps: bool,
    expected: ResolvedDevice,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gpus(monkeypatch, cuda=cuda, mps=mps)

    assert resolve_device(device) == expected


# A GPU without enough memory


@pytest.mark.parametrize("device", ["auto", "cuda"])
def test_a_model_the_gpu_has_memory_for_runs_on_it(
    device: Device, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _set_gpus(monkeypatch, cuda=True, mps=False)
    model_class = _ModelClass()

    _, loaded_on = load_model("a-model", model_class=model_class, device=device)

    assert loaded_on == "cuda"
    assert model_class.tried == ["cuda"]
    assert caplog.records == []


def test_auto_loads_a_model_the_gpu_has_no_memory_for_on_the_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gpus(monkeypatch, cuda=True, mps=False)
    model_class = _ModelClass(error_on_gpu=torch.OutOfMemoryError("CUDA out of memory"))

    _, loaded_on = load_model("a-model", model_class=model_class, device="auto")

    assert loaded_on == "cpu"
    assert model_class.tried == ["cuda", "cpu"]


def test_falling_back_to_the_cpu_logs_a_warning_naming_the_model_and_the_gpu(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The CPU can be ten times slower: without the warning, a slow search has no
    # visible cause
    _set_gpus(monkeypatch, cuda=True, mps=False)
    model_class = _ModelClass(error_on_gpu=torch.OutOfMemoryError("CUDA out of memory"))

    load_model("a-model", model_class=model_class, device="auto")

    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert "cuda" in record.getMessage()
    assert "a-model" in record.getMessage()


def test_a_half_loaded_model_is_freed_from_the_gpu_before_the_cpu_loads_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gpus(monkeypatch, cuda=True, mps=False)
    freed: list[str] = []
    half_loaded: list[weakref.ref[_HalfLoadedModel]] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: freed.append("cache"))

    def model_class(_model: str, *, device: str, **_settings: object) -> object:
        if device == "cuda":
            # Held by this frame, and so by the error's traceback, as a real load's
            # weights are
            model = _HalfLoadedModel()
            half_loaded.append(weakref.ref(model))
            raise torch.OutOfMemoryError("CUDA out of memory")
        if half_loaded[0]() is None:
            freed.append("model")
        return object()

    # Only what load_model frees counts, not a collection that happens to run
    gc.disable()
    try:
        load_model("a-model", model_class=model_class, device="auto")
    finally:
        gc.enable()

    assert freed == ["cache", "model"]


def test_a_gpu_asked_for_by_name_is_never_swapped_for_the_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_gpus(monkeypatch, cuda=True, mps=False)
    model_class = _ModelClass(error_on_gpu=torch.OutOfMemoryError("CUDA out of memory"))

    message = "not enough memory on 'cuda' to load 'a-model'"
    with pytest.raises(ModelLoadError, match=re.escape(message)) as raised:
        load_model("a-model", model_class=model_class, device="cuda")

    assert isinstance(raised.value.__cause__, torch.OutOfMemoryError)
    assert model_class.tried == ["cuda"]


@pytest.mark.parametrize(
    ("error", "raised_as"),
    [
        pytest.param(OSError("no such model"), ModelLoadError, id="wrong name"),
        pytest.param(RuntimeError("a bug"), RuntimeError, id="bug"),
    ],
)
def test_only_running_out_of_memory_falls_back_to_the_cpu(
    error: Exception, raised_as: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    # OutOfMemoryError is a RuntimeError: catching its parent would hide bugs
    _set_gpus(monkeypatch, cuda=True, mps=False)
    model_class = _ModelClass(error_on_gpu=error)

    with pytest.raises(raised_as):
        load_model("a-model", model_class=model_class, device="auto")

    assert model_class.tried == ["cuda"]


@pytest.mark.parametrize(("adapter", "build"), ADAPTERS_WITH_MODELS)
def test_an_adapter_that_fell_back_to_the_cpu_says_it_runs_there(
    adapter: Any,
    build: Callable[[Path], None],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    build(tmp_path / "model")
    _set_gpus(monkeypatch, cuda=True, mps=False)
    module, name = sys.modules[adapter.__module__], MODEL_CLASS_NAMES[adapter]
    real_class = getattr(module, name)

    def on_a_full_gpu(model: str, *, device: str, **settings: Any) -> object:
        if device == "cuda":
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real_class(model, device=device, **settings)

    monkeypatch.setattr(module, name, on_a_full_gpu)

    loaded = adapter(tmp_path / "model", device="auto", batch_size=8)

    assert loaded.device == "cpu"


# Settings, checked before the model loads


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("batch_size", [0, -1, True, 2.0])
def test_a_batch_size_that_is_not_a_positive_int_is_refused(
    adapter: Any, batch_size: object, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        adapter(tmp_path / "missing", device="cpu", batch_size=batch_size)


@pytest.mark.parametrize("max_length", [0, -1, True, 2.0])
def test_a_reranker_max_length_that_is_not_a_positive_int_is_refused(
    max_length: object, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="max_length must be a positive integer"):
        HuggingFaceReranker(
            tmp_path / "missing",
            max_length=max_length,  # type: ignore[arg-type]
            device="cpu",
            batch_size=8,
        )


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_a_gpu_pytorch_cannot_find_is_refused_naming_it(
    adapter: Any, device: Device, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _set_gpus(monkeypatch, cuda=False, mps=False)

    message = f"device {device!r} was asked for, but PyTorch found no"
    with pytest.raises(ValueError, match=re.escape(message)):
        adapter(tmp_path / "missing", device=device, batch_size=8)


# Loading


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_model_that_cannot_be_found_raises_naming_it(
    adapter: Any, tmp_path: Path
) -> None:
    missing = tmp_path / "missing"

    message = f"can't load model {str(missing)!r} as a local folder or a hub model"
    with pytest.raises(ModelLoadError, match=re.escape(message)) as raised:
        adapter(missing, device="cpu", batch_size=8)

    assert isinstance(raised.value.__cause__, OSError)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_folder_that_is_not_a_model_raises_the_same_error(
    adapter: Any, tmp_path: Path
) -> None:
    not_a_model = tmp_path / "notes"
    not_a_model.mkdir()

    message = f"can't load model {str(not_a_model)!r} as a local folder or a hub model"
    with pytest.raises(ModelLoadError, match=re.escape(message)) as raised:
        adapter(not_a_model, device="cpu", batch_size=8)

    assert isinstance(raised.value.__cause__, ValueError)


# Revisions


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_a_revision_given_with_a_local_folder_is_refused_before_anything_loads(
    adapter: Any, tmp_path: Path
) -> None:
    # An empty folder: refused for the revision, not for holding no model.
    # sentence-transformers would ignore the revision and load whatever the folder
    # holds.
    message = f"can't load model from local folder {str(tmp_path)!r}"
    with pytest.raises(ModelLoadError, match=re.escape(message)):
        adapter(tmp_path, revision=PINNED_COMMIT, device="cpu", batch_size=8)


@pytest.mark.parametrize(("adapter", "build"), ADAPTERS_WITH_MODELS)
def test_a_hub_model_loads_from_the_commit_its_revision_names(
    adapter: Any, build: Callable[[Path], None], offline_hub: Path
) -> None:
    # Only the pinned commit is cached, and no branch points at it: without the
    # revision, the adapter would look for `main` and find nothing.
    _cache(build, commit=PINNED_COMMIT, hub=offline_hub)

    loaded = adapter(HUB_ID, revision=PINNED_COMMIT, device="cpu", batch_size=8)

    assert loaded.device == "cpu"
    with pytest.raises(ModelLoadError):
        adapter(HUB_ID, device="cpu", batch_size=8)


@pytest.mark.parametrize(("adapter", "build"), ADAPTERS_WITH_MODELS)
def test_a_revision_the_hub_cannot_give_raises_naming_the_model(
    adapter: Any, build: Callable[[Path], None], offline_hub: Path
) -> None:
    _cache(build, commit=PINNED_COMMIT, hub=offline_hub)

    message = f"can't load model {HUB_ID!r} as a local folder or a hub model"
    with pytest.raises(ModelLoadError, match=re.escape(message)) as raised:
        adapter(HUB_ID, revision=OTHER_COMMIT, device="cpu", batch_size=8)

    assert isinstance(raised.value.__cause__, OSError)


def test_a_load_error_is_neither_an_os_error_nor_a_value_error() -> None:
    # Code catching a bad batch size (ValueError) or a file problem (OSError) mustn't
    # swallow a model that can't be loaded by accident.
    assert not issubclass(ModelLoadError, (OSError, ValueError))


@pytest.fixture
def offline_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Return an empty Hugging Face cache, used with the hub offline for this test."""
    cache = tmp_path / "hub"
    cache.mkdir()
    # Read by huggingface_hub when a model loads, so patching them is enough
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    return cache


class _ModelClass:
    """A stand-in for a sentence-transformers class: loads nothing, or fails on a GPU.

    Attributes:
        tried: The devices it was asked to load on, in order.
    """

    def __init__(self, *, error_on_gpu: Exception | None = None) -> None:
        self.tried: list[str] = []
        self._error_on_gpu = error_on_gpu

    def __call__(self, _model: str, *, device: str, **_settings: object) -> object:
        self.tried.append(device)
        if device != "cpu" and self._error_on_gpu is not None:
            raise self._error_on_gpu
        return object()


class _HalfLoadedModel:
    """Weights a failed load leaves behind, in a reference cycle as a model's are."""

    def __init__(self) -> None:
        self.itself = self


def _cache(build: Callable[[Path], None], *, commit: str, hub: Path) -> None:
    """Save the model `build` makes as `HUB_ID` at `commit`, as a hub download would."""
    owner, name = HUB_ID.split("/")
    build(hub / f"models--{owner}--{name}" / "snapshots" / commit)


def _set_gpus(monkeypatch: pytest.MonkeyPatch, *, cuda: bool, mps: bool) -> None:
    """Make PyTorch report the given GPUs as available or not."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
