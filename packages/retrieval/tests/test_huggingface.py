"""What the Hugging Face adapters share: settings checked before loading, the device,
loading a hub model by revision, and the error for a model that can't be loaded. None of
these tests uses the network: hub models come from a cache the test fills with tiny
models (tests/tiny_models.py), with the hub offline.
"""

import functools
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import huggingface_hub.constants
import pytest
import torch

from salemdex_retrieval._huggingface import Device, ResolvedDevice, resolve_device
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


def _cache(build: Callable[[Path], None], *, commit: str, hub: Path) -> None:
    """Save the model `build` makes as `HUB_ID` at `commit`, as a hub download would."""
    owner, name = HUB_ID.split("/")
    build(hub / f"models--{owner}--{name}" / "snapshots" / commit)


def _set_gpus(monkeypatch: pytest.MonkeyPatch, *, cuda: bool, mps: bool) -> None:
    """Make PyTorch report the given GPUs as available or not."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
