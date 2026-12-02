"""`CallPool`: calls run at once, one deadline, refusing calls when every slot is taken.

Calls that must stay running block on a `threading.Event` the test releases, so no
test depends on how long a sleep takes; the timings checked are bounds far from the
deadline.
"""

import math
import threading
import time
from collections.abc import Callable, Iterator

import pytest

from salemdex_retrieval.engine.call_pools import (
    CallPool,
    Done,
    Late,
    Raised,
    Refused,
)

DEADLINE_SECONDS = 0.3


class Hanging:
    """A call that runs until the test releases it, recording that it started."""

    def __init__(self, release: threading.Event, value: object = "late") -> None:
        self.release = release
        self.value = value
        self.started = threading.Event()

    def __call__(self) -> object:
        self.started.set()
        self.release.wait()
        return self.value


class Bug(BaseException):
    """Something that isn't an `Exception`, as `KeyboardInterrupt` isn't."""


@pytest.fixture
def release() -> Iterator[threading.Event]:
    """An event that ends every hanging call when the test ends."""
    event = threading.Event()
    yield event
    event.set()


@pytest.fixture
def pools() -> Iterator[Callable[..., CallPool]]:
    """Build pools that are closed when the test ends."""
    built: list[CallPool] = []

    def build(
        *, max_concurrent_calls: int = 4, timeout_seconds: float = DEADLINE_SECONDS
    ) -> CallPool:
        pool = CallPool(
            max_concurrent_calls=max_concurrent_calls,
            timeout_seconds=timeout_seconds,
            thread_name_prefix="test-pool",
        )
        built.append(pool)
        return pool

    yield build
    for pool in built:
        pool.close()


def fails(error: Exception) -> Callable[[], object]:
    """Return a call raising `error`."""

    def call() -> object:
        raise error

    return call


def wait_until(condition: Callable[[], bool], *, seconds: float = 2.0) -> None:
    """Wait until `condition` holds, or fail the test."""
    give_up = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < give_up, "the condition never held"
        time.sleep(0.005)


# What becomes of a call


def test_a_call_that_returns_by_the_deadline_is_done(
    pools: Callable[..., CallPool],
) -> None:
    outcomes = pools().run_all({"clarify": lambda: "rõ hơn"})

    assert outcomes == {"clarify": Done(value="rõ hơn")}


def test_a_call_that_raises_is_reported_not_raised(
    pools: Callable[..., CallPool],
) -> None:
    error = KeyError("bug")

    outcomes = pools().run_all({"hyde": fails(error)})

    assert outcomes == {"hyde": Raised(error=error)}


def test_a_call_past_the_deadline_is_late_and_the_pool_stops_waiting_for_it(
    pools: Callable[..., CallPool], release: threading.Event
) -> None:
    started = time.monotonic()

    outcomes = pools().run_all({"hyde": Hanging(release)})

    assert outcomes == {"hyde": Late()}
    assert time.monotonic() - started < DEADLINE_SECONDS + 0.5


def test_something_that_isnt_an_exception_passes_through(
    pools: Callable[..., CallPool],
) -> None:
    with pytest.raises(Bug):
        pools().run_all({"hyde": fails(Bug())})  # type: ignore[arg-type]


def test_no_calls_give_no_outcomes(pools: Callable[..., CallPool]) -> None:
    assert pools().run_all({}) == {}


def test_outcomes_come_back_in_the_order_of_the_calls(
    pools: Callable[..., CallPool], release: threading.Event
) -> None:
    pool = pools(max_concurrent_calls=2)

    outcomes = pool.run_all(
        {
            "first": Hanging(release),
            "second": Hanging(release),
            "refused": lambda: "never runs",
            "fourth": lambda: "never runs either",
        }
    )

    assert list(outcomes) == ["first", "second", "refused", "fourth"]


# Running at once, until one deadline


def test_calls_run_at_the_same_time(pools: Callable[..., CallPool]) -> None:
    # Each call waits for the other: both are done only if they ran at once
    both_started = threading.Barrier(2, timeout=DEADLINE_SECONDS)

    def meet() -> str:
        both_started.wait()
        return "met"

    outcomes = pools().run_all({"hyde": meet, "clarify": meet})

    assert outcomes == {"hyde": Done(value="met"), "clarify": Done(value="met")}


def test_several_late_calls_share_one_deadline(
    pools: Callable[..., CallPool], release: threading.Event
) -> None:
    pool = pools(timeout_seconds=0.5)
    started = time.monotonic()

    outcomes = pool.run_all({"hyde": Hanging(release), "clarify": Hanging(release)})

    # Waiting for each in turn would take a deadline per call: 1.0s
    assert time.monotonic() - started < 0.9
    assert outcomes == {"hyde": Late(), "clarify": Late()}


def test_a_timeout_given_as_an_int_is_taken_in_seconds(
    pools: Callable[..., CallPool],
) -> None:
    outcomes = pools(timeout_seconds=1).run_all({"clarify": lambda: "ok"})

    assert outcomes == {"clarify": Done(value="ok")}


# Slots


def test_a_call_beyond_the_free_slots_is_refused_without_starting(
    pools: Callable[..., CallPool], release: threading.Event
) -> None:
    pool = pools(max_concurrent_calls=1)
    refused = Hanging(release)

    outcomes = pool.run_all({"hyde": Hanging(release), "clarify": refused})

    assert outcomes == {"hyde": Late(), "clarify": Refused()}
    assert not refused.started.is_set()


def test_a_late_call_holds_its_slot_until_it_ends(
    pools: Callable[..., CallPool], release: threading.Event
) -> None:
    pool = pools(max_concurrent_calls=1)
    pool.run_all({"hyde": Hanging(release)})

    # The late call still runs: the next search is refused at once
    assert pool.run_all({"clarify": lambda: "ok"}) == {"clarify": Refused()}

    release.set()
    wait_until(lambda: pool.run_all({"clarify": lambda: "ok"})["clarify"] != Refused())


def test_a_call_that_raised_frees_its_slot(pools: Callable[..., CallPool]) -> None:
    pool = pools(max_concurrent_calls=1)
    pool.run_all({"hyde": fails(KeyError("bug"))})

    assert pool.run_all({"clarify": lambda: "ok"}) == {"clarify": Done(value="ok")}


def test_slots_are_shared_by_every_caller(
    pools: Callable[..., CallPool], release: threading.Event
) -> None:
    pool = pools(max_concurrent_calls=2)
    hyde, clarify = Hanging(release), Hanging(release)
    other_search = threading.Thread(
        target=pool.run_all, kwargs={"calls": {"hyde": hyde, "clarify": clarify}}
    )
    other_search.start()
    # Both running: both slots taken
    wait_until(lambda: hyde.started.is_set() and clarify.started.is_set())

    outcomes = pool.run_all({"rewordings": lambda: ["một", "hai"]})

    assert outcomes == {"rewordings": Refused()}
    release.set()
    other_search.join()


# Threads and closing


def test_no_thread_starts_until_the_first_call(pools: Callable[..., CallPool]) -> None:
    pools()

    assert not [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("test-pool")
    ]


def test_close_returns_without_waiting_for_a_running_call(
    pools: Callable[..., CallPool], release: threading.Event
) -> None:
    pool = pools()
    hanging = Hanging(release)
    pool.run_all({"hyde": hanging})
    started = time.monotonic()

    pool.close()

    assert time.monotonic() - started < 0.1
    # The call goes on: a thread can't be stopped
    assert hanging.started.is_set()


def test_a_closed_pool_refuses_to_run_and_keeps_every_slot(
    pools: Callable[..., CallPool],
) -> None:
    pool = pools(max_concurrent_calls=1)
    pool.close()

    for _ in range(2):
        # The same error the second time: the first refusal didn't keep the slot
        with pytest.raises(RuntimeError, match="closed"):
            pool.run_all({"clarify": lambda: "ok"})


# Settings


@pytest.mark.parametrize("count", [0, -1, True, 2.0])
def test_a_count_of_calls_that_isnt_a_positive_int_is_refused(count: object) -> None:
    with pytest.raises(ValueError, match="max_concurrent_calls"):
        CallPool(max_concurrent_calls=count, timeout_seconds=1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("timeout", "error"),
    [
        pytest.param(0.0, ValueError, id="zero"),
        pytest.param(-1.0, ValueError, id="negative"),
        pytest.param(math.inf, ValueError, id="infinite"),
        pytest.param(math.nan, ValueError, id="NaN"),
        pytest.param("2", TypeError, id="a string"),
        pytest.param(True, TypeError, id="a bool"),
    ],
)
def test_a_timeout_that_isnt_a_positive_number_is_refused(
    timeout: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="timeout_seconds"):
        CallPool(max_concurrent_calls=1, timeout_seconds=timeout)  # type: ignore[arg-type]
