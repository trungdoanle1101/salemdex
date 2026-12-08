"""A pool running model calls at once, with one deadline, refusing calls when full.

A search's optional model calls (its rewrites, today) are independent and spend their
time waiting on a backend, so they run in threads at the same time, and the search
waits for them only until a deadline. The pool reports what became of each call and
decides nothing: each stage maps the outcomes to its own policy, such as falling back
to the query as asked, or failing the search.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from threading import BoundedSemaphore
from typing import Final

from salemdex_retrieval.checks import (
    check_positive_float,
    check_positive_int,
    to_finite_float,
)

# What became of one call by the deadline. A closed union, like `Stage`: a `match`
# over it ends in `assert_never`, so mypy points at every caller that hasn't learned a
# new kind.
type Outcome[T] = Done[T] | Late | Refused | Raised


@dataclass(frozen=True, kw_only=True)
class Done[T]:
    """A call that finished by the deadline, returning a value.

    Attributes:
        value: What the call returned, unchecked: the caller checks it.
    """

    value: T


@dataclass(frozen=True)
class Late:
    """A call that hadn't finished by the deadline.

    It keeps running, holding its slot, until it ends: a thread can't be stopped.
    Nothing reads what it returns or raises.
    """


@dataclass(frozen=True)
class Refused:
    """A call that never started: every slot was taken when it was given."""


@dataclass(frozen=True, kw_only=True)
class Raised:
    """A call that finished by the deadline by raising.

    Attributes:
        error: What it raised. Only an `Exception`: anything else, such as
            `KeyboardInterrupt`, passes through `run_all` instead.
    """

    error: Exception


@dataclass(frozen=True, kw_only=True)
class Deadline:
    """A moment by which waiting for calls stops, on the monotonic clock.

    A moment, not a duration, so several waits can share it: each `run_all` given the
    same deadline waits only for what's left of it. Read on `time.monotonic()`,
    which never jumps as the wall clock can, so a clock change can't cut a deadline
    short or stretch it.

    Example:
        deadline = Deadline.after(30.0)
        first = pool.run_all(calls, deadline=deadline)
        second = pool.run_all(more_calls, deadline=deadline)  # what's left of it

    Attributes:
        monotonic_at: The moment, as a `time.monotonic()` reading; build one with
            `after`.
    """

    monotonic_at: float

    @classmethod
    def after(cls, seconds: float) -> Deadline:
        """Return the deadline `seconds` from now.

        Args:
            seconds: How long from now; an `int` is taken as seconds too.

        Raises:
            ValueError: `seconds` is NaN, infinite or not above 0.
            TypeError: `seconds` isn't a real number.
        """
        seconds = to_finite_float(seconds, name="seconds")
        check_positive_float(seconds, name="seconds")
        return cls(monotonic_at=time.monotonic() + seconds)

    def seconds_left(self) -> float:
        """Return the seconds until the deadline; 0 or less once it has passed."""
        return self.monotonic_at - time.monotonic()

    def has_passed(self) -> bool:
        """Return whether no time is left before the deadline."""
        return self.seconds_left() <= 0


class CallPool:
    """A pool of threads running calls at once, waiting for them until one deadline.

    Built once and shared by every caller. Its slots bound the calls running at once
    across all of them: a slow backend fills the slots, and further calls are refused
    at once instead of queueing behind it. A call past the deadline is left to run, so
    each call must bound its own work, e.g. with an HTTP timeout near the deadline;
    otherwise abandoned calls keep their slots, and the interpreter waits for them when
    it exits.

    Example:
        pool = CallPool(max_concurrent_calls=8)
        outcomes = pool.run_all(
            {
                "hyde": partial(hyde.rewrite, query),
                "clarify": partial(clarify.rewrite, query),
            },
            deadline=Deadline.after(2.0),
        )
        match outcomes["hyde"]:
            case Done(value=text): ...
            case Late() | Refused() | Raised(): ...  # the caller's policy decides
        pool.close()
    """

    def __init__(
        self,
        *,
        max_concurrent_calls: int,
        thread_name_prefix: str = "",
    ) -> None:
        """Check the settings; no thread starts until the first call.

        Args:
            max_concurrent_calls: The most calls running at once, across every
                `run_all`; also the number of threads, so a call given a slot starts
                at once.
            thread_name_prefix: The start of the threads' names, e.g. "rewrite", to
                tell them apart in a thread dump.

        Raises:
            ValueError: `max_concurrent_calls` isn't a positive `int`.
        """
        check_positive_int(max_concurrent_calls, name="max_concurrent_calls")
        self._executor: Final = ThreadPoolExecutor(
            max_workers=max_concurrent_calls, thread_name_prefix=thread_name_prefix
        )
        self._slots: Final = BoundedSemaphore(max_concurrent_calls)

    def run_all[K](
        self, calls: Mapping[K, Callable[[], object]], *, deadline: Deadline
    ) -> dict[K, Outcome[object]]:
        """Run `calls` at once, and return what became of each by the deadline.

        Each call takes a free slot and starts, or is refused at once. The pool then
        waits for every started call until `deadline`: so the slowest sets the time,
        never their sum. It decides nothing: a call's error is reported, not raised.
        Once the deadline has passed, nothing starts and every call is `Late`: a call
        started then couldn't finish in time, and would hold a slot until it ended.

        Args:
            calls: The calls to run, by any key the caller chooses (a rewriter's
                name, or a query's position and a rewriter's name), none started
                yet, e.g. `partial(rewriter.rewrite, query)`.
            deadline: When to stop waiting; several `run_all` may share one.

        Returns:
            One outcome per key, in the order of `calls`: `Done`, `Late`, `Refused`
            or `Raised`. A `Late` call keeps running and holds its slot until it ends.

        Raises:
            RuntimeError: The pool is closed.
            BaseException: A call raised something that isn't an `Exception`, such as
                `KeyboardInterrupt`.
        """
        if deadline.has_passed():
            return {key: Late() for key in calls}
        futures = {key: self._submit(call) for key, call in calls.items()}
        running = [future for future in futures.values() if future is not None]
        done, _ = wait(running, timeout=deadline.seconds_left())
        return {
            key: Refused() if future is None else _outcome(future, done=done)
            for key, future in futures.items()
        }

    def close(self) -> None:
        """Stop the pool, without waiting for calls still running.

        A call still running goes on until it ends; later `run_all` calls raise.
        Why not wait: a hung call would hold up whoever closes the pool, such as a
        server shutting down.
        """
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _submit(self, call: Callable[[], object]) -> Future[object] | None:
        """Start `call` in a free slot, freed again when it ends; None if none is free.

        Raises:
            RuntimeError: The pool is closed.
        """
        if not self._slots.acquire(blocking=False):
            return None
        try:
            future = self._executor.submit(call)
        except RuntimeError as error:
            self._slots.release()
            raise RuntimeError("the pool is closed: no call can start") from error
        future.add_done_callback(lambda _: self._slots.release())
        return future


def _outcome[T](future: Future[T], *, done: AbstractSet[Future[T]]) -> Outcome[T]:
    """Return what became of `future` by the deadline, `done` holding those finished.

    Raises:
        BaseException: The call raised something that isn't an `Exception`.
    """
    # Decided from wait's sets, never by asking again: a call finishing a moment after
    # the deadline is late, on every run
    if future not in done:
        return Late()
    # Doesn't wait: the future has finished
    error = future.exception()
    if error is None:
        return Done(value=future.result())
    if not isinstance(error, Exception):
        raise error
    return Raised(error=error)
