"""A pool of threads that runs calls at the same time, until a deadline.

It reports what became of each call. What to do about a call that failed is up to
whoever made it.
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
    """The call returned a value in time.

    Attributes:
        value: What it returned, unchecked.
    """

    value: T


@dataclass(frozen=True)
class Late:
    """The call hadn't finished by the deadline.

    It keeps running, and keeps its slot, until it ends. Its result is ignored.
    """


@dataclass(frozen=True)
class Refused:
    """The call never started, because every slot was taken."""


@dataclass(frozen=True, kw_only=True)
class Raised:
    """The call raised an error in time.

    Attributes:
        error: What it raised.
    """

    error: Exception


@dataclass(frozen=True, kw_only=True)
class Deadline:
    """The moment to stop waiting for calls.

    Several waits can share one: each waits only for the time that's left. A change of
    the system clock doesn't affect it.

    Example:
        deadline = Deadline.after(30.0)
        first = pool.run_all(calls, deadline=deadline)
        second = pool.run_all(more_calls, deadline=deadline)  # what's left of it

    Attributes:
        monotonic_at: The moment, as a `time.monotonic()` reading.
    """

    monotonic_at: float

    @classmethod
    def after(cls, seconds: float) -> Deadline:
        """Return the deadline `seconds` from now.

        Args:
            seconds: How long from now.

        Returns:
            The deadline.

        Raises:
            ValueError: `seconds` isn't a finite number above 0.
            TypeError: `seconds` isn't a number.
        """
        seconds = to_finite_float(seconds, name="seconds")
        check_positive_float(seconds, name="seconds")
        return cls(monotonic_at=time.monotonic() + seconds)

    def seconds_left(self) -> float:
        """Return the seconds left; 0 or less once the deadline has passed.

        Returns:
            The seconds left.
        """
        return self.monotonic_at - time.monotonic()

    def has_passed(self) -> bool:
        """Return whether the deadline has passed.

        Returns:
            True if no time is left.
        """
        return self.seconds_left() <= 0


class CallPool:
    """Threads that run calls at the same time, with a limit on how many.

    Build one and share it. A call that finds every slot taken is refused at once
    instead of waiting for one.

    A call that's late can't be stopped, so give each call a timeout of its own.
    Otherwise it keeps its slot, and the program can't exit until it ends.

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
            case Late() | Refused() | Raised(): ...
        pool.close()
    """

    def __init__(
        self,
        *,
        max_concurrent_calls: int,
        thread_name_prefix: str = "",
    ) -> None:
        """Build the pool. No thread starts until the first call.

        Args:
            max_concurrent_calls: The most calls running at once, over every `run_all`.
            thread_name_prefix: The start of each thread's name, to recognise them when
                debugging.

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
        """Run calls at the same time, and wait for them until a deadline.

        If the deadline has already passed, no call starts and each one is `Late`.

        Args:
            calls: The calls to run, each under a key of your choice.
            deadline: When to stop waiting.

        Returns:
            What became of each call, by its key, in the order of `calls`: `Done`,
            `Late`, `Refused` or `Raised`.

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
        """Stop accepting calls.

        It doesn't wait for those still running, which go on until they end.
        """
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _submit(self, call: Callable[[], object]) -> Future[object] | None:
        """Start `call` if a slot is free, or return None.

        The slot is freed when the call ends.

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
    """Return what became of `future`. `done` holds the ones that finished in time.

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
