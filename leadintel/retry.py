"""Shared classification and Retry-After handling for browser and provider calls."""

import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)


class Failure(Exception):
    """Only sanitized, user-facing messages belong here."""


class Blocked(Failure):
    pass


class Transient(Failure):
    def __init__(self, message: str, delay: float = 0):
        super().__init__(message)
        self.delay = delay


def retry_after(header: str | None) -> float:
    if not header:
        return 0
    try:
        return max(0, int(header))
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(header) - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return 0


def check_status(status: int, header: str | None = None) -> None:
    if status in (401, 403, 407, 451):
        raise Blocked(f"Access denied (HTTP {status})")
    if status in (408, 425, 429) or 500 <= status < 600:
        raise Transient(f"HTTP {status}", retry_after(header))
    if not 200 <= status < 300:
        raise Failure(f"HTTP {status}")


def retries(count: int, deadline: float | None = None) -> AsyncRetrying:
    backoff = wait_random_exponential(multiplier=1, min=0.5, max=10)

    def wait(state: RetryCallState) -> float:
        error = state.outcome.exception()
        delay = max(backoff(state), error.delay)
        if deadline is not None and time.monotonic() + delay >= deadline:
            raise Failure(f"{error} (retry exceeds time budget)")
        return delay

    return AsyncRetrying(
        stop=stop_after_attempt(count + 1),
        wait=wait,
        retry=retry_if_exception_type(Transient),
        reraise=True,
    )
