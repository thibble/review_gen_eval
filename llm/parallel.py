"""Parallel LLM execution with rate limiting."""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Callable, Sequence, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


@dataclass
class ParallelConfig:
    """Configuration for parallel execution."""

    enabled: bool = True
    max_concurrent: int = 5
    rate_limit_rpm: int = 60
    retry_attempts: int = 3
    retry_delay_sec: float = 5.0


class RateLimiter:
    """Token bucket rate limiter for API calls.

    Creates asyncio.Lock lazily to avoid event loop binding issues.
    """

    def __init__(self, rpm: int):
        """Initialize rate limiter.

        Args:
            rpm: Requests per minute (0 = unlimited)
        """
        self.rpm = rpm
        self.interval = 60.0 / rpm if rpm > 0 else 0
        self.last_call = 0.0
        self._lock: asyncio.Lock | None = None

    async def acquire(self) -> None:
        """Wait if necessary to respect rate limit."""
        if self.interval == 0:
            return

        # Create lock lazily in the current event loop
        if self._lock is None:
            self._lock = asyncio.Lock()

        async with self._lock:
            now = time.time()
            wait_time = self.last_call + self.interval - now
            if wait_time > 0:
                await asyncio.sleep(wait_time)
            self.last_call = time.time()


class ParallelExecutor:
    """Execute LLM calls in parallel with rate limiting and retries.

    Creates asyncio primitives lazily to work with asyncio.run().
    """

    def __init__(self, config: ParallelConfig):
        """Initialize executor.

        Args:
            config: Parallel execution configuration
        """
        self.config = config
        self._semaphore: asyncio.Semaphore | None = None
        self.rate_limiter = RateLimiter(config.rate_limit_rpm)

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Get or create semaphore for current event loop."""
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.config.max_concurrent)
        return self._semaphore

    async def _call_with_retry(
        self, func: Callable[[T], R], item: T, item_id: str
    ) -> R | None:
        """Execute a single call with retries on rate limit errors.

        Returns None on failure instead of raising, so other items continue.
        """
        for attempt in range(self.config.retry_attempts):
            try:
                async with self._get_semaphore():
                    await self.rate_limiter.acquire()
                    loop = asyncio.get_event_loop()
                    return await loop.run_in_executor(None, func, item)

            except Exception as e:
                is_rate_limit = "429" in str(e) or "rate" in str(e).lower()

                if is_rate_limit and attempt < self.config.retry_attempts - 1:
                    delay = self.config.retry_delay_sec * (2**attempt)
                    logger.warning(
                        f"Rate limit hit for {item_id}, retrying in {delay}s "
                        f"(attempt {attempt + 1}/{self.config.retry_attempts})"
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.exception(f"Failed to process {item_id} after {attempt + 1} attempts")
                    return None  # Return None instead of raising

        return None

    async def map_async(
        self,
        func: Callable[[T], R],
        items: Sequence[T],
        get_id: Callable[[T], str] = lambda x: str(x),
    ) -> list[R | None]:
        """Apply func to all items in parallel with rate limiting."""
        if not self.config.enabled:
            return [func(item) for item in items]

        # Reset asyncio primitives for new event loop (asyncio.run creates new loop each time)
        self._semaphore = None
        self.rate_limiter._lock = None

        tasks = [self._call_with_retry(func, item, get_id(item)) for item in items]
        return await asyncio.gather(*tasks, return_exceptions=False)

    def map(
        self,
        func: Callable[[T], R],
        items: Sequence[T],
        get_id: Callable[[T], str] = lambda x: str(x),
    ) -> list[R | None]:
        """Sync wrapper for map_async."""
        if not self.config.enabled:
            return [func(item) for item in items]
        return asyncio.run(self.map_async(func, items, get_id))

