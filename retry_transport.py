import time
import asyncio
import random
import logging
import threading
import typing
from typing import Optional, Iterable, AsyncIterable, Generator, AsyncGenerator
from types import TracebackType

import httpx

# Configure logging
logger = logging.getLogger("RetryTransport")
# Ensure logging output is visible if not configured elsewhere
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


class TokenBucket:
    """
    Thread-safe Token Bucket implementation for rate limiting.
    Supports "borrowing" from the future to allow non-blocking wait calculation.
    """
    def __init__(self, rate: float, capacity: float):
        """
        :param rate: Tokens per second.
        :param capacity: Maximum burst capacity.
        """
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last_update = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> float:
        """
        Acquire tokens. Returns the number of seconds to wait.
        If wait_time > 0, the caller should sleep for that duration.
        """
        with self._lock:
            now = time.monotonic()
            time_passed = now - self.last_update
            self.last_update = now

            # Refill tokens
            self.tokens = min(self.capacity, self.tokens + time_passed * self.rate)

            if self.tokens >= tokens:
                self.tokens -= tokens
                return 0.0
            else:
                # Calculate wait time based on deficit
                deficit = tokens - self.tokens
                wait_time = deficit / self.rate
                
                # "Borrow" tokens (go into debt) to reserve the slot
                self.tokens -= tokens
                return wait_time


class RetryTransport(httpx.BaseTransport, httpx.AsyncBaseTransport):
    """
    A transport middleware that adds retry logic with exponential backoff 
    and client-side rate limiting.

    Usage:
        base_transport = httpx.HTTPTransport()
        retry_transport = RetryTransport(
            transport=base_transport,
            max_retries=3,
            rate_limit_rate=10.0
        )
        client = httpx.Client(transport=retry_transport)
        client.get("https://example.com")
    """
    def __init__(
        self,
        transport: typing.Union[httpx.BaseTransport, httpx.AsyncBaseTransport],
        max_retries: int = 3,
        backoff_base: float = 0.1,
        backoff_cap: float = 60.0,
        rate_limit_rate: float = 10.0,  # requests per second
        rate_limit_capacity: float = 10.0,
        jitter_ratio: float = 1.0,  # Full jitter
        retry_status_codes: Iterable[int] = (502, 503, 504),
        retry_methods: Iterable[str] = ("GET", "HEAD", "OPTIONS"),
    ):
        self.transport = transport
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.jitter_ratio = jitter_ratio
        self.retry_status_codes = set(retry_status_codes)
        self.retry_methods = set(retry_methods)
        
        # Rate limiter
        self.limiter = TokenBucket(rate_limit_rate, rate_limit_capacity)

    def _calculate_backoff(self, attempt: int) -> float:
        """
        Exponential Backoff with Full Jitter.
        sleep = random(0, min(cap, base * 2^attempt))
        """
        # attempt is 0-indexed in loop, so for backoff calc we might want 1-based or 2^attempt
        # "attempt" passed here will be the retry count (1, 2, 3...)
        exponent = attempt - 1
        max_sleep = min(self.backoff_cap, self.backoff_base * (2 ** exponent))
        
        if self.jitter_ratio > 0:
            return random.uniform(0, max_sleep)
        return max_sleep

    def _should_retry(
        self, 
        request: httpx.Request, 
        response: Optional[httpx.Response], 
        exception: Optional[Exception],
        attempt: int,
        config: dict
    ) -> bool:
        # Check max retries
        current_max_retries = config.get("max_retries", self.max_retries)
        if attempt > current_max_retries:
            return False

        # Check methods
        # Allow override via "force_retry" or similar if needed, 
        # but prompt says "extensions... single request level strategy override"
        # We can look for "retry_methods" in config
        allowed_methods = config.get("retry_methods", self.retry_methods)
        if request.method not in allowed_methods:
            return False

        # Check Exception
        if exception:
            # Retry on network errors
            if isinstance(exception, (httpx.NetworkError, httpx.TimeoutException, httpx.ConnectError, httpx.ReadError, httpx.WriteError, httpx.PoolTimeout)):
                return True
            return False

        # Check Status Code
        if response:
            retry_codes = config.get("retry_status_codes", self.retry_status_codes)
            if response.status_code in retry_codes:
                return True
        
        return False

    def _get_config(self, request: httpx.Request) -> dict:
        """Extract retry config from request extensions."""
        return request.extensions.get("retry_config", {})

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if not isinstance(self.transport, httpx.BaseTransport):
            raise RuntimeError("Inner transport does not support sync execution")

        config = self._get_config(request)
        attempt = 0
        last_exception = None
        
        while True:
            attempt += 1
            
            # Rate Limiting
            if not config.get("skip_rate_limit", False):
                wait_time = self.limiter.acquire()
                if wait_time > 0:
                    logger.info(f"Rate limit exceeded. Waiting {wait_time:.4f}s")
                    time.sleep(wait_time)

            try:
                response = self.transport.handle_request(request)
                
                if self._should_retry(request, response, None, attempt, config):
                    response.close()  # Close failed response before retrying
                    logger.info(f"Retrying request {request.method} {request.url} (Attempt {attempt}, Status {response.status_code})")
                else:
                    return response

            except Exception as exc:
                last_exception = exc
                if self._should_retry(request, None, exc, attempt, config):
                    logger.warning(f"Retrying request {request.method} {request.url} (Attempt {attempt}, Error {exc})")
                else:
                    raise exc

            # If we are here, we need to retry
            # Check if we exceeded max retries is done inside _should_retry, 
            # but _should_retry returns True if we SHOULD retry. 
            # Wait, my _should_retry checks attempt > max_retries. 
            # If attempt (which is 1 now) > max_retries, it returns False.
            # So we need to handle the loop exit if _should_retry returned False.
            # Actually, I used _should_retry inside the if/else blocks above.
            
            # Let's refine the loop logic.
            # Easier: Check if we can retry.
            
            # Re-check retry allowance
            # Current attempt is `attempt`. If we want to retry, we will do attempt+1.
            # So we check if attempt < max_retries (or attempt <= max_retries if max_retries is count of RETRIES, not total attempts)
            # Usually max_retries=3 means 3 RETRIES + 1 initial = 4 total attempts.
            # My `attempt` variable counts total attempts (starts at 1).
            # So if attempt > max_retries, we stop? No, if attempt > max_retries, we have done max_retries+1 attempts.
            
            # Let's fix logic:
            # We already checked _should_retry logic above.
            # If we reached here, it means we DECIDED to retry (returned True).
            # BUT, wait.
            # In the `try` block: `if self._should_retry(...)` -> `response.close()`, log, then fall through to backoff.
            # In `except` block: `if self._should_retry(...)` -> log, fall through.
            # If `else` (no retry), we return or raise.
            
            # So if we are here, we are retrying.
            backoff = self._calculate_backoff(attempt)
            logger.info(f"Sleeping {backoff:.4f}s before next retry")
            time.sleep(backoff)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if not isinstance(self.transport, httpx.AsyncBaseTransport):
            raise RuntimeError("Inner transport does not support async execution")

        config = self._get_config(request)
        attempt = 0
        last_exception = None

        while True:
            attempt += 1

            # Rate Limiting
            if not config.get("skip_rate_limit", False):
                wait_time = self.limiter.acquire()
                if wait_time > 0:
                    logger.info(f"Rate limit exceeded. Waiting {wait_time:.4f}s")
                    await asyncio.sleep(wait_time)

            try:
                response = await self.transport.handle_async_request(request)
                
                if self._should_retry(request, response, None, attempt, config):
                    await response.aclose()
                    logger.info(f"Retrying request {request.method} {request.url} (Attempt {attempt}, Status {response.status_code})")
                else:
                    return response

            except Exception as exc:
                last_exception = exc
                if self._should_retry(request, None, exc, attempt, config):
                    logger.warning(f"Retrying request {request.method} {request.url} (Attempt {attempt}, Error {exc})")
                else:
                    raise exc

            backoff = self._calculate_backoff(attempt)
            logger.info(f"Sleeping {backoff:.4f}s before next retry")
            await asyncio.sleep(backoff)

    def close(self):
        if hasattr(self.transport, 'close'):
            self.transport.close()

    async def aclose(self):
        if hasattr(self.transport, 'aclose'):
            await self.transport.aclose()

import typing
