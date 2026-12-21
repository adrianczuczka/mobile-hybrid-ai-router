"""Lightweight in-memory per-IP and global daily rate limiter for public endpoints.

Protects public ``POST /v1/search/extract`` deployments (zero-config mobile apps)
against traffic spikes and scraping abuse without requiring Redis or external
state. When a limit is exceeded, callers receive HTTP 429 with ``Retry-After``
and mobile clients silently fall back to keyless search.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True)
class RateLimitResult:
    """Outcome of a single rate-limit check."""

    allowed: bool
    retry_after_seconds: int = 0
    reason: str = ""


class SearchExtractRateLimiter:
    """Sliding-window per-IP throttle + UTC global daily cap.

    Setting either limit to ``0`` disables that check.
    """

    def __init__(
        self,
        *,
        per_ip_per_minute: int = 20,
        daily_global_cap: int = 500,
        max_tracked_ips: int = 4096,
        monotonic_clock: Callable[[], float] = time.monotonic,
        utc_date_fn: Callable[[], str] | None = None,
    ) -> None:
        self._per_ip_per_minute = max(0, int(per_ip_per_minute))
        self._daily_global_cap = max(0, int(daily_global_cap))
        self._max_tracked_ips = max(64, int(max_tracked_ips))
        self._monotonic = monotonic_clock
        self._utc_date_fn = utc_date_fn or (
            lambda: datetime.now(UTC).strftime("%Y-%m-%d")
        )
        self._lock = threading.Lock()
        self._ip_windows: dict[str, deque[float]] = {}
        self._day_key: str = self._utc_date_fn()
        self._day_count: int = 0

    def check_and_record(self, client_ip: str) -> RateLimitResult:
        """Atomically check quotas and record one request when allowed."""
        if self._per_ip_per_minute == 0 and self._daily_global_cap == 0:
            return RateLimitResult(allowed=True)

        now = self._monotonic()
        today = self._utc_date_fn()
        ip_key = (client_ip or "unknown").strip() or "unknown"

        with self._lock:
            # 1. Global UTC daily quota check
            if today != self._day_key:
                self._day_key = today
                self._day_count = 0

            if self._daily_global_cap > 0 and self._day_count >= self._daily_global_cap:
                return RateLimitResult(
                    allowed=False,
                    retry_after_seconds=3600,
                    reason=(
                        f"Daily search extraction quota ({self._daily_global_cap}/day) "
                        "exhausted. Try again later or configure your own backend URL."
                    ),
                )

            # 2. Per-IP 60-second sliding window check
            if self._per_ip_per_minute > 0:
                cutoff = now - 60.0
                window = self._ip_windows.get(ip_key)
                if window is None:
                    if len(self._ip_windows) >= self._max_tracked_ips:
                        self._evict_stale_locked(cutoff)
                    window = deque()
                    self._ip_windows[ip_key] = window
                else:
                    while window and window[0] <= cutoff:
                        window.popleft()

                if len(window) >= self._per_ip_per_minute:
                    retry_after = max(1, int(math.ceil(60.0 - (now - window[0]))))
                    return RateLimitResult(
                        allowed=False,
                        retry_after_seconds=retry_after,
                        reason=(
                            f"Rate limit exceeded ({self._per_ip_per_minute} requests/minute per IP)."
                        ),
                    )
                window.append(now)

            if self._daily_global_cap > 0:
                self._day_count += 1

        return RateLimitResult(allowed=True)

    def _evict_stale_locked(self, cutoff: float) -> None:
        stale_keys = [
            key
            for key, win in self._ip_windows.items()
            if not win or win[-1] <= cutoff
        ]
        for key in stale_keys:
            self._ip_windows.pop(key, None)
        if len(self._ip_windows) >= self._max_tracked_ips:
            # Drop oldest half deterministically to bound memory under IP-spray attacks.
            oldest = sorted(
                self._ip_windows.items(),
                key=lambda item: item[1][-1] if item[1] else 0.0,
            )
            for key, _ in oldest[: len(oldest) // 2]:
                self._ip_windows.pop(key, None)
