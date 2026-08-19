"""Shared HTTP helper for the scrape_*.py scripts.

Kept separate from text_utils.py (pure string processing) since this is
network plumbing -- reused across scripts for the same reason as
text_utils.py: it carries no language-specific data/vocabulary/model logic.
"""
import time

import requests

RETRYABLE_EXCEPTIONS = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)


def get_with_retry(session: requests.Session, url: str, *, max_attempts: int = 3,
                    retry_delay_seconds: float = 5.0, **kwargs) -> requests.Response:
    """`session.get` with retries for transient network failures (DNS blips, timeouts).

    Does NOT retry on HTTP error status codes (a 403/404/500 is a real
    response, not a transient failure) -- only on the connection actually
    failing to complete, e.g. NameResolutionError, ConnectTimeout. Re-raises
    the last exception if every attempt fails, so callers can still choose
    to skip/log that single request rather than crash the whole run.
    """
    last_exception = None
    for attempt in range(1, max_attempts + 1):
        try:
            return session.get(url, **kwargs)
        except RETRYABLE_EXCEPTIONS as e:
            last_exception = e
            if attempt < max_attempts:
                time.sleep(retry_delay_seconds)
    raise last_exception
