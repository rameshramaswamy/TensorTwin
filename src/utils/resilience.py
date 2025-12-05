import logging
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from src.utils.exceptions import StorageError

logger = logging.getLogger("tensortwin.resilience")

def storage_retry_policy():
    """
    Retry 3 times with exponential backoff (1s, 2s, 4s)
    Only retry on StorageError (expected transient failures)
    """
    return retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((StorageError, ConnectionError)),
        before_sleep=lambda retry_state: logger.warning(f"Transient failure. Retrying... {retry_state.attempt_number}/3")
    )