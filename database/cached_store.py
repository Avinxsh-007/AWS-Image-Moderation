"""Short-TTL cache wrapper for HistoryStoreProtocol to reduce Athena query cost/latency."""

from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from services.interfaces import HistoryStoreProtocol
from utils.config import TEST_DATA_DIR


class CachedHistoryStore:
    """Caches read queries for a short TTL and invalidates on writes or clears."""

    def __init__(
        self,
        inner_store: HistoryStoreProtocol,
        ttl_seconds: float = 20.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.inner = inner_store
        self.ttl_seconds = ttl_seconds
        self._clock = clock_fn
        self._summary_cache: Optional[Tuple[float, Dict[str, Any]]] = None
        self._records_cache: Dict[Tuple[str, Tuple[str, ...], Optional[int]], Tuple[float, List[Dict[str, Any]]]] = {}

    def invalidate_cache(self) -> None:
        """Clear cached summary metrics and query results."""
        self._summary_cache = None
        self._records_cache.clear()

    def save_record(self, record: Dict[str, Any]) -> Any:
        result = self.inner.save_record(record)
        self.invalidate_cache()
        return result

    def fetch_records(
        self,
        search_query: str = "",
        decisions: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        now = self._clock()
        dec_key = tuple(decisions) if decisions is not None else ("__ALL__",)
        cache_key = (search_query.strip().lower(), dec_key, limit)
        cached = self._records_cache.get(cache_key)
        if cached is not None and (now - cached[0]) < self.ttl_seconds:
            return [dict(item) for item in cached[1]]

        fresh = self.inner.fetch_records(
            search_query=search_query,
            decisions=decisions,
            limit=limit,
        )
        self._records_cache[cache_key] = (now, [dict(item) for item in fresh])
        return fresh

    def get_summary_metrics(self) -> Dict[str, Any]:
        now = self._clock()
        if self._summary_cache is not None and (now - self._summary_cache[0]) < self.ttl_seconds:
            return dict(self._summary_cache[1])

        fresh = self.inner.get_summary_metrics()
        self._summary_cache = (now, dict(fresh))
        return fresh

    def clear_all_records(
        self,
        clear_test_images: bool = False,
        test_data_dir: Path = TEST_DATA_DIR,
    ) -> Tuple[int, int]:
        result = self.inner.clear_all_records(
            clear_test_images=clear_test_images,
            test_data_dir=test_data_dir,
        )
        self.invalidate_cache()
        return result
