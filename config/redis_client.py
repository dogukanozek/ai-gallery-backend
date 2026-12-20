import threading

import redis
from django.conf import settings

_pool_lock = threading.Lock()
_pools: dict[tuple[str, bool], redis.ConnectionPool] = {}


def get_redis_client(*, decode_responses: bool = False) -> redis.Redis:
    """Return a Redis client backed by a shared, timeout-bounded ConnectionPool."""
    url = settings.CELERY_BROKER_URL
    key = (url, decode_responses)
    pool = _pools.get(key)
    if pool is None:
        with _pool_lock:
            pool = _pools.get(key)
            if pool is None:
                pool = redis.ConnectionPool.from_url(
                    url,
                    socket_connect_timeout=2,
                    socket_timeout=5,
                    decode_responses=decode_responses,
                )
                _pools[key] = pool
    return redis.Redis(connection_pool=pool)


def reset_redis_pools() -> None:
    """Close and clear cached Redis pools (useful for tests or config reloads)."""
    with _pool_lock:
        for pool in _pools.values():
            try:
                pool.disconnect()
            except Exception:
                pass
        _pools.clear()
