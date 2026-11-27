"""
═══════════════════════════════════════════════════════════════════════════════
SYNCHRONIZATION LAYER — Redis Shared State
═══════════════════════════════════════════════════════════════════════════════

WHY REDIS FOR SYNCHRONIZATION:
  Redis is an in-memory key-value store that also supports:
  - Pub/Sub: publish messages to channels, agents subscribe to them
  - Streams: durable ordered event log (like Kafka, but simpler)
  - Sorted Sets: leaderboards, priority queues
  - TTL: automatic expiration of keys

  In our system, Redis serves three purposes:
  1. Session store: cache conversation history (faster than DB per request)
  2. Agent communication: agents publish events, other agents subscribe
  3. Emotion trend cache: pre-computed analytics for the parent dashboard

WHY NOT JUST PASS STATE THROUGH THE GRAPH?
  LangGraph state handles within-request communication perfectly.
  Redis handles CROSS-REQUEST state:
  - A new session needs to know the child's recent emotion trend
  - The parent dashboard needs real-time updates
  - If the server restarts, in-memory state is lost; Redis survives
  - Multiple API server instances need shared state (horizontal scaling)

RUNNING REDIS LOCALLY:
  docker run -d -p 6379:6379 redis:7
  OR: brew install redis && redis-server

REDIS DATA SCHEMA:
  child:{child_id}:session:{session_id}:history  → List of messages (JSON)
  child:{child_id}:emotion_trend                 → Hash {emotion: count}
  child:{child_id}:recent_topics                 → List of topic strings
  session:{session_id}:turn_count                → Integer counter
  agent:metrics:emotion_latency                  → List of latency samples
  agent:metrics:intent_latency                   → List of latency samples
═══════════════════════════════════════════════════════════════════════════════
"""

import json
import time
import structlog
from typing import List, Dict, Optional
import redis
from redis.exceptions import ConnectionError, TimeoutError
from tenacity import retry, stop_after_attempt, wait_exponential

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# REDIS CLIENT WITH RETRY LOGIC
# ─────────────────────────────────────────────────────────────────────────────

class RedisClient:
    """
    Wrapper around redis-py with:
    1. Automatic retry on transient failures
    2. Connection pooling (multiple requests share connections)
    3. Graceful degradation (if Redis is down, return None not crash)

    CONNECTION POOL:
    Creating a new TCP connection per request is expensive (~5ms).
    A connection pool keeps connections alive and reuses them.
    redis-py uses connection pooling by default with ConnectionPool.

    DECODE_RESPONSES=True:
    Returns strings instead of bytes. Saves you from calling .decode()
    everywhere. Modern Python code should always use this setting.
    """

    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0):
        self.pool = redis.ConnectionPool(
            host=host,
            port=port,
            db=db,
            decode_responses=True,      # Return str not bytes
            max_connections=20,          # Pool size
            socket_keepalive=True,       # Keep TCP connections alive
            socket_connect_timeout=2,    # Fail fast if Redis is down
            socket_timeout=1,
        )
        self._client = None

    @property
    def client(self) -> redis.Redis:
        if self._client is None:
            self._client = redis.Redis(connection_pool=self.pool)
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.1, min=0.1, max=1.0),
        reraise=False,
    )
    def get(self, key: str) -> Optional[str]:
        """Get a value with automatic retry on transient failures."""
        try:
            return self.client.get(key)
        except (ConnectionError, TimeoutError) as e:
            log.warning("redis_get_failed", key=key, error=str(e))
            return None

    def set(self, key: str, value: str, ttl_seconds: Optional[int] = None) -> bool:
        """Set a value with optional TTL."""
        try:
            if ttl_seconds:
                return bool(self.client.setex(key, ttl_seconds, value))
            return bool(self.client.set(key, value))
        except (ConnectionError, TimeoutError) as e:
            log.warning("redis_set_failed", key=key, error=str(e))
            return False

    def lpush(self, key: str, *values) -> int:
        """Push values to the left of a list."""
        try:
            return self.client.lpush(key, *values)
        except Exception as e:
            log.warning("redis_lpush_failed", key=key, error=str(e))
            return 0

    def lrange(self, key: str, start: int, end: int) -> List[str]:
        """Get a range of list values."""
        try:
            return self.client.lrange(key, start, end)
        except Exception:
            return []

    def ltrim(self, key: str, start: int, end: int) -> bool:
        """Trim a list to only contain elements in the given range."""
        try:
            return bool(self.client.ltrim(key, start, end))
        except Exception:
            return False

    def hincrby(self, key: str, field: str, amount: int = 1) -> int:
        """Increment a hash field."""
        try:
            return self.client.hincrby(key, field, amount)
        except Exception:
            return 0

    def hgetall(self, key: str) -> Dict[str, str]:
        """Get all fields of a hash."""
        try:
            return self.client.hgetall(key)
        except Exception:
            return {}

    def expire(self, key: str, seconds: int) -> bool:
        """Set TTL on a key."""
        try:
            return bool(self.client.expire(key, seconds))
        except Exception:
            return False

    def delete(self, *keys) -> int:
        """Delete one or more keys."""
        try:
            return self.client.delete(*keys)
        except Exception:
            return 0

    def ping(self) -> bool:
        """Check if Redis is reachable."""
        try:
            return self.client.ping()
        except Exception:
            return False


# ─────────────────────────────────────────────────────────────────────────────
# SESSION MANAGER
# Manages conversation history in Redis
# ─────────────────────────────────────────────────────────────────────────────

class SessionManager:
    """
    Stores and retrieves conversation history per session.

    DESIGN:
    History is stored as a Redis List (ordered, allows efficient append).
    Each entry is a JSON-serialized message dict: {"role": "user", "content": "..."}

    TTL of 2 hours means abandoned conversations are cleaned up automatically.
    This prevents memory leaks in production.
    """

    SESSION_TTL = 60 * 60 * 2    # 2 hours
    MAX_HISTORY_LENGTH = 50       # Max messages to keep per session

    def __init__(self, redis_client: RedisClient):
        self.redis = redis_client

    def _history_key(self, session_id: str) -> str:
        return f"session:{session_id}:history"

    def get_history(self, session_id: str) -> List[Dict]:
        """
        Retrieve conversation history for a session.
        Returns a list of OpenAI-format message dicts.
        """
        key = self._history_key(session_id)
        # Get the last 40 messages (20 turns)
        raw_messages = self.redis.lrange(key, -40, -1)
        history = []
        for raw in raw_messages:
            try:
                history.append(json.loads(raw))
            except json.JSONDecodeError:
                log.warning("history_parse_failed", session_id=session_id)
        return history

    def append_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_response: str,
    ) -> None:
        """
        Add a user+assistant exchange to the session history.
        Also refreshes the TTL (extends session expiry on activity).
        """
        key = self._history_key(session_id)
        pipeline = self.redis.client.pipeline()  # Atomic operation

        # Push both messages atomically
        pipeline.rpush(key, json.dumps({"role": "user", "content": user_message}))
        pipeline.rpush(key, json.dumps({"role": "assistant", "content": assistant_response}))

        # Keep only the last MAX_HISTORY_LENGTH messages
        pipeline.ltrim(key, -self.MAX_HISTORY_LENGTH, -1)

        # Refresh TTL
        pipeline.expire(key, self.SESSION_TTL)

        try:
            pipeline.execute()
        except Exception as e:
            log.error("history_append_failed", session_id=session_id, error=str(e))

    def clear_session(self, session_id: str) -> None:
        """Remove all history for a session."""
        self.redis.delete(self._history_key(session_id))

    def get_turn_count(self, session_id: str) -> int:
        """Get number of turns (user messages) in the session."""
        history = self.get_history(session_id)
        return len([m for m in history if m.get("role") == "user"])


# ─────────────────────────────────────────────────────────────────────────────
# METRICS COLLECTOR
# Records agent performance metrics in Redis for monitoring
# ─────────────────────────────────────────────────────────────────────────────

class AgentMetricsCollector:
    """
    Lightweight in-Redis metrics collection.

    WHY NOT JUST USE PROMETHEUS?
    We use BOTH. Prometheus scrapes aggregate metrics (p50/p99 latency).
    Redis stores raw samples for real-time dashboards and debugging.

    HOW TO VIEW METRICS:
    After running the system, query Redis:
      LRANGE agent:metrics:emotion:latency_ms 0 99
      HGETALL agent:metrics:emotion:counts

    Or use the /metrics/agents endpoint in the FastAPI app.
    """

    METRICS_TTL = 60 * 60 * 24  # Keep 24 hours of metrics

    def __init__(self, redis_client: RedisClient):
        self.redis = redis_client

    def record_latency(self, agent_name: str, latency_ms: float) -> None:
        """Record a latency sample for an agent."""
        key = f"agent:metrics:{agent_name}:latency_ms"
        self.redis.lpush(key, round(latency_ms, 2))
        self.redis.ltrim(key, 0, 999)     # Keep last 1000 samples
        self.redis.expire(key, self.METRICS_TTL)

    def record_count(self, agent_name: str, category: str) -> None:
        """Increment a count (e.g., emotion=happy, intent=story)."""
        key = f"agent:metrics:{agent_name}:counts"
        self.redis.hincrby(key, category, 1)
        self.redis.expire(key, self.METRICS_TTL)

    def get_latency_stats(self, agent_name: str) -> Dict:
        """Get p50/p99 latency for an agent."""
        key = f"agent:metrics:{agent_name}:latency_ms"
        samples_raw = self.redis.lrange(key, 0, -1)
        if not samples_raw:
            return {}

        samples = sorted([float(s) for s in samples_raw])
        n = len(samples)
        return {
            "count": n,
            "p50_ms": samples[n // 2],
            "p95_ms": samples[int(n * 0.95)],
            "p99_ms": samples[int(n * 0.99)],
            "avg_ms": round(sum(samples) / n, 2),
        }


# ─────────────────────────────────────────────────────────────────────────────
# SINGLETONS
# ─────────────────────────────────────────────────────────────────────────────

import os

_redis_client: Optional[RedisClient] = None
_session_manager: Optional[SessionManager] = None
_metrics_collector: Optional[AgentMetricsCollector] = None


def get_redis_client() -> RedisClient:
    global _redis_client
    if _redis_client is None:
        host = os.environ.get("REDIS_HOST", "localhost")
        port = int(os.environ.get("REDIS_PORT", "6379"))
        _redis_client = RedisClient(host=host, port=port)
        if _redis_client.ping():
            log.info("redis_connected", host=host, port=port)
        else:
            log.warning("redis_unreachable", host=host, port=port,
                       note="System will work but session history won't persist")
    return _redis_client


def get_session_manager() -> SessionManager:
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager(get_redis_client())
    return _session_manager


def get_metrics_collector() -> AgentMetricsCollector:
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = AgentMetricsCollector(get_redis_client())
    return _metrics_collector
