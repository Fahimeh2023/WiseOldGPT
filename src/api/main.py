"""
═══════════════════════════════════════════════════════════════════════════════
FastAPI PRODUCTION BACKEND
═══════════════════════════════════════════════════════════════════════════════

THIS FILE IS THE ENTRY POINT FOR THE PRODUCTION SYSTEM.

Run locally:
  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Run with Docker:
  docker-compose up

API ENDPOINTS:
  POST  /chat                  → Send a message, get a response
  POST  /chat/stream           → Same, but streams tokens in real-time
  GET   /session/{id}/history  → Get conversation history
  GET   /dashboard/{child_id}/emotions → Emotion trend for parent dashboard
  GET   /metrics/agents        → Agent latency stats
  GET   /health                → Health check for load balancer

ARCHITECTURE DECISIONS:
  - Async everywhere: FastAPI + asyncio for non-blocking I/O
  - CORS enabled for local development (restrict in production)
  - Lifespan events: warm up expensive resources at startup, not per-request
  - Structured error responses (not raw Python exceptions)
  - Request ID tracking for distributed tracing
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import uuid
import time
import structlog
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Dict

import uvicorn
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agents.state import (
    ChatRequest, ChatResponse, EmotionTrendResponse,
    ChildProfile, ConversationState
)
from graph.agent_graph import get_graph, run_conversation
from agents.response_agent import ResponseAgent
from sync.redis_state import get_session_manager, get_metrics_collector
from memory.vector_store import get_vector_store

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# APPLICATION LIFESPAN
# Warm up expensive resources at startup (not per-request)
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    STARTUP:
    Load heavy resources before the first request.
    Without this, the first user gets 3-second latency while the
    model loads. With this, the model is already in memory.

    SHUTDOWN:
    Gracefully close connections (Redis, ChromaDB).
    """
    log.info("app_starting_up")
    start = time.perf_counter()

    # Pre-load the emotion model (loads from disk into RAM)
    from agents.emotion_agent import get_emotion_agent
    get_emotion_agent()

    # Pre-build the agent graph
    get_graph()

    # Pre-connect to Redis (establishes connection pool)
    get_session_manager()

    # Pre-connect to ChromaDB
    get_vector_store()

    elapsed = (time.perf_counter() - start) * 1000
    log.info("app_ready", warmup_ms=round(elapsed, 2))

    yield  # Application runs here

    # Shutdown
    log.info("app_shutting_down")


# ─────────────────────────────────────────────────────────────────────────────
# APP CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="WiseOldGPT Multi-Agent API",
    description="AI chatbot for school-age children with multi-agent architecture",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS: Allow frontend to call the API
# In production: replace "*" with your actual frontend domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Change to ["https://your-frontend.com"] in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# DEPENDENCIES
# FastAPI's dependency injection system
# ─────────────────────────────────────────────────────────────────────────────

def get_profile_store() -> Dict[str, ChildProfile]:
    """
    In a real system, profiles would be loaded from a database.
    For now, load from profile.txt files in a profiles/ directory.
    """
    # Cache profiles in memory after first load
    if not hasattr(get_profile_store, "_cache"):
        get_profile_store._cache = {}

        profiles_dir = os.environ.get("PROFILES_DIR", "./profiles")
        if os.path.exists(profiles_dir):
            for fname in os.listdir(profiles_dir):
                if fname.endswith(".txt"):
                    try:
                        profile = ChildProfile.from_profile_txt(
                            os.path.join(profiles_dir, fname)
                        )
                        get_profile_store._cache[profile.child_id] = profile
                        log.info("profile_loaded", child_id=profile.child_id)
                    except Exception as e:
                        log.error("profile_load_failed", file=fname, error=str(e))

        # Also try loading the demo profile from the repo root
        if os.path.exists("profile.txt"):
            try:
                demo_profile = ChildProfile.from_profile_txt("profile.txt")
                get_profile_store._cache[demo_profile.child_id] = demo_profile
                get_profile_store._cache["demo"] = demo_profile  # Alias
            except Exception as e:
                log.warning("demo_profile_load_failed", error=str(e))

    return get_profile_store._cache


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CHAT ENDPOINT (non-streaming)
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    x_request_id: str = Header(default=None),
):
    """
    Main chat endpoint.

    FLOW:
    1. Load child profile
    2. Load conversation history from Redis
    3. Build initial LangGraph state
    4. Run multi-agent graph
    5. Save turn to Redis + vector store
    6. Return structured response

    REQUEST ID HEADER:
    If the client sends X-Request-ID, we propagate it through all logs.
    This lets you trace a single request across your entire system.
    """
    request_id = x_request_id or str(uuid.uuid4())[:8]

    # Bind request context to all log entries in this scope
    log.bind(request_id=request_id, session_id=request.session_id)

    start = time.perf_counter()

    # Load profile
    profiles = get_profile_store()
    profile = profiles.get(request.child_id) or profiles.get("demo")
    if not profile:
        raise HTTPException(
            status_code=404,
            detail=f"Child profile '{request.child_id}' not found. "
                   f"Check PROFILES_DIR environment variable."
        )

    # Load history from Redis
    session_mgr = get_session_manager()
    history = session_mgr.get_history(request.session_id)

    # Build initial state
    initial_state = request.to_initial_state(profile, history)

    # Run the multi-agent graph
    final_state: ConversationState = run_conversation(initial_state)

    # Validate we got a response
    if not final_state.get("response"):
        raise HTTPException(status_code=500, detail="Agent graph produced no response")

    # Save turn to Redis session history
    session_mgr.append_turn(
        session_id=request.session_id,
        user_message=request.message,
        assistant_response=final_state["response"],
    )

    # Build response
    total_ms = (time.perf_counter() - start) * 1000

    response = ChatResponse(
        session_id=request.session_id,
        response=final_state["response"],
        emotion=final_state["emotion_result"].primary_emotion if final_state.get("emotion_result") else "neutral",
        intent=final_state["intent_result"].intent if final_state.get("intent_result") else "casual",
        confidence=final_state["emotion_result"].confidence if final_state.get("emotion_result") else 0.5,
        safety_level=final_state["safety_result"].risk_level if final_state.get("safety_result") else "none",
        turn_number=final_state.get("turn_number", 0),
        latency_ms=round(total_ms, 2),
    )

    # Record metrics
    try:
        metrics = get_metrics_collector()
        metrics.record_latency("total", total_ms)
        if final_state.get("emotion_result"):
            metrics.record_count("emotion", final_state["emotion_result"].primary_emotion)
        if final_state.get("intent_result"):
            metrics.record_count("intent", final_state["intent_result"].intent)
    except Exception:
        pass  # Metrics failure never breaks the response

    log.info("chat_complete",
            emotion=response.emotion,
            intent=response.intent,
            latency_ms=response.latency_ms)

    return response


# ─────────────────────────────────────────────────────────────────────────────
# STREAMING ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    Streaming chat endpoint using Server-Sent Events (SSE).

    HOW SSE WORKS:
    The response is a continuous HTTP connection. The server sends
    lines formatted as "data: {content}\n\n" and keeps the connection open.
    The client receives tokens one at a time and displays them.

    CLIENT USAGE (JavaScript):
    const eventSource = new EventSource('/chat/stream');
    eventSource.onmessage = (e) => {
        if (e.data === '[DONE]') { eventSource.close(); return; }
        const data = JSON.parse(e.data);
        appendToUI(data.token);
    };

    TECHNICAL NOTE:
    We run the analysis agents (emotion, intent, safety, memory) FIRST,
    then stream only the response generation phase.
    This ensures safety checks run before any tokens are streamed.
    """
    profiles = get_profile_store()
    profile = profiles.get(request.child_id) or profiles.get("demo")
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")

    session_mgr = get_session_manager()
    history = session_mgr.get_history(request.session_id)
    initial_state = request.to_initial_state(profile, history)

    # Run all agents EXCEPT response_agent synchronously first
    # This is necessary because we need safety/intent before streaming
    import asyncio
    from agents.emotion_agent import get_emotion_agent
    from agents.specialized_agents import IntentAgent, SafetyAgent, MemoryAgent

    # Fan-out: run emotion + intent in parallel
    loop = asyncio.get_event_loop()
    emotion_agent = get_emotion_agent()
    intent_agent = IntentAgent()

    # Run both in parallel using asyncio.gather with thread pool
    emotion_result_dict, intent_result_dict = await asyncio.gather(
        loop.run_in_executor(None, emotion_agent.run, initial_state),
        loop.run_in_executor(None, intent_agent.run, initial_state),
    )

    # Merge partial updates into state
    state = dict(initial_state)
    state.update(emotion_result_dict)
    state.update(intent_result_dict)

    # Run safety and memory sequentially
    safety_result_dict = await loop.run_in_executor(
        None, SafetyAgent().run, state
    )
    state.update(safety_result_dict)

    memory_result_dict = await loop.run_in_executor(
        None, MemoryAgent().run, state
    )
    state.update(memory_result_dict)

    # Stream the response
    response_agent = ResponseAgent(streaming=True)
    full_response = []

    async def token_generator() -> AsyncGenerator[str, None]:
        """
        Async generator that yields SSE-formatted tokens.
        Runs response_agent.stream() in a thread pool to avoid blocking.
        """
        import json as _json
        try:
            # Stream tokens from the response agent
            for token in response_agent.stream(state):
                full_response.append(token)
                # SSE format: "data: {json}\n\n"
                yield f"data: {_json.dumps({'token': token})}\n\n"

            # Send the DONE signal
            yield f"data: {_json.dumps({'done': True, 'emotion': state.get('emotion_result', {}).primary_emotion if state.get('emotion_result') else 'neutral'})}\n\n"

            # Save to Redis after streaming completes
            complete_response = "".join(full_response)
            session_mgr.append_turn(
                session_id=request.session_id,
                user_message=request.message,
                assistant_response=complete_response,
            )
            # FIX: the streaming path never reached postprocess, so long-term memory
            # was never written for streamed chats (the UI's default path).
            try:
                state["response"] = complete_response
                MemoryAgent().store_turn(state)
            except Exception as e:
                log.error("stream_memory_store_failed", error=str(e))

        except Exception as e:
            log.error("streaming_failed", error=str(e))
            yield f"data: {_json.dumps({'error': 'Stream interrupted'})}\n\n"

    return StreamingResponse(
        token_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable Nginx buffering
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# PARENT DASHBOARD ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/dashboard/{child_id}/emotions", response_model=EmotionTrendResponse)
async def get_emotion_trend(child_id: str, days: int = 7):
    """
    Emotion trend data for the parent dashboard.

    WHAT PARENTS SEE:
    - A bar chart of emotions over the last 7/14/30 days
    - The dominant emotion (e.g., "Your child has been feeling mostly happy")
    - Number of sessions analyzed
    - Any concerning patterns (e.g., "sadness appeared 5 times this week")

    This is a differentiating feature — no basic chatbot has this.
    """
    vector_store = get_vector_store()
    emotion_counts = vector_store.get_emotion_history(
        child_id=child_id,
        days_back=days
    )

    # Also get from Redis (more recent, faster)
    from sync.redis_state import get_redis_client
    redis = get_redis_client()
    trend_key = f"child:{child_id}:emotion_trend"
    redis_counts = redis.hgetall(trend_key)
    for emotion, count in redis_counts.items():
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + int(count)

    if not emotion_counts:
        return EmotionTrendResponse(
            child_id=child_id,
            period_days=days,
            emotion_counts={},
            dominant_emotion="neutral",
            sessions_analyzed=0,
        )

    dominant = max(emotion_counts, key=emotion_counts.get)
    total_sessions = sum(emotion_counts.values())

    return EmotionTrendResponse(
        child_id=child_id,
        period_days=days,
        emotion_counts=emotion_counts,
        dominant_emotion=dominant,
        sessions_analyzed=total_sessions,
    )


# ─────────────────────────────────────────────────────────────────────────────
# HEALTH + METRICS ENDPOINTS
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """
    Used by load balancers and Kubernetes to check if the app is healthy.
    Returns 200 if healthy, 503 if not.
    """
    from sync.redis_state import get_redis_client
    redis_ok = get_redis_client().ping()

    status = "healthy" if redis_ok else "degraded"
    code = 200 if redis_ok else 503

    # FIX: the status code was computed but never returned (always 200).
    return JSONResponse(status_code=code, content={
        "status": status,
        "redis": "ok" if redis_ok else "unavailable",
        "version": "2.0.0",
    })


@app.get("/metrics/agents")
async def agent_metrics():
    """
    Returns latency and count metrics for each agent.
    Useful for monitoring and debugging performance.
    """
    metrics = get_metrics_collector()
    return {
        "emotion_agent": metrics.get_latency_stats("emotion_agent"),
        "intent_agent": metrics.get_latency_stats("intent_agent"),
        "safety_agent": metrics.get_latency_stats("safety_agent"),
        "memory_agent": metrics.get_latency_stats("memory_agent"),
        "response_agent": metrics.get_latency_stats("response_agent"),
        "total": metrics.get_latency_stats("total"),
    }


@app.get("/session/{session_id}/history")
async def get_session_history(session_id: str):
    """Get conversation history for a session."""
    session_mgr = get_session_manager()
    history = session_mgr.get_history(session_id)
    return {
        "session_id": session_id,
        "turn_count": len([m for m in history if m.get("role") == "user"]),
        "history": history,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,               # Hot reload on code changes (dev only)
        log_level="info",
        access_log=True,
    )
