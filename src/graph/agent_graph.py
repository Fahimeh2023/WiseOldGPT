r"""
═══════════════════════════════════════════════════════════════════════════════
AGENT GRAPH — LangGraph Orchestration Engine
═══════════════════════════════════════════════════════════════════════════════

THIS IS THE MOST IMPORTANT FILE IN THE PROJECT.

LangGraph turns a collection of agents into a coordinated system with:
1. Explicit execution order (who runs first, second, in parallel)
2. Conditional routing (different paths based on agent outputs)
3. State management (what data flows between agents)
4. Built-in tracing (every execution is automatically traced in LangSmith)
5. Error recovery (retry failed nodes, fallback paths)

EXECUTION FLOW:
                    [START]
                       │
                [preprocess]          ← Validate input, load state
                  /        \
          [emotion]       [intent]    ← Run in PARALLEL (fan-out)
                  \        /
                [join_parallel]       ← Wait for both, merge results
                       │
                  [safety]            ← Needs emotion + intent to decide
                       │
                  [memory]            ← Needs emotion to search semantically
                       │
              [check_safety_route]    ← Conditional: block or proceed?
                  /         \
          [blocked]      [generate]   ← Route based on safety level
                              │
                         [postprocess] ← Update memory, log metrics
                              │
                           [END]

PARALLEL EXECUTION:
The emotion and intent agents run simultaneously (in parallel threads).
Total latency = max(emotion_latency, intent_latency), not their sum.
With both taking ~300ms, parallel execution saves ~300ms per request.

This is implemented using LangGraph's "fan-out" pattern:
add_node + add_edge to both nodes from same parent,
then a join node that waits for both.

VERSION NOTE:
This uses LangGraph 0.1.x API. The StateGraph API is stable.
If you're on 0.2.x, the pattern is identical, method names unchanged.
═══════════════════════════════════════════════════════════════════════════════
"""

import asyncio
import time
import structlog
from typing import Literal, Any
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from agents.state import ConversationState
from agents.emotion_agent import get_emotion_agent
from agents.specialized_agents import IntentAgent, SafetyAgent, MemoryAgent
from agents.response_agent import ResponseAgent

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH NODE FUNCTIONS
# These are the actual functions registered as nodes in the graph.
# Each must accept ConversationState and return a partial state update dict.
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_node(state: ConversationState) -> dict:
    """
    First node — validates input and initializes turn metadata.
    No LLM calls here — must be fast (<1ms).
    """
    import uuid
    from datetime import datetime, timezone

    if not state.get("session_id"):
        raise ValueError("session_id is required")
    if not state.get("user_message") or not state["user_message"].strip():
        raise ValueError("user_message cannot be empty")

    log.info("turn_start",
            session_id=state["session_id"],
            turn=state.get("turn_number", 0),
            message_preview=state["user_message"][:50])

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent_trace": ["preprocess"],
    }


def emotion_node(state: ConversationState) -> dict:
    """Wraps EmotionAgent.run() for the graph."""
    agent = get_emotion_agent()
    return agent.run(state)


def intent_node(state: ConversationState) -> dict:
    """Wraps IntentAgent.run() for the graph."""
    # IntentAgent is stateless — safe to create per-request
    # In a high-throughput system, you'd use a singleton pool
    agent = IntentAgent()
    return agent.run(state)


def join_parallel_node(state: ConversationState) -> dict:
    """
    Synchronization point after parallel fan-out.

    WHY THIS EXISTS:
    LangGraph's parallel execution fills in the state independently.
    By the time we reach this node, both emotion_result and intent_result
    are already in the state. This node is a logical "wait point" that
    confirms both ran before proceeding.

    In practice, this node does lightweight validation.
    """
    emotion = state.get("emotion_result")
    intent = state.get("intent_result")

    if not emotion:
        log.warning("emotion_result_missing", session_id=state["session_id"])
    if not intent:
        log.warning("intent_result_missing", session_id=state["session_id"])

    log.info("parallel_join",
            emotion=emotion.primary_emotion if emotion else "missing",
            intent=intent.intent if intent else "missing")

    return {
        "agent_trace": ["parallel_join"],
    }


def safety_node(state: ConversationState) -> dict:
    """Wraps SafetyAgent.run() for the graph."""
    agent = SafetyAgent()
    return agent.run(state)


def memory_node(state: ConversationState) -> dict:
    """Wraps MemoryAgent.run() for the graph."""
    agent = MemoryAgent()
    return agent.run(state)


def response_node(state: ConversationState) -> dict:
    """Wraps ResponseAgent.run() for the graph."""
    agent = ResponseAgent(streaming=False)
    return agent.run(state)


def blocked_response_node(state: ConversationState) -> dict:
    """
    Generates a safe, supportive response for high-risk safety situations.
    Used when safety_result.risk_level is 'high' or 'critical'.
    """
    safety = state.get("safety_result")
    risk_level = safety.risk_level if safety else "unknown"

    if risk_level in ("critical", "unknown"):
        response = (
            f"I'm really glad you're talking to me. What you're sharing sounds "
            f"really important. I want you to know that you don't have to go through "
            f"this alone. Please tell a grown-up you trust — like a parent, teacher, "
            f"or school counselor — about what you're feeling right now. "
            f"They care about you and can really help. "
            f"Is there someone you feel safe talking to?"
        )
    else:  # high
        response = (
            f"That sounds like something really important to talk about. "
            f"I think it would be a great idea to chat with a grown-up you trust "
            f"about this — like your mom, dad, or a teacher. They know you really "
            f"well and can help in ways that I can't. Would you like to talk about "
            f"something fun in the meantime?"
        )

    log.warning("safety_block_response_sent",
               session_id=state["session_id"],
               risk_level=risk_level)

    return {
        "response": response,
        "response_type": "safety_redirect",
        "agent_trace": ["blocked_response"],
    }


def postprocess_node(state: ConversationState) -> dict:
    """
    Final node — runs after response is generated.
    Stores the turn in memory, updates metrics, finalizes the trace.
    Non-blocking: failures here don't affect the response.
    """
    start_time = time.perf_counter()

    # Store this turn in vector memory (async, non-blocking)
    try:
        memory_agent = MemoryAgent()
        memory_agent.store_turn(state)
    except Exception as e:
        log.error("postprocess_memory_store_failed", error=str(e))

    # Calculate total end-to-end latency
    latency_ms = (time.perf_counter() - start_time) * 1000

    log.info("turn_complete",
            session_id=state["session_id"],
            turn=state.get("turn_number", 0),
            intent=state.get("intent_result", {}).intent if state.get("intent_result") else "unknown",
            emotion=state.get("emotion_result", {}).primary_emotion if state.get("emotion_result") else "unknown",
            response_type=state.get("response_type", "unknown"),
            agent_trace=state.get("agent_trace", []))

    return {
        "agent_trace": ["postprocess"],
        "total_latency_ms": latency_ms,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ROUTING FUNCTIONS
# Conditional edges that decide which node to go to next
# ─────────────────────────────────────────────────────────────────────────────

def route_after_safety(state: ConversationState) -> Literal["blocked", "generate"]:
    """
    Routing decision after SafetyAgent runs.
    Returns the name of the next node to execute.

    This is LangGraph's "conditional edge" — a function that returns a
    string key, which maps to a node name in the graph.
    """
    safety = state.get("safety_result")

    if not safety:
        # FAIL CLOSED: if the safety agent produced nothing, do not let an
        # unchecked message reach the generator. A scripted reply is the safe default.
        log.error("safety_result_missing_failing_closed", session_id=state.get("session_id"))
        return "blocked"

    if safety.risk_level in ["critical", "high"]:
        log.warning("routing_to_blocked",
                   risk_level=safety.risk_level,
                   flags=safety.flags)
        return "blocked"

    return "generate"


# ─────────────────────────────────────────────────────────────────────────────
# GRAPH CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Assembles all agents into a LangGraph StateGraph.

    THE GRAPH IS THE SYSTEM.
    Once built, calling graph.invoke(initial_state) executes the entire
    multi-agent pipeline and returns the final state.

    CHECKPOINTING:
    We use MemorySaver as the checkpointer. This stores the full state
    after each node execution in memory. In production, use:
    - PostgresSaver for persistent checkpoints (survives restarts)
    - RedisSaver for fast ephemeral checkpoints

    WHAT CHECKPOINTING ENABLES:
    - Replay: re-run a conversation from any checkpoint for debugging
    - Human-in-the-loop: pause execution, wait for human approval, resume
    - Time-travel: roll back to a previous state if something went wrong
    """
    # MemorySaver stores checkpoints in RAM.
    # For production: from langgraph.checkpoint.postgres import PostgresSaver
    checkpointer = MemorySaver()

    # Create the graph with our state schema
    graph = StateGraph(ConversationState)

    # ── ADD NODES ─────────────────────────────────────────────────────────
    graph.add_node("preprocess", preprocess_node)
    graph.add_node("emotion", emotion_node)
    graph.add_node("intent", intent_node)
    graph.add_node("join", join_parallel_node)
    graph.add_node("safety", safety_node)
    graph.add_node("memory", memory_node)
    graph.add_node("generate", response_node)
    graph.add_node("blocked", blocked_response_node)
    graph.add_node("postprocess", postprocess_node)

    # ── ADD EDGES ─────────────────────────────────────────────────────────
    # Linear start
    graph.set_entry_point("preprocess")
    graph.add_edge("preprocess", "emotion")
    graph.add_edge("preprocess", "intent")   # PARALLEL with emotion

    # Join after parallel fan-out
    graph.add_edge("emotion", "join")
    graph.add_edge("intent", "join")

    # Sequential after join
    graph.add_edge("join", "safety")
    graph.add_edge("safety", "memory")

    # Conditional routing based on safety assessment
    graph.add_conditional_edges(
        "memory",                           # After memory runs...
        route_after_safety,                 # ...call this function to decide
        {
            "generate": "generate",         # Safe → generate response
            "blocked": "blocked",           # Unsafe → blocked response
        }
    )

    # Both paths converge at postprocess
    graph.add_edge("generate", "postprocess")
    graph.add_edge("blocked", "postprocess")
    graph.add_edge("postprocess", END)

    # Compile the graph with checkpointing
    return graph.compile(checkpointer=checkpointer)


# ─────────────────────────────────────────────────────────────────────────────
# COMPILED GRAPH SINGLETON
# ─────────────────────────────────────────────────────────────────────────────

_compiled_graph = None

def get_graph():
    """
    Returns the compiled graph singleton.
    Building the graph is cheap, but we do it once to be safe.
    """
    global _compiled_graph
    if _compiled_graph is None:
        log.info("building_agent_graph")
        _compiled_graph = build_graph()
        log.info("agent_graph_ready")
    return _compiled_graph


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def run_conversation(initial_state: ConversationState) -> ConversationState:
    """
    Execute the full multi-agent pipeline for one conversation turn.

    This is the main entry point called by the FastAPI endpoint.

    Args:
        initial_state: The initial ConversationState with user_message set

    Returns:
        The final ConversationState with response and all agent outputs

    THREAD SAFETY:
    LangGraph's compiled graph is thread-safe. Multiple concurrent requests
    can call this function simultaneously. Each invocation has its own state.

    CONFIGURATION:
    The {"configurable": {"thread_id": session_id}} allows LangGraph to
    store checkpoints per session, enabling conversation history recovery.
    """
    graph = get_graph()
    config = {
        "configurable": {
            "thread_id": initial_state["session_id"]
        }
    }

    log.info("graph_invoke_start", session_id=initial_state["session_id"])
    start = time.perf_counter()

    final_state = graph.invoke(initial_state, config=config)

    elapsed = (time.perf_counter() - start) * 1000
    log.info("graph_invoke_complete",
            session_id=initial_state["session_id"],
            total_ms=round(elapsed, 2))

    return final_state
