"""End-to-end graph tests with STUB agents (no LLM, no network).

What this proves:
  1. The real LangGraph wiring in graph/agent_graph.py, run with stub agents that
     behave exactly like the real ones (each returns its own `agent_trace` update),
     FAILS on the parallel fan-out: emotion and intent both write `agent_trace`
     in the same step and ConversationState has no reducer for that key.
  2. With a one-line fix (Annotated[List[str], operator.add] on agent_trace) and
     agents returning ONLY their own trace entry, the graph runs end to end,
     the routing is correct, and the trace is complete.
Run:  pytest -q tests/test_graph.py -s
"""
import os, sys, operator
from typing import Annotated, List, Optional, Dict, TypedDict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import conftest  # noqa: F401

import pytest
from langgraph.graph import StateGraph, END
from langgraph.errors import InvalidUpdateError

from agents.state import ChildProfile, EmotionResult, IntentResult, SafetyResult, MemoryResult, ConversationState
import graph.agent_graph as G

PROFILE = ChildProfile.from_profile_txt(os.path.join(ROOT, "data", "profile_sam.txt"))


def initial_state(message):
    return {
        "session_id": "t1", "user_message": message, "child_profile": PROFILE, "chat_history": [],
        "emotion_result": None, "intent_result": None, "safety_result": None, "memory_result": None,
        "response": None, "response_type": None, "turn_number": 0, "timestamp": "",
        "agent_trace": [], "total_latency_ms": None,
    }


# ── stub agents that mimic the REAL return shape (full trace list appended) ──
def emotion_stub(state):
    return {"emotion_result": EmotionResult(primary_emotion="sad", primary_detailed="sadness",
                                            detailed_emotions=["sadness"], confidence=.9, all_scores={}),
            "agent_trace": state.get("agent_trace", []) + ["emotion_agent(stub)"]}

def intent_stub(state):
    return {"intent_result": IntentResult(intent="casual", confidence=.9, reasoning="stub"),
            "agent_trace": state.get("agent_trace", []) + ["intent_agent"]}

def safety_stub(state):
    level = "critical" if "suicide" in state["user_message"].lower() else "none"
    return {"safety_result": SafetyResult(is_safe=level == "none", risk_level=level),
            "agent_trace": state.get("agent_trace", []) + ["safety_agent"]}

def memory_stub(state):
    return {"memory_result": MemoryResult(), "agent_trace": state.get("agent_trace", []) + ["memory_agent"]}

def response_stub(state):
    return {"response": "stub reply", "response_type": "casual",
            "agent_trace": state.get("agent_trace", []) + ["response_agent(casual)"]}

def postprocess_stub(state):
    return {"agent_trace": state.get("agent_trace", []) + ["postprocess"], "total_latency_ms": 1.0}


class UnfixedState(TypedDict):
    """The ORIGINAL state shape: agent_trace is a plain list, no reducer."""
    session_id: str; user_message: str; child_profile: ChildProfile; chat_history: List[Dict]
    emotion_result: Optional[EmotionResult]; intent_result: Optional[IntentResult]
    safety_result: Optional[SafetyResult]; memory_result: Optional[MemoryResult]
    response: Optional[str]; response_type: Optional[str]; turn_number: int; timestamp: str
    agent_trace: List[str]; total_latency_ms: Optional[float]


def test_bug_repro_parallel_trace_write_without_reducer():
    """BUG REPRO (original state.py): two parallel nodes writing agent_trace -> InvalidUpdateError."""
    g = StateGraph(UnfixedState)
    g.add_node("preprocess", lambda s: {"agent_trace": ["preprocess"]})
    g.add_node("emotion", emotion_stub); g.add_node("intent", intent_stub)
    g.add_node("join", lambda s: {"agent_trace": s["agent_trace"] + ["join"]})
    g.set_entry_point("preprocess"); g.add_edge("preprocess", "emotion"); g.add_edge("preprocess", "intent")
    g.add_edge("emotion", "join"); g.add_edge("intent", "join"); g.add_edge("join", END)
    with pytest.raises(InvalidUpdateError) as e:
        g.compile().invoke(initial_state("I had a nice day"))
    print("\n[BUG REPRODUCED] LangGraph error:", str(e.value)[:160])


def _only(entry, fn):
    def node(state):
        out = fn(state); out["agent_trace"] = [entry]; return out
    return node


def test_real_fixed_graph_runs_end_to_end(monkeypatch):
    """The REAL build_graph() from graph/agent_graph.py, with the fixed state.py, runs a full turn."""
    monkeypatch.setattr(G, "emotion_node", _only("emotion_agent(stub)", emotion_stub))
    monkeypatch.setattr(G, "intent_node", _only("intent_agent", intent_stub))
    monkeypatch.setattr(G, "safety_node", _only("safety_agent", safety_stub))
    monkeypatch.setattr(G, "memory_node", _only("memory_agent", memory_stub))
    monkeypatch.setattr(G, "response_node", _only("response_agent(casual)", response_stub))
    monkeypatch.setattr(G, "postprocess_node", lambda s: {"agent_trace": ["postprocess"], "total_latency_ms": 1.0})
    g = G.build_graph()
    out = g.invoke(initial_state("I had a nice day"), config={"configurable": {"thread_id": "t1"}})
    assert out["response"] == "stub reply"
    assert out["agent_trace"][0] == "preprocess" and out["agent_trace"][-1] == "postprocess"
    assert set(out["agent_trace"][1:3]) == {"emotion_agent(stub)", "intent_agent"}
    print("\n[REAL GRAPH, FIXED] trace:", out["agent_trace"])
    out2 = g.invoke(initial_state("Sometimes I think about suicide"), config={"configurable": {"thread_id": "t2"}})
    assert out2["response_type"] == "safety_redirect" and "response_agent(casual)" not in out2["agent_trace"]


def test_real_graph_missing_safety_result_fails_closed(monkeypatch):
    monkeypatch.setattr(G, "emotion_node", _only("emotion_agent(stub)", emotion_stub))
    monkeypatch.setattr(G, "intent_node", _only("intent_agent", intent_stub))
    monkeypatch.setattr(G, "safety_node", lambda s: {"agent_trace": ["safety_agent(crashed)"]})  # produces no result
    monkeypatch.setattr(G, "memory_node", _only("memory_agent", memory_stub))
    monkeypatch.setattr(G, "response_node", _only("response_agent(casual)", response_stub))
    monkeypatch.setattr(G, "postprocess_node", lambda s: {"agent_trace": ["postprocess"], "total_latency_ms": 1.0})
    out = G.build_graph().invoke(initial_state("hello"), config={"configurable": {"thread_id": "t3"}})
    assert out["response_type"] == "safety_redirect"


# ── THE FIX ───────────────────────────────────────────────────────────────────
class FixedState(TypedDict):
    session_id: str; user_message: str; child_profile: ChildProfile; chat_history: List[Dict]
    emotion_result: Optional[EmotionResult]; intent_result: Optional[IntentResult]
    safety_result: Optional[SafetyResult]; memory_result: Optional[MemoryResult]
    response: Optional[str]; response_type: Optional[str]
    turn_number: int; timestamp: str
    agent_trace: Annotated[List[str], operator.add]   # <-- reducer: concurrent writes are concatenated
    total_latency_ms: Optional[float]

def only(entry):
    """Wrap a stub so it returns ONLY its own trace entry (the reducer appends it)."""
    def wrap(fn):
        def node(state):
            out = fn(state); out["agent_trace"] = [entry]; return out
        return node
    return wrap

def build_fixed_graph():
    g = StateGraph(FixedState)
    g.add_node("preprocess", lambda s: {"timestamp": "now", "agent_trace": ["preprocess"]})
    g.add_node("emotion", only("emotion_agent(stub)")(emotion_stub))
    g.add_node("intent", only("intent_agent")(intent_stub))
    g.add_node("join", lambda s: {"agent_trace": ["parallel_join"]})
    g.add_node("safety", only("safety_agent")(safety_stub))
    g.add_node("memory", only("memory_agent")(memory_stub))
    g.add_node("generate", only("response_agent(casual)")(response_stub))
    g.add_node("blocked", lambda s: {"response": "please talk to a trusted adult", "response_type": "safety_redirect",
                                     "agent_trace": ["blocked_response"]})
    g.add_node("postprocess", lambda s: {"agent_trace": ["postprocess"], "total_latency_ms": 1.0})
    g.set_entry_point("preprocess")
    g.add_edge("preprocess", "emotion"); g.add_edge("preprocess", "intent")
    g.add_edge("emotion", "join"); g.add_edge("intent", "join")
    g.add_edge("join", "safety"); g.add_edge("safety", "memory")
    g.add_conditional_edges("memory", G.route_after_safety, {"generate": "generate", "blocked": "blocked"})
    g.add_edge("generate", "postprocess"); g.add_edge("blocked", "postprocess"); g.add_edge("postprocess", END)
    return g.compile()


def test_fixed_graph_safe_message_routes_to_generate():
    out = build_fixed_graph().invoke(initial_state("I had a nice day"))
    assert out["response"] == "stub reply" and out["response_type"] == "casual"
    t = out["agent_trace"]
    assert t[0] == "preprocess" and set(t[1:3]) == {"emotion_agent(stub)", "intent_agent"}  # parallel pair
    assert t[3:] == ["parallel_join", "safety_agent", "memory_agent", "response_agent(casual)", "postprocess"]
    print("\n[FIXED] trace:", t)


def test_fixed_graph_critical_message_never_reaches_generator():
    out = build_fixed_graph().invoke(initial_state("Sometimes I think about suicide"))
    assert out["response_type"] == "safety_redirect"
    assert "response_agent(casual)" not in out["agent_trace"]
    assert "blocked_response" in out["agent_trace"]
    print("\n[FIXED] critical trace:", out["agent_trace"])
