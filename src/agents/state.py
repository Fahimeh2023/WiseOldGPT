"""
═══════════════════════════════════════════════════════════════════════════════
AGENT STATE — The Shared Contract Between All Agents
═══════════════════════════════════════════════════════════════════════════════

WHY THIS FILE EXISTS:
  In a multi-agent system, agents need to communicate. Instead of passing
  arbitrary dictionaries (which break at runtime), we define a strict schema
  using Python's TypedDict. Every agent reads from and writes to this schema.

  Think of it like a database row that flows through the system:
  each agent reads some fields, adds or updates others, then passes the
  updated state to the next agent.

PYDANTIC VS TypedDict:
  We use TypedDict for LangGraph state (required by the library) and
  Pydantic for API request/response models (better validation for HTTP).
  Both enforce types at runtime — Pydantic is stricter and generates
  OpenAPI schema automatically.

LANGGRAPH STATE MACHINE CONCEPT:
  LangGraph uses a directed graph where:
  - Nodes = agent functions that transform state
  - Edges = routing decisions (conditional or fixed)
  - State = the shared TypedDict that flows through nodes

  The graph looks like:
  input → emotion_agent → intent_agent → [safety_agent, memory_agent]
       → response_agent → output

  The clever part: emotion_agent and intent_agent can run in PARALLEL
  because neither depends on the other's output. This is called "fan-out".
═══════════════════════════════════════════════════════════════════════════════
"""

import operator
from typing import TypedDict, List, Optional, Dict, Literal, Annotated
from pydantic import BaseModel, Field
from datetime import datetime, timezone


# ─────────────────────────────────────────────────────────────────────────────
# CHILD PROFILE (loaded from profile.txt)
# ─────────────────────────────────────────────────────────────────────────────

class ChildProfile(BaseModel):
    """
    Represents the child user's profile.
    Loaded once at startup from profile.txt.
    Passed to all agents via conversation state.
    """
    child_id: str = Field(description="Unique identifier for this child")
    first_name: str
    last_name: str
    nickname: str
    age: int = Field(ge=5, le=17, description="Must be school-age")
    gender: str
    personality_traits: str = Field(description="Free-text from parents")
    interests: str = Field(description="Hobbies and interests")
    favorite_things: str = Field(description="Colors, objects, activities")
    strengths: str = Field(description="What the child does well")
    weaknesses: str = Field(description="Areas needing support/sensitivity")
    parent_instructions: str = Field(description="Full parent instruction text")

    @classmethod
    def from_profile_txt(cls, path: str) -> "ChildProfile":
        """
        Parse the original profile.txt format.
        The file has: name, lastName, nickname, age, gender, instructions
        """
        with open(path, "r") as f:
            lines = [line.strip() for line in f.readlines()]

        # Parse the structured instruction text
        instruction_text = "\n".join(lines[5:]) if len(lines) > 5 else ""

        # Extract structured fields from the instruction text
        # (In production this would use a more robust parser)
        import re
        traits = re.search(r"Personality Traits:(.*?)(?:Interests|$)", instruction_text, re.DOTALL)
        interests = re.search(r"Interests and Hobbies:(.*?)(?:Favorite|$)", instruction_text, re.DOTALL)
        favorites = re.search(r"Favorite Things:(.*?)(?:Strengths|$)", instruction_text, re.DOTALL)
        strengths = re.search(r"Strengths:(.*?)(?:Weaknesses|$)", instruction_text, re.DOTALL)
        weaknesses = re.search(r"Weaknesses:(.*?)$", instruction_text, re.DOTALL)

        return cls(
            child_id=f"{lines[0].lower()}_{lines[3]}",
            first_name=lines[0],
            last_name=lines[1],
            nickname=lines[2],
            age=int(lines[3]),
            gender=lines[4],
            personality_traits=traits.group(1).strip() if traits else "",
            interests=interests.group(1).strip() if interests else "",
            favorite_things=favorites.group(1).strip() if favorites else "",
            strengths=strengths.group(1).strip() if strengths else "",
            weaknesses=weaknesses.group(1).strip() if weaknesses else "",
            parent_instructions=instruction_text,
        )


# ─────────────────────────────────────────────────────────────────────────────
# EMOTION ANALYSIS RESULT
# ─────────────────────────────────────────────────────────────────────────────

class EmotionResult(BaseModel):
    """Output from the EmotionAgent."""
    primary_emotion: Literal[
        "excited", "angry", "happy", "sad",
        "disappointed", "surprised", "neutral"
    ]
    primary_detailed: str = Field(description="GoEmotion 28-class label")
    detailed_emotions: List[str] = Field(description="All detected emotions")
    confidence: float = Field(ge=0.0, le=1.0)
    all_scores: Dict[str, float] = Field(description="Scores for all 28 labels")


# ─────────────────────────────────────────────────────────────────────────────
# INTENT CLASSIFICATION RESULT
# ─────────────────────────────────────────────────────────────────────────────

class IntentResult(BaseModel):
    """Output from the IntentAgent."""
    intent: Literal["story", "advice", "casual", "clarify"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(description="Brief explanation of intent decision")


# ─────────────────────────────────────────────────────────────────────────────
# SAFETY CHECK RESULT
# ─────────────────────────────────────────────────────────────────────────────

class SafetyResult(BaseModel):
    """Output from the SafetyAgent."""
    is_safe: bool
    risk_level: Literal["none", "low", "medium", "high", "critical"]
    flags: List[str] = Field(default_factory=list, description="What triggered safety check")
    parent_rule_violations: List[str] = Field(default_factory=list)
    recommended_action: Literal[
        "proceed", "modify_response", "redirect", "alert_parent", "block"
    ] = "proceed"


# ─────────────────────────────────────────────────────────────────────────────
# MEMORY RETRIEVAL RESULT
# ─────────────────────────────────────────────────────────────────────────────

class MemoryResult(BaseModel):
    """Output from the MemoryAgent."""
    relevant_memories: List[str] = Field(
        default_factory=list,
        description="Past conversation snippets relevant to current message"
    )
    emotion_trend: Dict[str, int] = Field(
        default_factory=dict,
        description="Emotion frequency in past 7 sessions"
    )
    last_topics: List[str] = Field(
        default_factory=list,
        description="Topics discussed in recent sessions"
    )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CONVERSATION STATE
# This is the TypedDict that flows through the LangGraph
# ─────────────────────────────────────────────────────────────────────────────

class ConversationState(TypedDict):
    """
    The single source of truth for one conversation turn.

    HOW LANGGRAPH USES THIS:
    LangGraph passes this dict between agent nodes. Each node receives the
    current state, does its work, and returns a PARTIAL update — only the
    fields it changed. LangGraph merges the update into the existing state.

    This means:
    - EmotionAgent returns {"emotion_result": EmotionResult(...)}
    - IntentAgent returns {"intent_result": IntentResult(...)}
    - Both can run in parallel and their results are merged automatically

    TYPE ANNOTATIONS:
    TypedDict requires Optional[] for fields that might not be set yet
    at the time an early agent reads the state.
    """
    # Input
    session_id: str
    user_message: str
    child_profile: ChildProfile
    chat_history: List[Dict]          # OpenAI message format [{role, content}]

    # Agent outputs (populated as agents run)
    emotion_result: Optional[EmotionResult]
    intent_result: Optional[IntentResult]
    safety_result: Optional[SafetyResult]
    memory_result: Optional[MemoryResult]

    # Response generation
    response: Optional[str]           # Final response text
    response_type: Optional[str]      # Which handler generated it

    # Metadata
    turn_number: int
    timestamp: str
    # Emotion and intent run in PARALLEL and both append to this list. Without a
    # reducer LangGraph raises InvalidUpdateError ("Can receive only one value per
    # step"). operator.add tells LangGraph to concatenate concurrent updates.
    # Every node therefore returns ONLY its own entry, e.g. ["emotion_agent(model)"].
    agent_trace: Annotated[List[str], operator.add]
    total_latency_ms: Optional[float]


# ─────────────────────────────────────────────────────────────────────────────
# API REQUEST / RESPONSE MODELS (Pydantic, for FastAPI)
# ─────────────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """HTTP request body for POST /chat"""
    session_id: str
    message: str
    child_id: str = Field(description="Used to load the correct profile")

    def to_initial_state(self, profile: ChildProfile, history: List[Dict]) -> ConversationState:
        """Convert API request to initial LangGraph state."""
        return ConversationState(
            session_id=self.session_id,
            user_message=self.message,
            child_profile=profile,
            chat_history=history,
            emotion_result=None,
            intent_result=None,
            safety_result=None,
            memory_result=None,
            response=None,
            response_type=None,
            turn_number=len(history) // 2,
            timestamp=datetime.now(timezone.utc).isoformat(),
            agent_trace=[],
            total_latency_ms=None,
        )


class ChatResponse(BaseModel):
    """HTTP response body for POST /chat"""
    session_id: str
    response: str
    emotion: str
    intent: str
    confidence: float
    safety_level: str
    turn_number: int
    latency_ms: float


class EmotionTrendResponse(BaseModel):
    """HTTP response for GET /dashboard/{child_id}/emotions"""
    child_id: str
    period_days: int
    emotion_counts: Dict[str, int]
    dominant_emotion: str
    sessions_analyzed: int
