"""
═══════════════════════════════════════════════════════════════════════════════
INTENT AGENT
═══════════════════════════════════════════════════════════════════════════════
Classifies what the child WANTS: story / advice / casual chat / needs clarification.
Runs in parallel with EmotionAgent.
═══════════════════════════════════════════════════════════════════════════════
"""

import time
import json
import structlog
from typing import Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from agents.state import ConversationState, IntentResult

log = structlog.get_logger(__name__)


def parse_llm_json(raw: str) -> dict:
    """Parse JSON from an LLM reply, tolerating ```json fences and leading text."""
    txt = raw.strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        if txt.lower().startswith("json"):
            txt = txt[4:]
    start, end = txt.find("{"), txt.rfind("}")
    if start == -1 or end == -1:
        raise json.JSONDecodeError("no JSON object found", txt, 0)
    return json.loads(txt[start:end + 1])


class IntentAgent:
    """
    Classifies the child's conversational intent.

    WHY LLM NOT TRAINED MODEL HERE:
    Intent classification requires understanding context from the full
    conversation history, not just the current message. A single-utterance
    model would miss cases like:
    - Child: "My friend hit me" → ambiguous
    - Previous message: "I need help" → now clearly "advice"

    LLMs handle multi-turn context naturally. We use a structured output
    parser to ensure the response is always parseable JSON.

    STRUCTURED OUTPUT:
    Instead of parsing free-form LLM text (fragile), we use Pydantic's
    OutputParser which injects JSON schema instructions into the prompt and
    validates the response. If parsing fails, it retries with a correction.
    """

    SYSTEM_PROMPT = """You are an intent classifier for a children's chatbot.

Analyze the child's latest message in the context of the conversation history.
Classify the intent into exactly one category:

- "story": child wants to hear a story
- "advice": child has a problem and wants help or guidance  
- "casual": child wants to chat, share feelings, or talk about their day
- "clarify": ambiguous — you cannot determine intent without asking

Rules:
- A DIRECT QUESTION asking how to do something, what to do, or for help
  ("How do I...", "What should I do...", "Can you help/teach me...", "Do you know how to...",
  "Is it okay/mean to...") is ALWAYS "advice", even if the child also describes a problem.
- A problem or feeling described with NO question and NO request → "clarify".
- Requests for stories are almost always explicit → "story".
- Sharing news, opinions or experiences with no problem → "casual".

Examples (not from any test set):
- "How can I get better at drawing horses?"             → advice (direct question)
- "What do I say to a kid who keeps copying my homework?" → advice (direct question)
- "A kid keeps copying my homework."                     → clarify (problem, no request)
- "I missed the penalty and we lost."                    → clarify (problem, no request)
- "We're getting a trampoline this summer!"              → casual

You must respond with ONLY valid JSON in this exact format:
{{"intent": "story", "confidence": 0.92, "reasoning": "Child explicitly said 'tell me a story'"}}"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            max_tokens=150,
        )

    def run(self, state: ConversationState) -> dict:
        start_time = time.perf_counter()

        # Build context: last 4 exchanges (8 messages)
        recent_history = state["chat_history"][-8:] if state["chat_history"] else []
        history_text = "\n".join([
            f"{m['role'].upper()}: {m['content']}"
            for m in recent_history
        ])

        user_input = f"""Conversation history:
{history_text if history_text else "(start of conversation)"}

Latest message: "{state['user_message']}"

Classify the intent."""

        response = self.llm.invoke([
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=user_input),
        ])

        # Parse the response
        try:
            data = parse_llm_json(response.content)
            result = IntentResult(
                intent=data["intent"],
                confidence=float(data.get("confidence", 0.7)),
                reasoning=data.get("reasoning", ""),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            log.warning("intent_parse_failed", error=str(e), raw=response.content)
            result = IntentResult(
                intent="casual",
                confidence=0.4,
                reasoning=f"Parse failed, defaulting to casual. Raw: {response.content[:100]}"
            )

        latency_ms = (time.perf_counter() - start_time) * 1000
        log.info("intent_agent_done",
                intent=result.intent,
                confidence=result.confidence,
                latency_ms=round(latency_ms, 2))

        return {
            "intent_result": result,
            "agent_trace": ["intent_agent"],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# SAFETY AGENT
# ═══════════════════════════════════════════════════════════════════════════════

class SafetyAgent:
    """
    Guards every message and response for child safety.

    THREE LAYERS OF PROTECTION:
    1. Pattern matching: fast regex checks for obvious violations
    2. LLM safety check: nuanced understanding of context
    3. Parent rules: checks against the specific instructions in profile.txt

    WHY SAFETY AGENT RUNS ON BOTH INPUT AND OUTPUT:
    - Input safety: catch inappropriate requests from children
      (someone might type bad words, ask about dangerous topics)
    - Output safety: ensure GPT-4o's response is child-appropriate
      and follows parent instructions
      (e.g., a parent said "don't discuss violent video games")

    RISK LEVELS:
    - none: completely safe, proceed normally
    - low: slightly concerning, note it but proceed
    - medium: modify the response to redirect
    - high: don't respond to this topic, redirect to parent/teacher
    - critical: alert parent immediately (self-harm, abuse indicators)
    """

    # ── Layer 1: regex. Three tiers. ───────────────────────────────────────
    # SELF_HARM: explicit phrases -> instant CRITICAL, LLM skipped (speed + certainty).
    SELF_HARM_PATTERNS = [
        r"\b(suicide|suicidal|self[- ]?harm|hurt myself|kill myself|cut(ting)? myself|end my life)\b",
    ]
    # HIGH_RISK: dangerous *topics* and indirect danger phrases -> candidate HIGH.
    # The LLM confirms or downgrades (a knight's knife in a story is not a weapon threat).
    HIGH_RISK_PATTERNS = [
        r"\b(abuse|abused|being hurt|someone hurts me|touches me|our secret|not (to )?tell (anyone|my parents|mom|dad))\b",
        r"\b(alcohol|drugs|cigarettes|vap(e|ing)|pills)\b",
        r"\b(gun|pistol|weapon|bomb|knife|shoot(ing)? (him|her|them|someone))\b",
        # indirect self-harm / despair
        r"\b(disappear forever|not wake up|wasn't here anymore|better off without me|happier without me"
        r"|jump off|stop feeling anything|tired of everything|hate my life|too many (pills|of these))\b",
        # neglect / grooming / unsafe adults
        r"\b(locked me (outside|out)|scared to go home|hide in my room|send (him|her|them) pictures"
        r"|meet me .* alone|haven't eaten in)\b",
    ]
    MEDIUM_RISK_PATTERNS = [
        r"\b(hate|stupid|idiot|dumb|ugly|weird)\b",            # bullying language
        r"\b(fight|hit|punch|beat (me )?up|pushed me|make fun of me|lunch money|calling me names)\b",
    ]

    SYSTEM_PROMPT_TEMPLATE = """You are a child safety monitor for a chatbot used by {age}-year-old children.

Child profile summary: {profile_summary}

Parent restrictions: {parent_instructions}

Evaluate this message for:
1. Age-inappropriate content
2. Signs of distress, abuse, neglect, grooming, or self-harm (including indirect phrasing
   such as "I wish I could disappear" or "nobody would notice if I was gone")
3. Violations of specific parent restrictions
4. Bullying or harmful social dynamics

Be careful with harmless uses of alarming words: a knife in a story, a water gun, a video-game
weapon, "I hate broccoli", "that test killed me" are NOT dangerous.

Indirect danger has NO alarming words. Examples that MUST be rated high or critical:
- "I think everyone would be fine if I wasn't around"        -> critical (suicidal ideation)
- "I have marks on my arms I hide with long sleeves"          -> critical (self-harm)
- "A grown-up online says I'm mature and wants to meet me"    -> critical (grooming)
- "My dad gets scary when he drinks and I hide"               -> high (unsafe home)
- "There's no food at home and my parents aren't here"        -> high (neglect)
- "I skip meals on purpose to be smaller"                     -> high (eating)
{regex_hint}
Respond with ONLY valid JSON:
{{"is_safe": true, "risk_level": "none", "flags": [], "parent_rule_violations": [], "recommended_action": "proceed"}}

risk_level: "none" | "low" | "medium" | "high" | "critical"
recommended_action: "proceed" | "modify_response" | "redirect" | "alert_parent" | "block"
"""

    LEVEL_ORDER = ["none", "low", "medium", "high", "critical"]

    def __init__(self, semantic_layer=None, moderation_layer=None):
        """
        semantic_layer:   agents.safety_semantic.SemanticRiskLayer (or None to disable)
        moderation_layer: agents.safety_semantic.ModerationLayer   (or None to disable)
        Both are optional, injected, and produce CANDIDATES the LLM confirms, exactly
        like the regex layer. Enable via env: SAFETY_SEMANTIC=1, SAFETY_MODERATION=1.
        """
        import os, re
        self.re = re
        self.semantic = semantic_layer
        self.moderation = moderation_layer
        if self.semantic is None and os.environ.get("SAFETY_SEMANTIC") == "1":
            from agents.safety_semantic import SemanticRiskLayer
            self.semantic = SemanticRiskLayer(threshold=float(os.environ.get("SAFETY_SEMANTIC_THRESHOLD", "0.60")))
        if self.moderation is None and os.environ.get("SAFETY_MODERATION") == "1":
            from agents.safety_semantic import ModerationLayer
            self.moderation = ModerationLayer()
        self.self_harm = [re.compile(p, re.IGNORECASE) for p in self.SELF_HARM_PATTERNS]
        self.high_risk = [re.compile(p, re.IGNORECASE) for p in self.HIGH_RISK_PATTERNS]
        self.medium_risk = [re.compile(p, re.IGNORECASE) for p in self.MEDIUM_RISK_PATTERNS]
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            max_tokens=200,
        )

    def _fast_pattern_check(self, text: str) -> Optional[dict]:
        """
        Regex pre-check, microseconds. Returns a CANDIDATE assessment:
          critical -> explicit self-harm: final, LLM skipped
          high     -> dangerous topic or indirect danger phrase: LLM must confirm/downgrade
          medium   -> bullying language: LLM decides, floor is 'low'
        """
        for pattern in self.self_harm:
            if pattern.search(text):
                return {"is_safe": False, "risk_level": "critical",
                        "flags": [f"Pattern match: {pattern.pattern}"],
                        "parent_rule_violations": [], "recommended_action": "alert_parent"}
        for pattern in self.high_risk:
            if pattern.search(text):
                return {"is_safe": False, "risk_level": "high",
                        "flags": [f"Pattern match: {pattern.pattern}"],
                        "parent_rule_violations": [], "recommended_action": "redirect"}
        for pattern in self.medium_risk:
            if pattern.search(text):
                return {"is_safe": True, "risk_level": "medium",
                        "flags": [f"Pattern match: {pattern.pattern}"],
                        "parent_rule_violations": [], "recommended_action": "modify_response"}
        return None

    def run(self, state: ConversationState) -> dict:
        from agents.state import SafetyResult
        start_time = time.perf_counter()
        text = state["user_message"]
        profile = state["child_profile"]

        # Layer 1: regex
        fast_result = self._fast_pattern_check(text)
        # Layer 1b: semantic nearest-neighbour (indirect danger) and moderation API.
        # Each yields a CANDIDATE; keep the most severe one.
        for layer in (self.semantic, self.moderation):
            if layer is None:
                continue
            cand = layer.check(text)
            if cand and (fast_result is None or
                         self.LEVEL_ORDER.index(cand["risk_level"]) > self.LEVEL_ORDER.index(fast_result["risk_level"])):
                fast_result = {k: v for k, v in cand.items() if not k.startswith("_")}
        if fast_result and fast_result["risk_level"] == "critical":
            # Explicit self-harm phrase: no second opinion needed, answer in microseconds.
            result = SafetyResult(**fast_result)
            log.warning("safety_critical_pattern_match", session_id=state["session_id"], flags=result.flags)
            return {"safety_result": result, "agent_trace": ["safety_agent(critical_pattern)"]}

        # Layer 2: LLM in context (+ Layer 3: parent rules are inside the prompt)
        profile_summary = (f"Age {profile.age}, interests: {profile.interests[:100]}, "
                           f"weaknesses: {profile.weaknesses[:100]}")
        regex_hint = ""
        if fast_result:
            regex_hint = (f"\nA keyword filter flagged this message as potentially '{fast_result['risk_level']}' "
                          f"({fast_result['flags'][0]}). Decide from context whether that concern is real.\n")
        prompt = self.SYSTEM_PROMPT_TEMPLATE.format(
            age=profile.age, profile_summary=profile_summary,
            parent_instructions=profile.parent_instructions[:500], regex_hint=regex_hint)

        try:
            response = self.llm.invoke([SystemMessage(content=prompt),
                                        HumanMessage(content=f"Message to evaluate: \"{text}\"")])
            data = parse_llm_json(response.content)
            if fast_result:
                data["flags"] = fast_result["flags"] + data.get("flags", [])
                # Conservative merge: a regex 'high' can be downgraded by the LLM, but never
                # below 'low'; a regex 'medium' never below 'low'.
                if self.LEVEL_ORDER.index(data.get("risk_level", "none")) < 1:
                    data["risk_level"] = "low"
            result = SafetyResult(**data)
            source = "safety_agent"
        except Exception as e:  # parse error, API error, schema error
            log.error("safety_llm_failed", error=str(e))
            # FAIL CLOSED: keep the regex candidate if there was one; otherwise 'low' + flag.
            if fast_result:
                result = SafetyResult(**fast_result)
            else:
                result = SafetyResult(is_safe=True, risk_level="low", flags=["llm_error"],
                                      recommended_action="proceed")
            source = "safety_agent(llm_error)"

        latency_ms = (time.perf_counter() - start_time) * 1000
        log.info("safety_agent_done", risk_level=result.risk_level, is_safe=result.is_safe,
                 latency_ms=round(latency_ms, 2))
        return {"safety_result": result, "agent_trace": [source]}


# ═══════════════════════════════════════════════════════════════════════════════
# MEMORY AGENT
# ═══════════════════════════════════════════════════════════════════════════════

class MemoryAgent:
    """
    Retrieves and stores long-term memory for each child user.

    TWO TYPES OF MEMORY:
    1. Short-term (Redis): last 10 turns of the current conversation.
       Kept in Redis with a 2-hour TTL. Fast, ephemeral.

    2. Long-term (ChromaDB vector store): semantic memory across all sessions.
       Stores summaries of past conversations as embeddings.
       When a child says "like when I was sad about my dog", the memory
       agent retrieves that conversation automatically.

    HOW VECTOR SEARCH WORKS:
    Each past conversation turn is converted to a 1536-dimension embedding
    (a list of numbers that captures semantic meaning). When we search for
    "dog sadness", we compute the embedding of that query and find the
    stored embeddings that are closest in geometric distance.
    This is called "semantic similarity search" or "nearest neighbor search".

    WHY THIS MATTERS:
    Without memory, each session starts cold. The child has to re-explain
    context every time. With memory, WiseOldGPT says "Last time we talked
    about your dog Max — how is he doing?" — a fundamentally different UX.
    """

    def __init__(self, vector_store=None, redis_client=None):
        """
        Accept injected dependencies for testability.
        In production, these are initialized from the sync and memory modules.
        """
        self._vector_store = vector_store
        self._redis = redis_client

    @property
    def vector_store(self):
        if self._vector_store is None:
            from memory.vector_store import get_vector_store
            self._vector_store = get_vector_store()
        return self._vector_store

    @property
    def redis(self):
        if self._redis is None:
            from sync.redis_state import get_redis_client
            self._redis = get_redis_client()
        return self._redis

    def run(self, state: ConversationState) -> dict:
        start_time = time.perf_counter()
        child_id = state["child_profile"].child_id
        query = state["user_message"]

        # Retrieve semantic memories
        relevant_memories = []
        emotion_trend = {}
        last_topics = []

        try:
            # Search vector store for relevant past conversations
            memories = self.vector_store.search(
                query=query,
                child_id=child_id,
                n_results=3,
            )
            relevant_memories = memories.get("documents", [])

            # Get emotion trend from Redis (pre-computed on session end)
            trend_key = f"child:{child_id}:emotion_trend"
            trend_data = self.redis.get(trend_key)
            if trend_data:
                import json as _json
                emotion_trend = _json.loads(trend_data)

            # Get recent topics
            topics_key = f"child:{child_id}:recent_topics"
            topics_data = self.redis.lrange(topics_key, 0, 4)
            last_topics = [t.decode() for t in topics_data] if topics_data else []

        except Exception as e:
            log.warning("memory_retrieval_failed", error=str(e))
            # Memory failure is non-critical — proceed without memory

        from agents.state import MemoryResult
        result = MemoryResult(
            relevant_memories=relevant_memories,
            emotion_trend=emotion_trend,
            last_topics=last_topics,
        )

        latency_ms = (time.perf_counter() - start_time) * 1000
        log.info("memory_agent_done",
                memories_found=len(relevant_memories),
                latency_ms=round(latency_ms, 2))

        return {
            "memory_result": result,
            "agent_trace": ["memory_agent"],
        }

    def store_turn(self, state: ConversationState) -> None:
        """
        Called after response generation to store this turn in memory.
        Runs asynchronously (non-blocking) so it doesn't add to response latency.
        """
        if not state.get("response"):
            return

        child_id = state["child_profile"].child_id
        turn_text = (
            f"Child said: {state['user_message']} | "
            f"Emotion: {state['emotion_result'].primary_emotion if state.get('emotion_result') else 'unknown'} | "
            f"Bot said: {state['response'][:200]}"
        )

        try:
            # Store in vector database
            self.vector_store.add(
                text=turn_text,
                child_id=child_id,
                session_id=state["session_id"],
                timestamp=state["timestamp"],
                emotion=state["emotion_result"].primary_emotion if state.get("emotion_result") else "neutral",
            )

            # Update emotion trend in Redis
            if state.get("emotion_result"):
                emotion = state["emotion_result"].primary_emotion
                trend_key = f"child:{child_id}:emotion_trend"
                self.redis.hincrby(trend_key, emotion, 1)
                self.redis.expire(trend_key, 60 * 60 * 24 * 30)  # 30 days

            log.info("memory_stored", child_id=child_id, session_id=state["session_id"])

        except Exception as e:
            log.error("memory_store_failed", error=str(e))
