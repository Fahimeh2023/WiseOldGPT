"""
═══════════════════════════════════════════════════════════════════════════════
RESPONSE AGENT — Synthesis and Generation
═══════════════════════════════════════════════════════════════════════════════

PURPOSE:
  The Response Agent is the final node in the graph. It receives the
  SYNTHESIZED state (all other agents have already run) and generates
  the actual reply to the child.

WHAT IS DIFFERENT FROM ORIGINAL WiseOldGPT:
  Original: One big system prompt, no context awareness, static handlers
  New:
  - Dynamic system prompt built from ALL agent outputs (emotion, intent, memory)
  - Handler selection is DECIDED by the intent agent, not hardcoded if/else
  - Memory context injected so the bot can reference past conversations
  - Safety-aware: SafetyResult modifies how the response is generated
  - Streaming support: response is generated token-by-token for real-time UX

STREAMING:
  Instead of waiting 3-5 seconds for the full response, we stream tokens
  as they are generated. The Gradio/React UI displays them as they arrive.
  This is exactly how Claude and ChatGPT work in production.

GPT-4O VS GPT-4:
  The original WiseOldGPT used gpt-4 (old, expensive, slow).
  We use gpt-4o (faster, 50% cheaper, better at following instructions).
═══════════════════════════════════════════════════════════════════════════════
"""

import time
import json
import structlog
from typing import Generator, Optional
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from agents.state import ConversationState

log = structlog.get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT BUILDERS — separate functions for each intent type
# ─────────────────────────────────────────────────────────────────────────────

def build_base_system_prompt(state: ConversationState) -> str:
    """
    The core identity prompt — shared across all intent types.
    Replaces the hardcoded WiseOldGPT system message with a dynamically
    generated one that incorporates all agent outputs.
    """
    profile = state["child_profile"]
    emotion = state.get("emotion_result")
    memory = state.get("memory_result")

    # Format memory context
    memory_section = ""
    if memory and memory.relevant_memories:
        memories_text = "\n  - ".join(memory.relevant_memories[:2])
        memory_section = f"""
Previous relevant conversations:
  - {memories_text}
(Use this context naturally in your response without explicitly referencing "memory" or "database")"""

    # Format emotion trend
    trend_section = ""
    if memory and memory.emotion_trend:
        dominant = max(memory.emotion_trend, key=memory.emotion_trend.get)
        trend_section = f"\nThe child has been feeling {dominant} frequently lately."

    return f"""You are WiseOldGPT, a wise and friendly chatbot for school-age children.
You speak like a combination of a caring grandparent and a clever friend.

CHILD PROFILE:
- Name: {profile.first_name} (nickname: {profile.nickname})  
- Age: {profile.age} years old
- Gender: {profile.gender}
- Interests: {profile.interests}
- Personality: {profile.personality_traits}
- Strengths: {profile.strengths}
- Things to be sensitive about: {profile.weaknesses}

PARENT INSTRUCTIONS (highest priority — override everything else):
{profile.parent_instructions}

CURRENT EMOTIONAL STATE: {emotion.primary_emotion if emotion else "unknown"} 
(confidence: {emotion.confidence:.0%} | detailed: {', '.join(emotion.detailed_emotions[:3]) if emotion else 'N/A'})
{trend_section}

LANGUAGE RULES:
- Use vocabulary appropriate for a {profile.age}-year-old
- Be warm, encouraging, and patient
- Use humor when appropriate but never at the child's expense
- Keep paragraphs short (2-3 sentences max)
- Never be condescending or overly formal
- Don't reference the parent instructions directly
- Don't say "based on what your parents told me"
{memory_section}"""


def build_story_supplement(state: ConversationState) -> str:
    """Supplement for story generation."""
    profile = state["child_profile"]
    emotion = state.get("emotion_result")
    current_emotion = emotion.primary_emotion if emotion else "neutral"

    story_mood = "fun and adventurous"
    if current_emotion in ["sad", "disappointed"]:
        story_mood = "uplifting and comforting"
    elif current_emotion in ["angry"]:
        story_mood = "funny and silly"
    elif current_emotion in ["scared", "surprised"]:
        story_mood = "brave and reassuring"

    return f"""
The child wants to hear a story. Create a {story_mood} original story.

STORY GUIDELINES:
- The protagonist should subtly resemble {profile.first_name} (same interests, struggles)
  but DON'T use the same name or directly say "this character is like you"
- Incorporate their interests ({profile.interests}) naturally into the setting or plot
- Length: about 300-400 words (engaging but not too long for a child)
- Include a gentle moral lesson but don't make it preachy
- End on an uplifting note
- DO NOT say "Once upon a time" — find a more original opening"""


def build_advice_supplement(state: ConversationState) -> str:
    """Supplement for advice/guidance responses."""
    profile = state["child_profile"]

    return f"""
The child is seeking advice or guidance.

ADVICE GUIDELINES:
- Ask clarifying questions if you don't fully understand the problem
- Guide them toward their OWN solution — don't just give the answer
- For homework help: give hints, not solutions. Ask "What do you think happens next?"
- For social problems: validate feelings first, then gently explore options
- For personal challenges: connect to their strengths ({profile.strengths})
- If the child mentions something concerning (bullying, feeling unsafe), encourage
  them to talk to a trusted adult (parent, teacher, school counselor)
- Be patient — a {profile.age}-year-old may need the same concept explained differently"""


def build_casual_supplement(state: ConversationState) -> str:
    """Supplement for casual conversation."""
    return """
The child wants to have a casual conversation.

CASUAL CHAT GUIDELINES:
- Be genuinely curious about their day and feelings
- Share appropriate "thoughts" as if you're listening attentively
- Don't pivot to advice unless they clearly ask for it
- Ask one good follow-up question to keep the conversation flowing
- Match their energy level — if they're excited, be enthusiastic too
- If they're down, be gentle and empathetic before trying to cheer them up"""


def build_clarify_supplement(state: ConversationState) -> str:
    """Supplement when intent is unclear."""
    return """
The child's intent is unclear — you don't know if they want advice, a story, or just to chat.

CLARIFICATION GUIDELINES:
- Continue the conversation naturally without directly asking "do you want advice?"
- Gently explore what they're feeling and thinking
- Let their intent reveal itself through 1-2 more exchanges
- Don't rush to give advice if they might just want to vent
- A single empathetic question works better than multiple questions at once"""


SUPPLEMENT_BUILDERS = {
    "story": build_story_supplement,
    "advice": build_advice_supplement,
    "casual": build_casual_supplement,
    "clarify": build_clarify_supplement,
}


# ─────────────────────────────────────────────────────────────────────────────
# RESPONSE AGENT
# ─────────────────────────────────────────────────────────────────────────────

class ResponseAgent:
    """
    Generates the final response to the child.
    This is the most computationally expensive agent.
    """

    def __init__(self, streaming: bool = False):
        self.streaming = streaming
        self.llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0.85,     # Slightly creative for stories/casual
            max_tokens=600,       # Enough for a good story but not overwhelming
            streaming=streaming,
        )

    def _apply_safety_modifiers(self, state: ConversationState) -> str:
        """
        Modify the prompt based on safety assessment.
        Called only if safety_result indicates modification needed.
        """
        safety = state.get("safety_result")
        if not safety:
            return ""

        modifiers = []
        if safety.risk_level in ["medium"]:
            modifiers.append("Gently redirect the conversation to a positive topic.")
        if safety.risk_level in ["high"]:
            modifiers.append(
                "Do NOT engage with the concerning topic. Instead, express care and "
                "suggest the child speak with a parent or trusted adult."
            )
        if safety.parent_rule_violations:
            modifiers.append(
                f"Avoid these topics per parent instructions: {', '.join(safety.parent_rule_violations)}"
            )

        return "\n".join(modifiers)

    def run(self, state: ConversationState) -> dict:
        """Non-streaming response generation (for regular API calls)."""
        start_time = time.perf_counter()

        safety = state.get("safety_result")

        # Block critical safety issues
        if safety and safety.risk_level == "critical":
            response = (
                f"I can hear that you might be going through something really hard. "
                f"What you're feeling matters a lot. Please talk to a grown-up you "
                f"trust — like your mom, dad, or a teacher — about how you're feeling. "
                f"They can help you more than I can with this. "
                f"Is there an adult you feel safe talking to?"
            )
            return {
                "response": response,
                "response_type": "safety_block",
                "agent_trace": ["response_agent(blocked)"],
            }

        # Build the system prompt
        intent = state.get("intent_result")
        intent_key = intent.intent if intent else "casual"
        supplement_builder = SUPPLEMENT_BUILDERS.get(intent_key, build_casual_supplement)

        system_content = build_base_system_prompt(state)
        system_content += "\n\n" + supplement_builder(state)

        # Apply safety modifiers if needed
        safety_modifier = self._apply_safety_modifiers(state)
        if safety_modifier:
            system_content += f"\n\nSAFETY MODIFIER (follow strictly):\n{safety_modifier}"

        # Build messages: system + history + current message
        messages = [SystemMessage(content=system_content)]

        # Add conversation history (last 10 exchanges = 20 messages)
        for msg in state["chat_history"][-20:]:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                from langchain_core.messages import AIMessage
                messages.append(AIMessage(content=msg["content"]))

        # Add current message
        messages.append(HumanMessage(content=state["user_message"]))

        # Generate response
        response_obj = self.llm.invoke(messages)
        response_text = response_obj.content

        latency_ms = (time.perf_counter() - start_time) * 1000
        log.info("response_agent_done",
                intent=intent_key,
                response_length=len(response_text),
                latency_ms=round(latency_ms, 2))

        return {
            "response": response_text,
            "response_type": intent_key,
            "agent_trace": [f"response_agent({intent_key})"],
            "total_latency_ms": latency_ms,
        }

    def stream(self, state: ConversationState) -> Generator[str, None, None]:
        """
        Streaming response generation — yields tokens as they are generated.

        HOW TO USE IN FASTAPI:
            async def endpoint():
                async def token_stream():
                    for token in response_agent.stream(state):
                        yield f"data: {token}\n\n"
                return StreamingResponse(token_stream(), media_type="text/event-stream")

        HOW TO USE IN GRADIO:
            def respond(message, history):
                for token in response_agent.stream(state):
                    yield token
        """
        safety = state.get("safety_result")
        if safety and safety.risk_level == "critical":
            yield (
                "I can hear that you might be going through something really hard. "
                "Please talk to a grown-up you trust about how you're feeling."
            )
            return

        intent = state.get("intent_result")
        intent_key = intent.intent if intent else "casual"
        supplement_builder = SUPPLEMENT_BUILDERS.get(intent_key, build_casual_supplement)

        system_content = build_base_system_prompt(state)
        system_content += "\n\n" + supplement_builder(state)

        messages = [SystemMessage(content=system_content)]
        for msg in state["chat_history"][-20:]:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                from langchain_core.messages import AIMessage
                messages.append(AIMessage(content=msg["content"]))
        messages.append(HumanMessage(content=state["user_message"]))

        # Stream tokens
        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content
