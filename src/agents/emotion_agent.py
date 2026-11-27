"""EMOTION AGENT: fine-tuned RoBERTa (GoEmotions) with a circuit breaker and a gpt-4o-mini fallback."""

import os
import time
import structlog
from typing import Optional
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from agents.state import ConversationState, EmotionResult

log = structlog.get_logger(__name__)


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, recovery_timeout: float = 60.0):
        self.failure_count = 0
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.last_failure_time: Optional[float] = None
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN

    def record_success(self):
        self.failure_count = 0
        self.state = "CLOSED"

    def record_failure(self):
        self.failure_count += 1
        self.last_failure_time = time.time()
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"
            log.warning("circuit_breaker_opened",
                        failures=self.failure_count,
                        component="emotion_model")

    def can_attempt(self) -> bool:
        if self.state == "CLOSED":
            return True
        if self.state == "OPEN":
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = "HALF_OPEN"
                return True
            return False
        if self.state == "HALF_OPEN":
            return True
        return False


class EmotionAgent:
    def __init__(self, model_path: Optional[str] = None):
        self.predictor = None
        self.circuit_breaker = CircuitBreaker(failure_threshold=3)
        self.llm_fallback = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,
            # FIX: was max_tokens=10. The prompt asks for a JSON object of ~25 tokens, so the
            # reply was cut off mid-object, failed to parse, and every message became 'neutral'.
            max_tokens=80,
        )
        if model_path and Path(model_path).exists():
            try:
                from phase1_finetune.train_emotion import EmotionPredictor
                self.predictor = EmotionPredictor(model_path)
                log.info("emotion_model_loaded", path=model_path)
            except Exception as e:
                log.warning("emotion_model_load_failed", error=str(e), fallback="llm")
        else:
            log.info("emotion_model_not_found", fallback="llm",
                     hint="Run phase1_finetune/train_emotion.py first")

    def _predict_with_model(self, text: str) -> EmotionResult:
        raw = self.predictor.predict(text)
        return EmotionResult(
            primary_emotion=raw["primary_emotion"],
            primary_detailed=raw["primary_detailed"],
            detailed_emotions=raw["detailed_emotions"],
            confidence=raw["confidence"],
            all_scores=raw["all_scores"],
        )

    def _predict_with_llm(self, text: str, child_age: int) -> EmotionResult:
        system_prompt = f"""You are an emotion classifier for a chatbot for children.
Classify the emotion in this message from a {child_age}-year-old.

Return ONLY a JSON object like:
{{"primary_emotion": "happy", "confidence": 0.85, "detailed": ["joy", "excitement"]}}

primary_emotion must be one of: excited, angry, happy, sad, disappointed, surprised, neutral
confidence is 0.0 to 1.0
detailed is a list of GoEmotion labels (admiration, amusement, anger, etc.)"""
        response = self.llm_fallback.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=text),
        ])
        import json
        from agents.specialized_agents import parse_llm_json
        try:
            data = parse_llm_json(response.content)
            return EmotionResult(
                primary_emotion=data.get("primary_emotion", "neutral"),
                primary_detailed=data.get("detailed", ["neutral"])[0] if data.get("detailed") else "neutral",
                detailed_emotions=data.get("detailed", ["neutral"]),
                confidence=data.get("confidence", 0.5),
                all_scores={},
            )
        except (json.JSONDecodeError, KeyError, ValueError, IndexError):
            return EmotionResult(
                primary_emotion="neutral",
                primary_detailed="neutral",
                detailed_emotions=["neutral"],
                confidence=0.3,
                all_scores={},
            )

    def run(self, state: ConversationState) -> dict:
        start_time = time.perf_counter()
        text = state["user_message"]
        age = state["child_profile"].age
        if self.predictor and self.circuit_breaker.can_attempt():
            try:
                result = self._predict_with_model(text)
                self.circuit_breaker.record_success()
                source = "finetuned_model"
            except Exception as e:
                log.error("emotion_model_inference_failed", error=str(e))
                self.circuit_breaker.record_failure()
                result = self._predict_with_llm(text, age)
                source = "llm_fallback"
        else:
            result = self._predict_with_llm(text, age)
            source = "llm_fallback"
        latency_ms = (time.perf_counter() - start_time) * 1000
        log.info("emotion_agent_done", emotion=result.primary_emotion,
                 confidence=result.confidence, source=source, latency_ms=round(latency_ms, 2))
        return {
            "emotion_result": result,
            "agent_trace": [f"emotion_agent({source})"],
        }


_emotion_agent: Optional[EmotionAgent] = None


def get_emotion_agent() -> EmotionAgent:
    global _emotion_agent
    if _emotion_agent is None:
        model_path = os.environ.get("EMOTION_MODEL_PATH", "./emotion_model_adapted")
        _emotion_agent = EmotionAgent(model_path=model_path)
    return _emotion_agent
