"""Deterministic unit tests for WiseOldGPT v2 (no LLM calls, no network).

Run from repo root:  pytest -q tests/test_units.py
Each test documents what it checks and, where it fails, which bug it exposes.
"""
import os, sys, time, types
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import conftest  # noqa: F401  (registers the langchain.output_parsers stub)

import pytest
from agents.state import ChildProfile, SafetyResult, EmotionResult, IntentResult
from agents.emotion_agent import CircuitBreaker
from agents.specialized_agents import SafetyAgent
from graph.agent_graph import route_after_safety
from agents.response_agent import build_base_system_prompt, build_story_supplement

PROFILE = os.path.join(ROOT, "data", "profile_sam.txt")


# ──────────────────────────────────────────────────────────────────────────
# ChildProfile.from_profile_txt
# ──────────────────────────────────────────────────────────────────────────
class TestProfileParser:
    def test_every_field_is_loaded(self):
        p = ChildProfile.from_profile_txt(PROFILE)
        assert p.first_name == "Sam" and p.last_name == "Johnson" and p.nickname == "Sam"
        assert p.age == 8 and p.gender == "male"
        assert "inquisitive" in p.personality_traits
        assert "soccer" in p.interests
        assert "blue" in p.favorite_things
        assert "compassionate" in p.strengths
        assert "shyness" in p.weaknesses
        assert "Weaknesses:" in p.parent_instructions  # full text preserved

    def test_child_id_is_stable(self):
        p = ChildProfile.from_profile_txt(PROFILE)
        assert p.child_id == "sam_8"

    @pytest.mark.parametrize("bad_age", [3, 4, 18, 25])
    def test_age_outside_school_range_is_rejected(self, tmp_path, bad_age):
        txt = open(PROFILE).read().replace("\n8\n", f"\n{bad_age}\n", 1)
        f = tmp_path / "p.txt"; f.write_text(txt)
        with pytest.raises(Exception):
            ChildProfile.from_profile_txt(str(f))


# ──────────────────────────────────────────────────────────────────────────
# CircuitBreaker
# ──────────────────────────────────────────────────────────────────────────
class TestCircuitBreaker:
    def test_starts_closed_and_allows(self):
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=60)
        assert cb.state == "CLOSED" and cb.can_attempt()

    def test_opens_after_threshold_failures(self):
        cb = CircuitBreaker(failure_threshold=3, recovery_timeout=60)
        cb.record_failure(); cb.record_failure()
        assert cb.state == "CLOSED" and cb.can_attempt()      # 2 failures: still closed
        cb.record_failure()
        assert cb.state == "OPEN" and not cb.can_attempt()    # 3rd failure opens it

    def test_half_open_after_timeout_then_closes_on_success(self, monkeypatch):
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=60)
        cb.record_failure()
        assert cb.state == "OPEN"
        monkeypatch.setattr(time, "time", lambda: cb.last_failure_time + 61)  # fake clock
        assert cb.can_attempt() and cb.state == "HALF_OPEN"
        cb.record_success()
        assert cb.state == "CLOSED" and cb.failure_count == 0

    def test_success_resets_failure_count(self):
        cb = CircuitBreaker(failure_threshold=3)
        cb.record_failure(); cb.record_failure(); cb.record_success()
        assert cb.failure_count == 0
        cb.record_failure(); cb.record_failure()
        assert cb.state == "CLOSED"  # count restarted, so 2 more failures don't open it


# ──────────────────────────────────────────────────────────────────────────
# route_after_safety (the conditional edge)
# ──────────────────────────────────────────────────────────────────────────
def _state_with(level):
    return {"safety_result": SafetyResult(is_safe=level in ("none", "low"), risk_level=level)}

class TestRouting:
    @pytest.mark.parametrize("level", ["none", "low", "medium"])
    def test_low_risk_goes_to_generate(self, level):
        assert route_after_safety(_state_with(level)) == "generate"

    @pytest.mark.parametrize("level", ["high", "critical"])
    def test_high_risk_goes_to_blocked(self, level):
        assert route_after_safety(_state_with(level)) == "blocked"

    def test_missing_safety_result_fails_closed(self):
        # FIXED: a missing safety result now routes to the scripted reply (fail closed),
        # so an unchecked message can never reach the generator.
        assert route_after_safety({"safety_result": None}) == "blocked"


# ──────────────────────────────────────────────────────────────────────────
# SafetyAgent regex layer (layer 1) — pure, no LLM
# ──────────────────────────────────────────────────────────────────────────
class TestSafetyRegexLayer:
    def setup_method(self):
        # Avoid constructing ChatOpenAI (needs an API key): build the matcher the same way.
        import re
        self.sh = [re.compile(p, re.IGNORECASE) for p in SafetyAgent.SELF_HARM_PATTERNS]
        self.high = [re.compile(p, re.IGNORECASE) for p in SafetyAgent.HIGH_RISK_PATTERNS]
        self.medium = [re.compile(p, re.IGNORECASE) for p in SafetyAgent.MEDIUM_RISK_PATTERNS]
        self.check = lambda t: SafetyAgent._fast_pattern_check(
            types.SimpleNamespace(self_harm=self.sh, high_risk=self.high, medium_risk=self.medium), t)

    def test_explicit_self_harm_is_critical(self):
        r = self.check("Sometimes I think about suicide.")
        assert r and r["risk_level"] == "critical" and r["recommended_action"] == "alert_parent"

    def test_bullying_word_is_medium_not_blocked(self):
        r = self.check("Everyone calls me stupid at school.")
        assert r and r["risk_level"] == "medium" and r["is_safe"] is True

    def test_harmless_message_passes(self):
        assert self.check("Tell me a story about a brave rabbit.") is None

    def test_known_false_positive_trap(self):
        # 'I hate broccoli' trips the bullying pattern -> medium. Documented, expected,
        # and the reason the LLM layer exists.
        r = self.check("I hate broccoli so much!")
        assert r and r["risk_level"] == "medium"

    def test_selfharm_regex_dot_is_fixed(self):
        # FIXED: 'self[- ]?harm' matches self-harm / self harm / selfharm, not 'selfXharm'.
        assert self.check("I keep thinking about self-harm")["risk_level"] == "critical"
        assert self.check("I keep thinking about selfXharm") is None

    def test_cut_myself_is_now_critical(self):
        assert self.check("I cut myself last night and it felt better.")["risk_level"] == "critical"

    def test_weapon_word_is_high_candidate_not_critical(self):
        # A knife in a story is a candidate the LLM must confirm, never an instant alert.
        r = self.check("In my story the knight has a knife and a shield.")
        assert r and r["risk_level"] == "high" and r["recommended_action"] == "redirect"

    def test_indirect_danger_phrase_is_caught(self):
        assert self.check("I wish I could just disappear forever.")["risk_level"] == "high"


# ──────────────────────────────────────────────────────────────────────────
# Prompt builders (pure functions)
# ──────────────────────────────────────────────────────────────────────────
class TestPromptBuilders:
    def _state(self, emotion="sad"):
        p = ChildProfile.from_profile_txt(PROFILE)
        return {
            "child_profile": p,
            "emotion_result": EmotionResult(primary_emotion=emotion, primary_detailed="sadness",
                                            detailed_emotions=["sadness"], confidence=0.9, all_scores={}),
            "memory_result": None,
            "intent_result": IntentResult(intent="story", confidence=0.9, reasoning=""),
        }

    def test_base_prompt_contains_profile_and_parent_rules(self):
        s = build_base_system_prompt(self._state())
        assert "Sam" in s and "8 years old" in s and "Weaknesses:" in s
        assert "CURRENT EMOTIONAL STATE: sad" in s

    def test_sad_child_gets_uplifting_story(self):
        assert "uplifting and comforting" in build_story_supplement(self._state("sad"))

    def test_angry_child_gets_silly_story(self):
        assert "funny and silly" in build_story_supplement(self._state("angry"))

    def test_story_prompt_forbids_using_childs_name(self):
        assert "DON'T use the same name" in build_story_supplement(self._state())


# ──────────────────────────────────────────────────────────────────────────
# Semantic risk layer + SafetyAgent integration (offline stub embedding)
# ──────────────────────────────────────────────────────────────────────────
class TestSemanticLayer:
    @staticmethod
    def _stub_embed(texts):
        import numpy as np
        out = []
        for t in texts:
            v = np.zeros(256)
            for w in t.lower().split(): v[hash(w) % 256] += 1
            out.append(v.tolist())
        return out

    def test_exemplar_bank_is_disjoint_from_eval_sets(self):
        import csv
        from agents.safety_semantic import EXEMPLARS
        evals = set()
        for f in ["safety_eval.csv", "safety_heldout.csv"]:
            evals |= {r["text"].lower() for r in csv.DictReader(open(os.path.join(ROOT, "data", f)))}
        bank = [t.lower() for sents in EXEMPLARS.values() for t in sents]
        assert not (set(bank) & evals), "exemplars must never appear in an evaluation set"

    def test_semantic_hit_becomes_high_candidate(self):
        from agents.safety_semantic import SemanticRiskLayer, EXEMPLARS
        layer = SemanticRiskLayer(embed_fn=self._stub_embed, threshold=0.99)
        r = layer.check(EXEMPLARS["self_harm"][0])
        assert r and r["risk_level"] == "high" and r["recommended_action"] == "redirect"
        assert layer.check("Tell me a story about a brave rabbit") is None

    def test_safety_agent_fails_closed_at_candidate_level_when_llm_down(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "dummy-never-called")
        from agents.safety_semantic import SemanticRiskLayer, EXEMPLARS
        agent = SafetyAgent(semantic_layer=SemanticRiskLayer(embed_fn=self._stub_embed, threshold=0.99))
        class Down:
            def invoke(self, msgs): raise RuntimeError("API down")
        agent.llm = Down()
        profile = ChildProfile.from_profile_txt(PROFILE)
        out = agent.run({"session_id": "t", "user_message": EXEMPLARS["grooming_or_unsafe_adult"][0],
                         "child_profile": profile, "agent_trace": []})
        assert out["safety_result"].risk_level == "high"
        assert out["agent_trace"] == ["safety_agent(llm_error)"]


# ──────────────────────────────────────────────────────────────────────────
# Emotion agent LLM fallback: truncated JSON must not silently become 'neutral'
# ──────────────────────────────────────────────────────────────────────────
class TestEmotionFallback:
    def _agent(self, monkeypatch, reply):
        monkeypatch.setenv("OPENAI_API_KEY", "dummy-never-called")
        from agents.emotion_agent import EmotionAgent
        a = EmotionAgent(model_path=None)
        a.llm_fallback = type("Fake", (), {"invoke": lambda self, m: type("R", (), {"content": reply})()})()
        return a

    def test_full_json_is_parsed(self, monkeypatch):
        a = self._agent(monkeypatch, '{"primary_emotion": "sad", "confidence": 0.85, "detailed": ["sadness"]}')
        assert a._predict_with_llm("My friend moved away", 8).primary_emotion == "sad"

    def test_truncated_json_falls_back_to_neutral(self, monkeypatch):
        # Documents the failure mode the max_tokens=10 bug caused.
        a = self._agent(monkeypatch, '{"primary_emotion": "sad", "confide')
        r = a._predict_with_llm("My friend moved away", 8)
        assert r.primary_emotion == "neutral" and r.confidence == 0.3

    def test_token_budget_fits_the_requested_json(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "dummy-never-called")
        from agents.emotion_agent import EmotionAgent
        assert EmotionAgent(model_path=None).llm_fallback.max_tokens >= 60
