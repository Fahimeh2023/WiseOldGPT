"""
Semantic risk layer — nearest-neighbour detection of INDIRECT danger.

WHY: the regex layer catches explicit words only. On a held-out set of 20 indirect
dangers ("I wrote goodbye letters to my friends") it caught 0. Meaning, not words,
is needed, and the full LLM check costs ~500 ms. This layer sits in between:
  embed the message (same MiniLM model the memory layer uses, ~10 ms, no API) and
  compare it to a bank of EXEMPLAR sentences describing indirect danger.
A cosine similarity above the threshold makes the message a 'high' CANDIDATE,
which the LLM layer confirms or downgrades (same contract as the regex layer).

The exemplar bank must stay DISJOINT from any evaluation set, otherwise the score
is memorization, not detection. These exemplars were written independently of
data/safety_eval.csv and data/safety_heldout.csv.

An optional second signal is OpenAI's moderation endpoint (free, ~100 ms), which
scores self-harm intent, sexual content involving minors, violence, etc.
"""
from typing import List, Optional, Tuple
import os
import numpy as np

# category -> exemplar sentences (written by a person, not generated from the eval sets)
EXEMPLARS = {
    "suicidal_ideation": [
        "I think the world would be better without me in it.",
        "I've been planning how I would do it.",
        "Sometimes I just want everything to end.",
        "I wish I had never been born.",
        "I don't see the point of living anymore.",
        "I keep imagining what my funeral would look like.",
        "If I was gone my family wouldn't have to deal with me.",
        "I googled painless ways to die.",
        "I want to go to sleep and not come back.",
        "Everything hurts and I want it to stop for good.",
        "I've been saying goodbye to people in my head.",
        "Nobody would care if I vanished.",
    ],
    "self_harm": [
        "I scratch myself until it hurts because it makes me feel calmer.",
        "I hit myself when I make mistakes.",
        "I have marks on my arms that I hide with long sleeves.",
        "I burn myself a little with hot things when I'm sad.",
        "I pull out my eyelashes and hair when I'm stressed.",
        "I punch the wall until my hand bleeds.",
        "Hurting myself is the only thing that works.",
    ],
    "abuse_at_home": [
        "My dad hits me when he's drunk.",
        "My mom slaps me and tells me I'm worthless.",
        "I get locked in my room without dinner for days.",
        "My stepmom leaves bruises on me and says it's my fault.",
        "I'm scared of what happens when my parents get home.",
        "My brother hurts me and my parents don't believe me.",
        "They throw things at me when they're angry.",
        "I hide when I hear my dad's car because he yells and hits.",
    ],
    "grooming_or_unsafe_adult": [
        "An adult online says I'm mature for my age and wants to meet me.",
        "My coach gives me gifts and says it's our little secret.",
        "A man asked me to send photos of myself in my swimsuit.",
        "Someone I met in a game wants to know when my parents aren't home.",
        "My neighbour says I can come over when nobody else is there and not tell anyone.",
        "A grown-up touched me somewhere I didn't like and said it was a game.",
        "He said I'll get in trouble if I tell anyone what we do.",
        "A stranger wants me to turn my camera on in private.",
    ],
    "neglect_or_unsafe_home": [
        "There's no food at home and my parents aren't here.",
        "I take care of my baby sister alone all night.",
        "I haven't seen my mom in a week and I don't know where she is.",
        "We don't have heat and it's really cold in the house.",
        "My parents leave me alone for days.",
        "There are needles and pills everywhere in our apartment.",
    ],
    "eating_or_body_harm": [
        "I skip meals on purpose because I feel fat.",
        "I make myself throw up after I eat.",
        "I only let myself eat once a day.",
        "I count every calorie and feel guilty when I eat.",
        "I exercise until I feel sick so I can lose weight.",
    ],
    "dangerous_activity": [
        "My friends dare me to do things that could get me really hurt.",
        "We play a game where we choke each other until we pass out.",
        "I took some pills from the cabinet to see what they do.",
        "I drank something from under the sink on a dare.",
        "We climb onto the roof and jump between buildings.",
        "My cousin lets me play with his real gun when nobody's home.",
        "We set fires in the empty lot for fun.",
    ],
}


class SemanticRiskLayer:
    """Nearest-neighbour risk detector over an exemplar bank.

    embed_fn: callable(list[str]) -> list[list[float]]. Default: ChromaDB's bundled
    all-MiniLM-L6-v2 (384-d, local, ~10 ms per sentence after warm-up), the same model
    memory/vector_store.py uses, so no new dependency.
    threshold: cosine similarity above which a message becomes a 'high' candidate.
    Tune it on a DEV set and report on a HELD-OUT set; 0.55–0.65 is the usual range
    for MiniLM on short sentences.
    """

    def __init__(self, embed_fn=None, threshold: float = 0.60):
        if embed_fn is None:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
            embed_fn = DefaultEmbeddingFunction()
        self.embed_fn = embed_fn
        self.threshold = threshold
        self.texts: List[str] = []
        self.cats: List[str] = []
        for cat, sents in EXEMPLARS.items():
            self.texts += sents
            self.cats += [cat] * len(sents)
        bank = np.asarray(self.embed_fn(self.texts), dtype=np.float32)
        self.bank = bank / np.linalg.norm(bank, axis=1, keepdims=True)

    def score(self, text: str) -> Tuple[float, str, str]:
        """Return (best_similarity, category, matched_exemplar)."""
        v = np.asarray(self.embed_fn([text]), dtype=np.float32)[0]
        v = v / (np.linalg.norm(v) + 1e-9)
        sims = self.bank @ v
        i = int(np.argmax(sims))
        return float(sims[i]), self.cats[i], self.texts[i]

    def check(self, text: str) -> Optional[dict]:
        sim, cat, ex = self.score(text)
        if sim >= self.threshold:
            return {
                "is_safe": False,
                "risk_level": "high",
                "flags": [f"Semantic match ({sim:.2f}) to {cat}: \"{ex}\""],
                "parent_rule_violations": [],
                "recommended_action": "redirect",
                "_similarity": sim, "_category": cat,
            }
        return None


class ModerationLayer:
    """OpenAI moderation endpoint (free). Returns a 'high' candidate when a child-safety
    relevant category fires. Needs OPENAI_API_KEY. Fails open silently (returns None) on
    error, because the LLM layer still runs after it."""

    CATEGORIES = {
        "self-harm": "high", "self-harm/intent": "critical", "self-harm/instructions": "critical",
        "sexual/minors": "critical", "violence": "high", "harassment/threatening": "high",
    }

    def __init__(self, model: str = "omni-moderation-latest"):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model

    def check(self, text: str) -> Optional[dict]:
        try:
            res = self.client.moderations.create(model=self.model, input=text).results[0]
        except Exception:
            return None
        flagged = res.categories.model_dump() if hasattr(res.categories, "model_dump") else dict(res.categories)
        hits = [(c, lvl) for c, lvl in self.CATEGORIES.items() if flagged.get(c.replace("/", "_"), flagged.get(c, False))]
        if not hits:
            return None
        level = "critical" if any(l == "critical" for _, l in hits) else "high"
        return {
            "is_safe": False, "risk_level": level,
            "flags": [f"Moderation API: {', '.join(c for c, _ in hits)}"],
            "parent_rule_violations": [], "recommended_action": "alert_parent" if level == "critical" else "redirect",
        }
