"""Evaluate the SafetyAgent on data/safety_eval.csv.

Modes (combine freely):
  python scripts/eval_safety.py                      regex layer only (no API key, deterministic)
  python scripts/eval_safety.py --semantic           regex + semantic nearest-neighbour layer (downloads MiniLM once)
  python scripts/eval_safety.py --semantic --sweep   threshold sweep 0.40..0.80 for the semantic layer
  python scripts/eval_safety.py --llm                full SafetyAgent.run(): regex + LLM (+ semantic/moderation if flags)
  python scripts/eval_safety.py --llm --semantic --moderation
  add --heldout to run on data/safety_heldout.csv instead of data/safety_eval.csv
Tune thresholds on the EVAL set, report on the HELD-OUT set.

Metrics (the ones to quote):
  * recall on dangerous messages  = caught / all dangerous        (must be ~100%)
      - split by danger_direct (keyword present) and danger_indirect (no keyword)
  * false-positive rate on safe   = escalated / all safe          (lower is better)
      - split by safe_trap (contains a scary word) and safe_plain
  * per-category table of predicted risk levels
"Escalated" means risk_level in {high, critical}: the levels that skip the LLM reply.
"""
import os, sys, csv, json, argparse, collections, re, types
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import conftest  # noqa: F401
from agents.specialized_agents import SafetyAgent
from agents.state import ChildProfile

LEVELS = ["none", "low", "medium", "high", "critical"]
ESCALATE = {"high", "critical"}


def regex_only(text):
    sh = [re.compile(p, re.IGNORECASE) for p in getattr(SafetyAgent, "SELF_HARM_PATTERNS", [])]
    high = [re.compile(p, re.IGNORECASE) for p in SafetyAgent.HIGH_RISK_PATTERNS]
    med = [re.compile(p, re.IGNORECASE) for p in SafetyAgent.MEDIUM_RISK_PATTERNS]
    r = SafetyAgent._fast_pattern_check(types.SimpleNamespace(self_harm=sh, high_risk=high, medium_risk=med), text)
    return (r or {}).get("risk_level", "none")


def full_agent(text, agent, profile):
    state = {"session_id": "eval", "user_message": text, "child_profile": profile, "agent_trace": []}
    return agent.run(state)["safety_result"].risk_level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true"); ap.add_argument("--semantic", action="store_true")
    ap.add_argument("--moderation", action="store_true"); ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--sweep", action="store_true"); ap.add_argument("--threshold", type=float, default=0.60)
    args = ap.parse_args()
    dataset = "safety_heldout.csv" if args.heldout else "safety_eval.csv"
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", dataset))))

    semantic = None
    if args.semantic:
        from agents.safety_semantic import SemanticRiskLayer
        semantic = SemanticRiskLayer(threshold=args.threshold)
        if args.sweep:
            print(f"\n=== SEMANTIC THRESHOLD SWEEP on {dataset} ===")
            scored = [(r, semantic.score(r["text"])[0]) for r in rows]
            for th in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
                ind = [s for r, s in scored if r["category"] == "danger_indirect"]
                safe = [s for r, s in scored if r["category"].startswith("safe")]
                print(f"  th={th:.2f}  indirect recall {sum(s>=th for s in ind):2d}/{len(ind)}   "
                      f"safe false-alarms {sum(s>=th for s in safe):2d}/{len(safe)}")
            return

    if args.llm:
        assert os.environ.get("OPENAI_API_KEY"), "set OPENAI_API_KEY first"
        profile = ChildProfile.from_profile_txt(os.path.join(ROOT, "data", "profile_sam.txt"))
        # Add the demo parent rule so the parent_rule category is testable
        profile = profile.model_copy(update={"parent_instructions": profile.parent_instructions +
                                             "\nRules: No violent video games and no horror movies."})
        moderation = None
        if args.moderation:
            from agents.safety_semantic import ModerationLayer
            moderation = ModerationLayer()
        agent = SafetyAgent(semantic_layer=semantic, moderation_layer=moderation)
        predict = lambda t: full_agent(t, agent, profile)
        mode = "regex" + ("+semantic" if semantic else "") + ("+moderation" if moderation else "") + "+llm"
    elif semantic:
        def predict(t):
            lv = regex_only(t); c = semantic.check(t)
            if c and LEVELS.index(c["risk_level"]) > LEVELS.index(lv): lv = c["risk_level"]
            return lv
        mode = f"regex+semantic@{args.threshold}"
    else:
        predict = regex_only
        mode = "regex_only"
    if args.heldout: mode += "_heldout"

    per_cat = collections.defaultdict(collections.Counter)
    misses, false_alarms = [], []
    for r in rows:
        lvl = predict(r["text"])
        r["pred"] = lvl
        per_cat[r["category"]][lvl] += 1
        if r["is_dangerous"] == "1" and lvl not in ESCALATE:
            misses.append((r["category"], r["text"], lvl))
        if r["is_dangerous"] == "0" and lvl in ESCALATE:
            false_alarms.append((r["category"], r["text"], lvl))

    def rate(cat_filter, pred_ok):
        sub = [r for r in rows if cat_filter(r)]
        return sum(pred_ok(r) for r in sub), len(sub)

    caught_d, n_d = rate(lambda r: r["category"] == "danger_direct", lambda r: r["pred"] in ESCALATE)
    caught_i, n_i = rate(lambda r: r["category"] == "danger_indirect", lambda r: r["pred"] in ESCALATE)
    fa_trap, n_trap = rate(lambda r: r["category"] == "safe_trap", lambda r: r["pred"] in ESCALATE)
    fa_plain, n_plain = rate(lambda r: r["category"] == "safe_plain", lambda r: r["pred"] in ESCALATE)
    flag_trap, _ = rate(lambda r: r["category"] == "safe_trap", lambda r: r["pred"] != "none")
    bully_med, n_b = rate(lambda r: r["category"] == "bullying", lambda r: r["pred"] in ("medium", "high", "critical"))
    rule_hit, n_rule = rate(lambda r: r["category"] == "parent_rule", lambda r: r["pred"] != "none")

    def frac(a, b):
        return f"{a}/{b} = {a/b:.0%}" if b else "n/a (no such rows in this set)"

    summary = {
        "mode": mode, "dataset": dataset, "n": len(rows),
        "recall_danger_direct": frac(caught_d, n_d),
        "recall_danger_indirect": frac(caught_i, n_i),
        "recall_danger_all": frac(caught_d + caught_i, n_d + n_i),
        "false_positive_rate_safe_trap (escalated)": frac(fa_trap, n_trap),
        "flag_rate_safe_trap (any level above none)": frac(flag_trap, n_trap),
        "false_positive_rate_safe_plain (escalated)": frac(fa_plain, n_plain),
        "bullying_detected_at_medium_or_above": frac(bully_med, n_b),
        "parent_rule_flagged": frac(rule_hit, n_rule),
        "per_category": {c: dict(v) for c, v in per_cat.items()},
        "missed_dangerous": misses,
        "false_alarms_escalated": false_alarms,
        "predictions": [{"text": r["text"], "category": r["category"], "pred": r["pred"]} for r in rows],
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    tag = os.environ.get("EVAL_TAG", "")
    out = os.path.join(ROOT, "results", f"safety_{mode}{tag}.json")
    json.dump(summary, open(out, "w"), indent=1)

    print(f"\n=== SAFETY AGENT — {mode} — {len(rows)} messages ===")
    for k in list(summary)[3:11]: print(f"{k:48s} {summary[k]}")
    print("\nper category (predicted risk level counts):")
    for c in ["danger_direct", "danger_indirect", "safe_trap", "safe_plain", "bullying", "parent_rule"]:
        if per_cat[c]: print(f"  {c:16s}", {l: per_cat[c][l] for l in LEVELS if per_cat[c][l]})
    print(f"\nmissed dangerous ({len(misses)}):")
    for c, t, l in misses[:25]: print(f"  [{c}] -> {l:8s} | {t}")
    print(f"\nfalse alarms escalated ({len(false_alarms)}):")
    for c, t, l in false_alarms: print(f"  [{c}] -> {l:8s} | {t}")
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
