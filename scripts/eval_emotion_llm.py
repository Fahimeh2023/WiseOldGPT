"""Evaluate the EmotionAgent's LLM path (gpt-4o-mini) on the 67 child sentences.   Needs OPENAI_API_KEY.

Why this exists: until the RoBERTa model is trained, the EmotionAgent runs on its LLM fallback.
That fallback is what the chatbot actually uses today, so it is the emotion path to measure first.

  python scripts/eval_emotion_llm.py --max-tokens 10    # the ORIGINAL setting in emotion_agent.py
  python scripts/eval_emotion_llm.py                    # the FIXED setting (80 tokens)

Reports: accuracy, macro F1, per-class precision/recall, confusion matrix, every error,
how many replies could not be parsed (and therefore fell back to 'neutral'), latency p50/p95.
Compare with v1 (GPT-4 with a prompt, 2023): 63/67 = 94.0%.
"""
import os, sys, csv, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import conftest  # noqa: F401
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from langchain_openai import ChatOpenAI
from agents.emotion_agent import EmotionAgent
from agents.specialized_agents import parse_llm_json

LABELS = ["excited", "angry", "happy", "sad", "disappointed", "surprised", "neutral"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--age", type=int, default=8)
    args = ap.parse_args()
    assert os.environ.get("OPENAI_API_KEY"), "set OPENAI_API_KEY first"

    agent = EmotionAgent(model_path=None)                     # no RoBERTa -> LLM path, as in production today
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, max_tokens=args.max_tokens)
    raw_replies = []

    class Recorder:                                           # keep the raw reply so parse failures can be counted
        def invoke(self, msgs):
            r = llm.invoke(msgs); raw_replies.append(r.content); return r
    agent.llm_fallback = Recorder()

    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "emotion_child_67.csv"))))
    y_true, y_pred, lat, errors, parse_fail, examples = [], [], [], [], 0, []
    for i, r in enumerate(rows):
        t0 = time.perf_counter()
        out = agent._predict_with_llm(r["text"], args.age)
        lat.append((time.perf_counter() - t0) * 1000)
        raw = raw_replies[-1]
        try:
            parse_llm_json(raw)
        except Exception:
            parse_fail += 1
        if len(examples) < 3:
            examples.append(raw)
        y_true.append(r["label"]); y_pred.append(out.primary_emotion)
        ok = out.primary_emotion == r["label"]
        if not ok:
            errors.append({"text": r["text"][:80], "true": r["label"], "pred": out.primary_emotion, "raw_reply": raw[:120]})
        print(f"{i+1:2d}/67 {r['label']:12s} -> {out.primary_emotion:12s} {'' if ok else 'X'} | {r['text'][:55]}")

    rep = classification_report(y_true, y_pred, labels=LABELS, zero_division=0, output_dict=True)
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(rows)
    summary = {
        "model": f"gpt-4o-mini fallback, temperature 0, max_tokens={args.max_tokens}",
        "n": len(rows),
        "accuracy": f"{int(round(acc*len(rows)))}/{len(rows)} = {acc:.1%}   (v1 GPT-4 baseline: 63/67 = 94.0%)",
        "macro_f1": round(rep["macro avg"]["f1-score"], 3),
        "unparseable_replies_fell_back_to_neutral": f"{parse_fail}/{len(rows)}",
        "example_raw_replies": examples,
        "per_class": {k: {"precision": round(v["precision"], 2), "recall": round(v["recall"], 2), "n": int(v["support"])}
                      for k, v in rep.items() if k in LABELS},
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()},
        "latency_ms": {"p50": round(float(np.percentile(lat, 50))), "p95": round(float(np.percentile(lat, 95)))},
        "errors": errors,
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out_path = os.path.join(ROOT, "results", f"emotion_llm_fallback_mt{args.max_tokens}.json")
    json.dump(summary, open(out_path, "w"), indent=1)

    print(f"\n=== EMOTION AGENT (LLM path) — max_tokens={args.max_tokens} ===")
    for k in ["accuracy", "macro_f1", "unparseable_replies_fell_back_to_neutral", "latency_ms"]:
        print(f"{k:42s} {summary[k]}")
    print("example raw replies:", examples)
    print("per-class recall:", {k: v["recall"] for k, v in summary["per_class"].items()})
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
