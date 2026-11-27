"""Evaluate the IntentAgent (GPT-4o-mini) on data/intent_eval.csv.   Needs OPENAI_API_KEY.

  python scripts/eval_intent.py

Outputs results/intent_gpt4o_mini.json with:
  accuracy, per-class precision/recall/F1, macro F1, confusion matrix, every error,
  and the two numbers to compare with v1 (GPT-4, 2023): accuracy 87.5%, casual recall 63%.
Runs each message twice to report label stability (temperature is 0, so it should be 100%).
"""
import os, sys, csv, json, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import conftest  # noqa: F401
from sklearn.metrics import classification_report, confusion_matrix
from agents.specialized_agents import IntentAgent

LABELS = ["story", "advice", "casual", "clarify"]


def main():
    assert os.environ.get("OPENAI_API_KEY"), "set OPENAI_API_KEY first"
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "intent_eval.csv"))))
    agent = IntentAgent()
    y_true, y_pred, errors, unstable = [], [], [], 0
    for i, r in enumerate(rows):
        state = {"chat_history": [], "user_message": r["text"], "agent_trace": []}
        p1 = agent.run(state)["intent_result"]
        p2 = agent.run(state)["intent_result"]
        if p1.intent != p2.intent: unstable += 1
        y_true.append(r["label"]); y_pred.append(p1.intent)
        if p1.intent != r["label"]:
            errors.append({"text": r["text"], "true": r["label"], "pred": p1.intent, "source": r["source"],
                           "reasoning": p1.reasoning[:120]})
        print(f"{i+1:2d}/{len(rows)} {r['label']:8s} -> {p1.intent:8s} {'' if p1.intent==r['label'] else 'X'} | {r['text'][:60]}")

    rep = classification_report(y_true, y_pred, labels=LABELS, zero_division=0, output_dict=True)
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(rows)
    by_source = collections.defaultdict(lambda: [0, 0])
    for r, t, p in zip(rows, y_true, y_pred):
        by_source[r["source"]][1] += 1; by_source[r["source"]][0] += (t == p)
    summary = {
        "model": "gpt-4o-mini (IntentAgent, temperature 0)", "n": len(rows),
        "accuracy": f"{int(acc*len(rows))}/{len(rows)} = {acc:.1%}   (v1 GPT-4 baseline on 80 msgs: 87.5%)",
        "macro_f1": round(rep["macro avg"]["f1-score"], 3),
        "per_class": {k: {"precision": round(v["precision"], 2), "recall": round(v["recall"], 2),
                          "f1": round(v["f1-score"], 2), "n": int(v["support"])} for k, v in rep.items() if k in LABELS},
        "casual_recall_vs_v1": f"{rep['casual']['recall']:.0%} now vs 63% in v1",
        "accuracy_by_source": {k: f"{v[0]}/{v[1]}" for k, v in by_source.items()},
        "label_stability_two_runs": f"{len(rows)-unstable}/{len(rows)} identical",
        "confusion_matrix": {"labels": LABELS, "rows_true_cols_pred": confusion_matrix(y_true, y_pred, labels=LABELS).tolist()},
        "errors": errors,
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", "intent_gpt4o_mini.json"); json.dump(summary, open(out, "w"), indent=1)
    print("\n=== INTENT AGENT ===")
    for k in ["accuracy", "macro_f1", "casual_recall_vs_v1", "accuracy_by_source", "label_stability_two_runs"]:
        print(f"{k:28s} {summary[k]}")
    print("per class:", summary["per_class"])
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
