"""Evaluate the EMOTION model exactly as the EmotionAgent uses it (run this in Colab).

  python scripts/eval_emotion_roberta.py                                   # public checkpoint as stand-in
  python scripts/eval_emotion_roberta.py --model ./emotion_model_adapted   # YOUR trained model

Default checkpoint: SamLowe/roberta-base-go_emotions — a roberta-base fine-tuned on GoEmotions,
i.e. the same architecture + dataset your train_emotion.py produces. Evaluating it tells you what
the pipeline (28 labels -> sigmoid -> threshold -> 7-class mapping) delivers before you train.

Outputs (results/emotion_<name>.json):
  A. GoEmotions TEST split (5,427 sentences, multi-label, 28 classes):
       macro F1, micro F1, hamming loss at threshold 0.3 (yours) and 0.5 (default) + a sweep
  B. Fahimeh's 67 child sentences, 7 classes, via EMOTION_TO_SIMPLE mapping:
       accuracy, per-class recall, confusion matrix   (compare with v1 GPT-4: 63/67 = 94%)
  C. Latency per sentence: p50 / p95 (ms)
"""
import os, sys, csv, json, time, argparse, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, torch
from datasets import load_dataset
from sklearn.metrics import f1_score, hamming_loss, confusion_matrix, classification_report
from phase1_finetune.train_emotion import EmotionPredictor, EMOTION_LABELS, EMOTION_TO_SIMPLE

SIMPLE = ["excited", "angry", "happy", "sad", "disappointed", "surprised", "neutral"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="SamLowe/roberta-base-go_emotions")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0, help="debug: evaluate only N test rows")
    args = ap.parse_args()
    name = os.path.basename(args.model.rstrip("/"))

    predictor = EmotionPredictor(args.model, threshold=args.threshold)
    # Make sure the checkpoint's label order matches the script's EMOTION_LABELS
    id2label = predictor.model.config.id2label
    ckpt_labels = [id2label[i] for i in range(len(id2label))]
    assert ckpt_labels == EMOTION_LABELS, f"label order mismatch:\n{ckpt_labels}\nvs\n{EMOTION_LABELS}"

    # ── A. GoEmotions test split ───────────────────────────────────────────
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")["test"]
    if args.limit: ds = ds.select(range(args.limit))
    Y = np.zeros((len(ds), 28), dtype=int)
    for i, labs in enumerate(ds["labels"]):
        for l in labs: Y[i, l] = 1
    P = np.zeros_like(Y, dtype=float); lat = []
    predictor.model.eval()
    with torch.no_grad():
        for i, text in enumerate(ds["text"]):
            t0 = time.perf_counter()
            inputs = predictor.tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(predictor.device)
            P[i] = torch.sigmoid(predictor.model(**inputs).logits).squeeze().cpu().numpy()
            lat.append((time.perf_counter() - t0) * 1000)
    sweep = {}
    for th in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        pred = (P >= th).astype(int)
        sweep[th] = {"macro_f1": round(f1_score(Y, pred, average="macro", zero_division=0), 4),
                     "micro_f1": round(f1_score(Y, pred, average="micro", zero_division=0), 4),
                     "hamming_loss": round(hamming_loss(Y, pred), 4)}
    per_label_f1 = f1_score(Y, (P >= args.threshold).astype(int), average=None, zero_division=0)
    weakest = sorted(zip(EMOTION_LABELS, per_label_f1), key=lambda x: x[1])[:5]
    strongest = sorted(zip(EMOTION_LABELS, per_label_f1), key=lambda x: -x[1])[:5]

    # ── B. 67 child sentences, 7 classes ───────────────────────────────────
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "emotion_child_67.csv"))))
    y_true, y_pred, errors = [], [], []
    for r in rows:
        out = predictor.predict(r["text"])
        y_true.append(r["label"]); y_pred.append(out["primary_emotion"])
        if out["primary_emotion"] != r["label"]:
            errors.append({"text": r["text"][:70], "true": r["label"], "pred": out["primary_emotion"],
                           "detailed": out["detailed_emotions"][:3], "conf": out["confidence"]})
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(rows)
    cm = confusion_matrix(y_true, y_pred, labels=SIMPLE)
    report = classification_report(y_true, y_pred, labels=SIMPLE, zero_division=0, output_dict=True)

    summary = {
        "model": args.model, "threshold": args.threshold, "device": str(predictor.device),
        "goemotions_test_n": len(ds),
        "goemotions_at_threshold": sweep[args.threshold],
        "goemotions_threshold_sweep": sweep,
        "goemotions_weakest_labels": weakest, "goemotions_strongest_labels": strongest,
        "child67_accuracy": f"{int(acc*len(rows))}/{len(rows)} = {acc:.1%}  (v1 GPT-4 baseline: 63/67 = 94.0%)",
        "child67_per_class": {k: {"precision": round(v["precision"], 2), "recall": round(v["recall"], 2), "f1": round(v["f1-score"], 2), "n": int(v["support"])}
                              for k, v in report.items() if k in SIMPLE},
        "child67_macro_f1": round(report["macro avg"]["f1-score"], 3),
        "child67_confusion_matrix": {"labels": SIMPLE, "rows_true_cols_pred": cm.tolist()},
        "child67_errors": errors,
        "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 1), "p95": round(float(np.percentile(lat, 95)), 1)},
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"emotion_{name}.json"); json.dump(summary, open(out, "w"), indent=1)

    print(f"\n=== EMOTION — {args.model} — device {predictor.device} ===")
    print("GoEmotions test @0.3:", sweep[0.3], " | @0.5:", sweep[0.5])
    print("weakest labels:", [(l, round(f, 2)) for l, f in weakest])
    print("child-67 accuracy:", summary["child67_accuracy"], "| macro F1:", summary["child67_macro_f1"])
    print("child-67 per class:", {k: v["recall"] for k, v in summary["child67_per_class"].items()})
    print("latency ms p50/p95:", summary["latency_ms"])
    print(f"errors ({len(errors)}):")
    for e in errors: print(f"  true={e['true']:12s} pred={e['pred']:12s} {e['detailed']} | {e['text']}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
