"""
═══════════════════════════════════════════════════════════════════════════════
PHASE 1 — Fine-tuning RoBERTa on GoEmotion for WiseOldGPT
═══════════════════════════════════════════════════════════════════════════════

WHY FINE-TUNE:
  The original WiseOldGPT used GPT-4 prompting for emotion detection, which
  adds an API call and its latency and cost to every message. A small
  fine-tuned classifier runs locally and is much cheaper and faster per call.

WHAT IS GoEmotion?
  A Google Research dataset of 58,000 Reddit comments labeled with 28 emotion
  categories. Unlike single-label datasets, GoEmotion uses MULTI-LABEL
  classification — a sentence can be both "joy" AND "admiration" at the same
  time. This is critical because children's emotional states are nuanced.

WHAT IS RoBERTa?
  RoBERTa (Robustly Optimized BERT Pretraining Approach) is BERT trained with:
  - More data (160GB vs 16GB)
  - Dynamic masking (different tokens masked each epoch)
  - No next-sentence prediction objective
  - Larger batch sizes
  Result: it consistently outperforms BERT on classification tasks by 2-5%.

FINE-TUNING STRATEGY:
  1. Load pretrained RoBERTa weights (already knows English)
  2. Replace the final classification head with a 28-class sigmoid layer
  3. Train only the last 3 transformer layers + new head (parameter efficient)
  4. Second pass: domain adaptation on child language samples

RUNNING THIS:
  - Google Colab (free T4 GPU): ~45 minutes
  - Command: python train_emotion.py --epochs 3 --batch_size 16
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

# HuggingFace ecosystem
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)
import evaluate
from huggingface_hub import login

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# All hyperparameters in one place so you can tune without hunting through code
# ─────────────────────────────────────────────────────────────────────────────

CONFIG = {
    # Model: roberta-base is the sweet spot — large is overkill for 28-class
    "model_name": "roberta-base",

    # GoEmotion has 28 labels in "simplified" format (vs 27 raw categories)
    # "simplified" merges some fine-grained emotions and adds "neutral"
    "dataset_name": "google-research-datasets/go_emotions",
    "dataset_config": "simplified",  # options: "raw", "simplified"
    "num_labels": 28,

    # Training hyperparameters — tuned for GoEmotion on T4 GPU
    "learning_rate": 2e-5,       # Standard for fine-tuning transformers
    "num_epochs": 3,             # 3 is usually enough; 5 can overfit
    "batch_size": 16,            # Fits in 16GB VRAM. Use 8 if OOM.
    "max_length": 128,           # Max tokens per input. GoEmotion avg is 52.
    "warmup_ratio": 0.1,         # 10% of steps used for LR warmup
    "weight_decay": 0.01,        # L2 regularization to prevent overfitting
    "threshold": 0.3,            # Sigmoid threshold for multi-label prediction

    # Output paths
    "output_dir": "./emotion_model",
    "hub_model_id": None,        # Set to "your-username/wisegpt-emotion" to push
}

# The 28 GoEmotion labels in order (index = label ID)
EMOTION_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval",
    "caring", "confusion", "curiosity", "desire", "disappointment",
    "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness",
    "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral"
]

# Mapping to your original 7-emotion system (for backward compatibility)
# This allows the new model to talk to the old handlers
EMOTION_TO_SIMPLE = {
    "joy": "happy", "amusement": "happy", "approval": "happy",
    "admiration": "happy", "gratitude": "happy", "love": "happy",
    "excitement": "excited", "desire": "excited", "optimism": "excited",
    "pride": "excited", "relief": "excited",
    "anger": "angry", "annoyance": "angry", "disapproval": "angry",
    "disgust": "angry",
    "sadness": "sad", "grief": "sad", "remorse": "sad",
    "disappointment": "disappointed",
    "surprise": "surprised", "realization": "surprised",
    "fear": "surprised", "confusion": "surprised",
    "neutral": "neutral", "curiosity": "neutral",
    "caring": "neutral", "nervousness": "neutral", "embarrassment": "neutral",
}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def load_and_prepare_data(tokenizer, max_length: int):
    """
    Load GoEmotion and tokenize it.

    HOW MULTI-LABEL ENCODING WORKS:
    GoEmotion stores labels as a list of integers, e.g., [3, 17] meaning
    "annoyance" and "joy" are both present. We convert this to a binary
    vector of length 28, e.g., [0,0,0,1,...,1,...,0].
    This is called a "multi-hot" encoding.

    WHY SIGMOID NOT SOFTMAX:
    Softmax forces outputs to sum to 1.0 (mutually exclusive).
    Sigmoid applies independently to each class (non-exclusive).
    For multi-label classification, always use sigmoid + BCELoss.
    """
    print("Loading GoEmotion dataset from HuggingFace Hub...")
    dataset = load_dataset(
        CONFIG["dataset_name"],
        CONFIG["dataset_config"],
        trust_remote_code=True
    )

    def preprocess(batch):
        # Tokenize the text
        encoding = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,  # DataCollator handles padding dynamically
        )
        # Convert sparse label list → dense binary vector
        # Example: [3, 17] → [0,0,0,1,0,...,0,1,0,...,0]
        labels = []
        for label_list in batch["labels"]:
            label_vector = [0.0] * CONFIG["num_labels"]
            for label_id in label_list:
                label_vector[label_id] = 1.0
            labels.append(label_vector)

        encoding["labels"] = labels
        return encoding

    # Apply tokenization to all splits
    tokenized = dataset.map(
        preprocess,
        batched=True,
        remove_columns=["text", "id"],  # Keep only tensors
    )

    print(f"  Train: {len(tokenized['train'])} samples")
    print(f"  Val:   {len(tokenized['validation'])} samples")
    print(f"  Test:  {len(tokenized['test'])} samples")

    return tokenized


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: METRICS
# ─────────────────────────────────────────────────────────────────────────────

def build_compute_metrics(threshold: float = 0.3):
    """
    Build the metrics function for the HuggingFace Trainer.

    METRICS EXPLAINED:
    - Macro F1: Average F1 score across all 28 classes, treating each equally.
      Good for imbalanced datasets (GoEmotion has far more "neutral" than "grief").
    - Micro F1: Aggregate TP/FP/FN across all classes.
      Biased toward frequent classes but good for overall accuracy.
    - Hamming Loss: Fraction of labels that are incorrectly predicted.
      Lower is better. Perfect model = 0.0.

    WHY 0.3 THRESHOLD?
    After sigmoid, each output is between 0-1. We predict label=1 if output>0.3.
    0.5 is the default but multi-label tasks often use 0.3 to increase recall —
    in emotional AI we want to capture subtle emotions, not miss them.
    """
    metric = evaluate.load("f1", config_name="multilabel")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        # Apply sigmoid to convert raw scores to probabilities
        probs = torch.sigmoid(torch.tensor(logits)).numpy()
        # Apply threshold
        predictions = (probs >= threshold).astype(int)
        labels_int = labels.astype(int)

        # Macro F1 (equal weight per class)
        macro_f1 = metric.compute(
            predictions=predictions,
            references=labels_int,
            average="macro"
        )["f1"]

        # Micro F1 (aggregate)
        micro_f1 = metric.compute(
            predictions=predictions,
            references=labels_int,
            average="micro"
        )["f1"]

        # Hamming loss: fraction of labels wrongly predicted
        hamming = float(np.mean(predictions != labels_int))

        return {
            "macro_f1": round(macro_f1, 4),
            "micro_f1": round(micro_f1, 4),
            "hamming_loss": round(hamming, 4),
        }

    return compute_metrics


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: MODEL SETUP WITH FROZEN LAYERS
# ─────────────────────────────────────────────────────────────────────────────

def build_model(freeze_base_layers: bool = True):
    """
    Build RoBERTa for multi-label classification.

    PARAMETER EFFICIENT FINE-TUNING:
    RoBERTa-base has 12 transformer layers. If you train all of them,
    you risk catastrophic forgetting (losing the language understanding
    you got for free). Instead:
    - Freeze layers 0-8 (keep their weights fixed)
    - Train only layers 9-11 + the new classification head

    This reduces trainable parameters from 125M to ~25M.
    Faster training, less overfitting, same performance on most tasks.

    TECHNICAL NOTE about problem_type:
    Setting problem_type="multi_label_classification" makes HuggingFace
    automatically use BCEWithLogitsLoss instead of CrossEntropyLoss.
    BCEWithLogitsLoss = sigmoid + binary cross entropy, which is correct
    for multi-label problems.
    """
    print(f"Loading {CONFIG['model_name']} for multi-label classification...")

    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["model_name"],
        num_labels=CONFIG["num_labels"],
        problem_type="multi_label_classification",  # Critical for multi-label
        id2label={i: label for i, label in enumerate(EMOTION_LABELS)},
        label2id={label: i for i, label in enumerate(EMOTION_LABELS)},
    )

    if freeze_base_layers:
        # Freeze embeddings and first 9 transformer layers
        # Only fine-tune the last 3 layers + classification head
        frozen_params = 0
        trainable_params = 0

        for name, param in model.named_parameters():
            # Check if this parameter is in layers 0-8
            should_freeze = False
            if "embeddings" in name:
                should_freeze = True
            else:
                for i in range(9):  # Freeze layers 0 through 8
                    if f"layer.{i}." in name:
                        should_freeze = True
                        break

            if should_freeze:
                param.requires_grad = False
                frozen_params += param.numel()
            else:
                trainable_params += param.numel()

        print(f"  Frozen params:    {frozen_params:,}")
        print(f"  Trainable params: {trainable_params:,}")
        print(f"  ({100 * trainable_params / (frozen_params + trainable_params):.1f}% of params will be trained)")

    return model


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    """
    Full training pipeline.

    TRAINING ARGUMENT EXPLANATIONS:
    - evaluation_strategy="epoch": evaluate after every epoch (not every step)
    - save_strategy="epoch": save checkpoint after every epoch
    - load_best_model_at_end=True: after training, load the epoch with best val F1
    - fp16=True: mixed precision training — uses float16 for forward pass,
      float32 for gradient accumulation. Doubles throughput on modern GPUs.
    - dataloader_num_workers=4: load data in parallel using 4 CPU cores
    - gradient_accumulation_steps=2: accumulate gradients over 2 batches before
      updating weights. Effective batch size = 16 * 2 = 32.
    """
    print("\n" + "=" * 60)
    print("PHASE 1: EMOTION MODEL FINE-TUNING")
    print("=" * 60)

    # Load tokenizer (same tokenizer as the pretrained model)
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Load and tokenize data
    tokenized_data = load_and_prepare_data(tokenizer, CONFIG["max_length"])

    # Build model
    model = build_model(freeze_base_layers=True)

    # Build metrics function
    compute_metrics = build_compute_metrics(threshold=CONFIG["threshold"])

    # Configure training
    training_args = TrainingArguments(
        output_dir=CONFIG["output_dir"],

        # Evaluation & checkpointing
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,

        # Hyperparameters
        learning_rate=CONFIG["learning_rate"],
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        warmup_ratio=CONFIG["warmup_ratio"],
        weight_decay=CONFIG["weight_decay"],
        gradient_accumulation_steps=2,  # Effective batch = batch_size * 2

        # Performance
        fp16=torch.cuda.is_available(),  # Mixed precision on GPU only
        dataloader_num_workers=4,

        # Logging
        logging_dir="./logs",
        logging_steps=100,
        report_to=["tensorboard"],  # pip install tensorboard to use

        # Push to Hub (optional)
        push_to_hub=CONFIG["hub_model_id"] is not None,
        hub_model_id=CONFIG["hub_model_id"],
    )

    # Build the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_data["train"],
        eval_dataset=tokenized_data["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[
            # Stop early if val macro_f1 doesn't improve for 2 epochs
            EarlyStoppingCallback(early_stopping_patience=2)
        ],
    )

    print("\nStarting training...")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size} (effective: {args.batch_size * 2})")
    print(f"  Device: {'CUDA' if torch.cuda.is_available() else 'CPU (slow!)'}")
    print()

    train_result = trainer.train()

    # Save final model + tokenizer
    trainer.save_model()
    tokenizer.save_pretrained(CONFIG["output_dir"])

    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = trainer.evaluate(tokenized_data["test"])
    trainer.log_metrics("test", test_results)
    trainer.save_metrics("test", test_results)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print(f"  Macro F1: {test_results.get('eval_macro_f1', 'N/A'):.4f}")
    print(f"  Micro F1: {test_results.get('eval_micro_f1', 'N/A'):.4f}")
    print(f"  Model saved to: {CONFIG['output_dir']}")
    print("=" * 60)

    # Push to HuggingFace Hub if configured
    if CONFIG["hub_model_id"]:
        print(f"\nPushing model to HuggingFace Hub: {CONFIG['hub_model_id']}")
        trainer.push_to_hub()

    return model, tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: DOMAIN ADAPTATION (the secret sauce)
# ─────────────────────────────────────────────────────────────────────────────

def create_child_language_samples() -> List[Dict]:
    """
    Domain adaptation dataset: examples of children's emotional language.

    WHY THIS EXISTS:
    GoEmotion is trained on Reddit comments from adults. Children use
    different vocabulary, shorter sentences, and express emotions differently.
    Adding just 200-500 labeled examples of child language significantly
    improves performance on our target domain.

    HOW TO GENERATE MORE:
    Use Claude API to generate diverse examples:
    "Generate 20 examples of how an 8-year-old might express [emotion]"
    Then manually review and label them. This is called 'synthetic data generation'
    and is a standard technique in production ML systems.

    LABEL FORMAT: matches GoEmotion indices (see EMOTION_LABELS list above)
    """
    samples = [
        # Joy (index 17)
        {"text": "I got a puppy today it's the best day ever!!!", "labels": [17]},
        {"text": "We won the soccer game and I scored the winning goal!", "labels": [13, 17]},  # excitement + joy
        {"text": "My birthday cake had sprinkles and it was SO YUMMY", "labels": [17]},

        # Sadness (index 25)
        {"text": "My best friend moved away and now I sit alone at lunch", "labels": [25]},
        {"text": "I dropped my ice cream on the ground and it melted", "labels": [25, 9]},  # sadness + disappointment
        {"text": "Nobody came to my party", "labels": [25, 9]},

        # Anger (index 2)
        {"text": "My brother broke my Lego castle that I spent all day building!!", "labels": [2, 3]},
        {"text": "It's not fair she got a bigger piece of cake than me", "labels": [2, 3]},

        # Fear (index 14)
        {"text": "I have to give a presentation in front of the whole class tomorrow", "labels": [14, 19]},  # fear + nervousness
        {"text": "There was a really loud thunder last night and I couldn't sleep", "labels": [14]},

        # Excitement (index 13)
        {"text": "We're going to Disney World next week I can't wait!!", "labels": [13, 17]},
        {"text": "I'm getting my first bike tomorrow!", "labels": [13]},

        # Confused (index 6)
        {"text": "I don't understand why the answer is 7 and not 8", "labels": [6]},
        {"text": "My teacher explained it but I still don't get it", "labels": [6, 9]},

        # Neutral requests
        {"text": "Can you tell me a story about a dragon?", "labels": [27]},
        {"text": "How do birds know where to fly in winter?", "labels": [7]},  # curiosity

        # Caring / empathy (index 5)
        {"text": "I shared my lunch with Tommy because he forgot his", "labels": [5, 15]},

        # Disappointment (index 9)
        {"text": "I studied so hard for the test but I still got a C", "labels": [9, 25]},
        {"text": "The zoo was closed when we got there", "labels": [9]},

        # Surprise (index 26)
        {"text": "I didn't know grandma was going to be at my recital!", "labels": [26, 17]},

        # Embarrassment (index 12)
        {"text": "I tripped in front of everyone at the school play", "labels": [12]},
        {"text": "I got the wrong answer when the teacher called on me", "labels": [12, 14]},

        # Gratitude (index 15)
        {"text": "Thank you so much for helping me with my homework", "labels": [15]},

        # Admiration (index 0)
        {"text": "My dad can fix anything, he's the best", "labels": [0, 15]},
    ]
    return samples


def domain_adapt(base_model_path: str, tokenizer_path: str):
    """
    Fine-tune the already-fine-tuned model on child language samples.

    This is a second, much shorter training pass with:
    - Very low learning rate (don't overwrite GoEmotion knowledge)
    - Only the classification head trained (freeze ALL base layers)
    - Small number of epochs (5-10, not 3 full GoEmotion epochs)
    """
    print("\n" + "=" * 60)
    print("DOMAIN ADAPTATION: Child Language")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = AutoModelForSequenceClassification.from_pretrained(base_model_path)

    # Freeze EVERYTHING except the classification head
    for name, param in model.named_parameters():
        if "classifier" not in name:
            param.requires_grad = False

    samples = create_child_language_samples()
    print(f"  Adapting on {len(samples)} child language examples")

    # Convert to HuggingFace Dataset
    texts = [s["text"] for s in samples]
    raw_labels = [s["labels"] for s in samples]

    # Tokenize
    encodings = tokenizer(texts, truncation=True, max_length=128, padding=True)

    # Convert to multi-hot
    label_vectors = []
    for label_list in raw_labels:
        v = [0.0] * CONFIG["num_labels"]
        for l in label_list:
            v[l] = 1.0
        label_vectors.append(v)

    # Build a simple PyTorch Dataset
    class ChildDataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    dataset = ChildDataset(encodings, label_vectors)

    adapt_args = TrainingArguments(
        output_dir=base_model_path + "_adapted",
        num_train_epochs=10,
        per_device_train_batch_size=8,
        learning_rate=5e-6,      # Very low — just nudge, don't overwrite
        weight_decay=0.01,
        no_cuda=not torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="no",      # Don't checkpoint during adaptation
    )

    trainer = Trainer(
        model=model,
        args=adapt_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(base_model_path + "_adapted")

    print(f"  Adapted model saved to: {base_model_path}_adapted")


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE UTILITY
# Used by the Emotion Agent in Phase 2
# ─────────────────────────────────────────────────────────────────────────────

class EmotionPredictor:
    """
    Production-ready wrapper around the fine-tuned model.
    Used directly by EmotionAgent in agents/emotion_agent.py

    DESIGN DECISIONS:
    - Loads model once at startup (not per-request) — critical for latency
    - Returns both raw 28-class predictions AND simplified 7-class for compatibility
    - Confidence scores allow the orchestrator to make routing decisions
      (e.g., if confidence < 0.4, ask safety agent to be more conservative)
    """

    def __init__(self, model_path: str, threshold: float = 0.3):
        print(f"Loading emotion model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()  # Disable dropout for inference
        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"  Model loaded on {self.device}")

    @torch.no_grad()  # Disable gradient computation for inference (2x faster)
    def predict(self, text: str) -> Dict:
        """
        Predict emotions from text.

        Returns:
            {
                "primary_emotion": "joy",           # Simple 7-class label
                "detailed_emotions": ["joy", "admiration"],  # All detected
                "confidence": 0.87,                 # Confidence in primary
                "all_scores": {"joy": 0.87, "anger": 0.02, ...}  # Full scores
            }
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
        ).to(self.device)

        outputs = self.model(**inputs)
        probs = torch.sigmoid(outputs.logits).squeeze().cpu().numpy()

        # Get all emotions above threshold
        detected = []
        scores = {}
        for i, (label, score) in enumerate(zip(EMOTION_LABELS, probs)):
            scores[label] = round(float(score), 3)
            if score >= self.threshold:
                detected.append((label, float(score)))

        # Sort by confidence
        detected.sort(key=lambda x: x[1], reverse=True)

        if not detected:
            # Fallback: take the highest scoring label
            best_idx = int(np.argmax(probs))
            detected = [(EMOTION_LABELS[best_idx], float(probs[best_idx]))]

        primary_label = detected[0][0]
        primary_confidence = detected[0][1]
        primary_simple = EMOTION_TO_SIMPLE.get(primary_label, "neutral")

        return {
            "primary_emotion": primary_simple,        # For legacy compatibility
            "primary_detailed": primary_label,         # GoEmotion label
            "detailed_emotions": [d[0] for d in detected],
            "confidence": round(primary_confidence, 3),
            "all_scores": scores,
        }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune RoBERTa on GoEmotion")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--hub_model_id", type=str, default=None,
                        help="e.g. 'your-username/wisegpt-emotion'")
    parser.add_argument("--domain_adapt", action="store_true",
                        help="Run domain adaptation after main training")
    parser.add_argument("--hf_token", type=str, default=None,
                        help="HuggingFace token for pushing to Hub")
    args = parser.parse_args()

    if args.hub_model_id:
        CONFIG["hub_model_id"] = args.hub_model_id
        if args.hf_token:
            login(token=args.hf_token)

    # Main fine-tuning
    model, tokenizer = train(args)

    # Optional: domain adaptation on child language
    if args.domain_adapt:
        domain_adapt(CONFIG["output_dir"], CONFIG["output_dir"])

    # Quick inference test
    print("\nRunning inference test...")
    predictor = EmotionPredictor(
        CONFIG["output_dir"] + ("_adapted" if args.domain_adapt else "")
    )
    test_sentences = [
        "I got a puppy today it's the best day ever!!!",
        "My best friend moved away and now I sit alone at lunch",
        "I don't understand why the answer is 7 and not 8",
        "We're going to Disney World next week!!",
    ]
    for sentence in test_sentences:
        result = predictor.predict(sentence)
        print(f"  '{sentence[:50]}...'")
        print(f"    → {result['primary_emotion']} ({result['confidence']:.0%} confidence)")
        print(f"    → detailed: {result['detailed_emotions']}")
