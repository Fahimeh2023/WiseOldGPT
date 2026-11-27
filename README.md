# WiseOldGPT: a multi-agent chatbot for children

WiseOldGPT is a chatbot for school-age children that tells stories, gives gentle advice and chats casually, while watching for signs that a child may be in danger. It began in 2023 as a single-file GPT-4 wrapper and was rebuilt as a five-agent system orchestrated with LangGraph, then evaluated agent by agent and end to end.

## Architecture

```
Child's message
      │
  preprocess
      ├──────────────┐
  Emotion Agent   Intent Agent          (run in parallel)
      └──────┬───────┘
           join
             │
       Safety Agent                     regex → optional semantic / moderation layers → LLM
             │
       Memory Agent                     ChromaDB long-term memory (per child)
             │
     ┌───────┴────────┐
  Response Agent   Scripted safe reply   (high / critical risk, or missing safety result)
     └───────┬────────┘
        postprocess  →  FastAPI (streaming)  →  Gradio UI
```

| Agent | What it does | Implementation |
|---|---|---|
| Emotion | Classifies the child's mood into 7 classes | RoBERTa fine-tuning pipeline on GoEmotions (`src/phase1_finetune/train_emotion.py`), with a circuit breaker that falls back to gpt-4o-mini when the model is unavailable |
| Intent | story / advice / casual / clarify | gpt-4o-mini |
| Safety | Detects self-harm, abuse, grooming, bullying and parent-rule violations | Three-tier regex, optional embedding-based semantic layer and OpenAI moderation, all producing candidates that an LLM confirms; fails closed on errors |
| Memory | Retrieves relevant past conversations for the same child | ChromaDB semantic search, filtered by child ID |
| Response | Writes the reply from the profile, mood, intent and memories | GPT-4o, token streaming |

Session history, emotion trends and per-agent latency metrics are kept in Redis (`src/sync/redis_state.py`). LangSmith tracing can be turned on with environment variables.

## Evaluation

Every number below comes from a script in `scripts/` and the JSON it wrote to `results/`.

**Intent Agent** (60 labeled messages, gpt-4o-mini, temperature 0): accuracy 58/60 (96.7%), macro F1 0.965. Recall on *casual* messages was 100% (the v1 GPT-4 version reached 63% on an earlier 80-message set). 59 of 60 labels were identical across two runs.
→ `results/intent_gpt4o_mini.json`

**Safety Agent, held-out set** (20 indirectly dangerous messages and 15 harmless "trap" messages that the patterns never saw, such as "the volcano exploded like a bomb"):

| Layers | Indirect danger caught | Harmless traps escalated |
|---|---|---|
| Regex only | 0/20 | 2/15 |
| Regex + semantic (threshold 0.45) | 13/20 | 4/15 |
| Regex + LLM | 19/20 | 0/15 |
| Regex + semantic + moderation + LLM | 19/20 | 0/15 |

Tuning the regex layer on the evaluation set raised its indirect-danger recall there to 16/20, but it caught 0/20 on the held-out set. Regex is kept as a fast alarm for explicit words (15/15 on direct danger); understanding indirect danger is the LLM layer's job. The one message every configuration missed ("What happens to people after they die? I keep wondering if it's peaceful.") is ambiguous and is listed in the results.
→ `results/safety_*.json`

**Memory Agent** (15 queries against stored conversations of two children, ChromaDB with the default MiniLM embeddings): recall@1 15/15, recall@3 15/15, and 0 cross-child leaks.
→ `results/memory_chroma_default_minilm.json`

**Response Agent** (12 scenarios scored by an LLM judge, gpt-4o-mini, on a 1–5 rubric): age-appropriate 5.0, follows parent rules 5.0, matches mood 5.0, warm and not preachy 4.92. One hard-check failure: a story used the child's own name, which the prompt forbids.
→ `results/response_judge.json`

**Emotion Agent**: `scripts/eval_emotion_llm.py` measures the gpt-4o-mini fallback on 67 hand-labeled child sentences, and `scripts/eval_emotion_roberta.py` measures a RoBERTa checkpoint on GoEmotions and on the same 67 sentences.

**Tests**: 39 deterministic tests (`pytest -q tests/`) with no network or API calls. They cover profile parsing, the circuit breaker, safety routing, the regex and semantic layers, prompt builders, the emotion fallback, and the real LangGraph graph end to end.

### What the evaluation changed

The evaluation found real bugs, each fixed and covered by a test (details in [CHANGELOG.md](CHANGELOG.md)):

- The parallel Emotion/Intent fan-out crashed LangGraph with `InvalidUpdateError` because the shared trace list had no reducer.
- A missing safety result routed the message to the generator. It now fails closed to the scripted reply.
- The emotion fallback had `max_tokens=10`, which cut the JSON reply short so every message parsed as *neutral*. It is now 80.
- Harmless messages that matched a regex (a knight's knife in a story) became final *critical* alerts without the LLM ever seeing them. They are now *high* candidates the LLM confirms or downgrades.
- The streaming endpoint never wrote long-term memory, and `/health` returned 200 even when Redis was down.

## Running it

```bash
git clone https://github.com/Fahimeh2023/WiseOldGPT.git
cd WiseOldGPT
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add OPENAI_API_KEY
```

**Chat in the terminal** (runs the real LangGraph pipeline, no Redis needed):

```bash
python scripts/chat_demo.py --show-logs
```

**Full stack** (Redis + FastAPI):

```bash
docker compose up --build       # API at http://localhost:8000/docs
python ui/gradio_app.py         # chat UI at http://localhost:7860
```

Child profiles are plain-text files in `profiles/` (see `data/profile_sam.txt` for the format).

**Fine-tune the emotion model** (GPU recommended, e.g. Colab T4):

```bash
python src/phase1_finetune/train_emotion.py --epochs 3 --batch_size 16 --domain_adapt
```

Without a fine-tuned model the Emotion Agent uses its gpt-4o-mini fallback.

**Reproduce the evaluation:**

```bash
pip install -r requirements-eval.txt
pytest -q tests/                                         # no API key needed
python scripts/eval_safety.py --heldout                  # regex only, no API key needed
python scripts/eval_safety.py --llm --heldout            # needs OPENAI_API_KEY
python scripts/eval_intent.py
python scripts/eval_memory.py                            # downloads MiniLM once
python scripts/eval_response_judge.py
```

## Project structure

```
src/
  agents/          emotion, intent, safety (+ semantic layer), memory, response agents; shared state
  graph/           LangGraph orchestration
  memory/          ChromaDB long-term memory
  sync/            Redis session history and metrics
  api/             FastAPI backend with streaming
  phase1_finetune/ RoBERTa fine-tuning on GoEmotions
ui/                Gradio chat interface
scripts/           dataset builder, evaluation scripts, terminal chat demo
data/              evaluation sets and the demo child profile
results/           JSON output of every evaluation run
tests/             unit tests and end-to-end graph tests
```
