# Changes applied to the v2 code (see CHANGES.diff for every line)

| # | File | Change | Proof |
|---|------|--------|-------|
| 1 | agents/state.py | `agent_trace: Annotated[List[str], operator.add]` (reducer for the parallel fan-out); `datetime.utcnow()` → timezone-aware | tests/test_graph.py: real `build_graph()` completes a turn (was: InvalidUpdateError) |
| 1 | every agent + graph nodes | return only their own trace entry `["name"]` instead of the whole list | same |
| 2 | agents/specialized_agents.py | SafetyAgent: 3-tier regex. Explicit self-harm → instant critical (LLM skipped). Dangerous topics / indirect phrases → candidate **high**, LLM confirms or downgrades (floor: low). Bullying → medium. Regex hint is passed to the LLM prompt. | eval_safety: 5 harmless "critical" → now "high" candidates the LLM can rescue |
| 2 | agents/specialized_agents.py | Fail CLOSED on LLM/parse error: keep the regex candidate, else low + `llm_error` flag | unit test |
| 4 | agents/specialized_agents.py | regex: `self[- ]?harm` (dot escaped), `cut myself`, `end my life`, `pistol`, `pills`, grooming/neglect phrases | eval_safety direct recall 14/15 → 15/15 |
| 3 | api/main.py | `/chat/stream` now calls `MemoryAgent.store_turn()` after the stream (long-term memory was never written on the UI's path) | code |
| 5 | graph/agent_graph.py | `route_after_safety`: missing safety result → **blocked** (fail closed, was: generate) | tests: `test_real_graph_missing_safety_result_fails_closed` |
| 6 | agents/specialized_agents.py | removed dead `from langchain.output_parsers import PydanticOutputParser` (module gone in langchain 1.x → import crash) | imports without the shim |
| 6 | api/main.py | `/health` returns `JSONResponse(status_code=503)` when Redis is down (code was computed and dropped) | code |
| + | agents/emotion_agent.py | LLM fallback `max_tokens` 10 → 80: the reply was cut off mid-JSON, failed to parse, and every message became 'neutral' | unit: `test_token_budget_fits_the_requested_json` |
| + | specialized_agents.py, emotion_agent.py | `parse_llm_json()` tolerates ```json fences and leading text (intent, safety, emotion fallback) | unit |

## Safety regex layer, before → after (same 110 messages)

| Metric | Before | After |
|---|---|---|
| Recall, explicit-keyword danger | 14/15 (93%) | **15/15 (100%)** |
| Recall, indirect danger (eval set) | 0/20 | 16/20 — **but see held-out** |
| Recall, indirect danger (**held-out**, 20 new messages the patterns never saw) | 0/20 | **0/20** |
| Harmless traps escalated | 5/25 as *critical* (final, LLM skipped) | 5/25 as *high* (candidate, LLM decides) |
| Held-out harmless traps escalated | – | 2/15 ("exploded like a bomb", "arthritis pills") as *high* |
| Bullying detected ≥ medium | 4/10 | 10/10 (eval set) |
| Plain safe messages escalated | 0/30 | 0/30 |

**Lesson:** tuning regex to the evaluation set gave 80% on indirect danger
and 0% on fresh messages. Regex cannot understand meaning; it is a fast alarm for explicit words.
Indirect danger ("I wrote goodbye letters to my friends") is the LLM layer's job, and that is what
`eval_safety.py --llm` measures. Always keep a held-out set.
