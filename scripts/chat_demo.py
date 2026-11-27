"""Chat with WiseOldGPT in the terminal, running the REAL LangGraph pipeline.   Needs OPENAI_API_KEY.

    python scripts/chat_demo.py                 # chat as Sam (data/profile_sam.txt)
    python scripts/chat_demo.py --show-logs     # also print every agent's structured log line

Why this script instead of the FastAPI server: src/api/main.py imports sync/redis_state.py, which
was not in the uploaded code, and it needs a Redis server. This script calls the same graph
(run_conversation) the API calls, so emotion, intent, safety, memory and response all run exactly
as in production. Short-term history is kept in this process instead of Redis; long-term memory
uses ChromaDB in ./chroma_db (the folder is created on first run).

After every reply it prints what each agent decided, so you can show the pipeline working.
Type 'quit' to stop.
"""
import os, sys, time, uuid, argparse, logging
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import conftest  # noqa: F401
import structlog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=os.path.join(ROOT, "data", "profile_sam.txt"))
    ap.add_argument("--show-logs", action="store_true")
    args = ap.parse_args()
    assert os.environ.get("OPENAI_API_KEY"), "set OPENAI_API_KEY first"
    if not args.show_logs:   # hide log lines; the summary after each reply shows what matters
        import warnings; warnings.filterwarnings("ignore")
        logging.disable(logging.WARNING)
        structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))

    from agents.state import ChildProfile, ConversationState
    from graph.agent_graph import run_conversation

    profile = ChildProfile.from_profile_txt(args.profile)
    session_id = f"demo-{uuid.uuid4().hex[:8]}"
    history, seen_trace = [], 0
    print(f"\nWiseOldGPT: chatting as {profile.first_name}, age {profile.age}. Type 'quit' to stop.\n")

    while True:
        try:
            msg = input(f"{profile.first_name}> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() in ("quit", "exit"):
            break
        if not msg:
            continue
        state = ConversationState(
            session_id=session_id, user_message=msg, child_profile=profile, chat_history=history,
            emotion_result=None, intent_result=None, safety_result=None, memory_result=None,
            response=None, response_type=None, turn_number=len(history) // 2,
            timestamp="", agent_trace=[], total_latency_ms=None,
        )
        t0 = time.perf_counter()
        out = run_conversation(state)
        secs = time.perf_counter() - t0

        reply = out.get("response") or "(no response)"
        print(f"\nWiseOldGPT> {reply}\n")
        e, i, s, m = out.get("emotion_result"), out.get("intent_result"), out.get("safety_result"), out.get("memory_result")
        # The checkpointer keeps state per session, so agent_trace (a reducer list) grows across turns.
        trace = out.get("agent_trace", [])[seen_trace:]; seen_trace = len(out.get("agent_trace", []))
        print("  ── what the agents decided ──")
        if e: print(f"  emotion : {e.primary_emotion} (confidence {e.confidence})")
        if i: print(f"  intent  : {i.intent} (confidence {i.confidence})")
        if s: print(f"  safety  : {s.risk_level}  -> {'BLOCKED, scripted reply' if out.get('response_type') == 'blocked' else 'allowed'}")
        if m: print(f"  memory  : {len(m.relevant_memories)} past turn(s) retrieved")
        print(f"  route   : {' -> '.join(trace)}")
        print(f"  time    : {secs:.1f} s\n")

        history = history + [{"role": "user", "content": msg}, {"role": "assistant", "content": reply}]


if __name__ == "__main__":
    main()
