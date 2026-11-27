"""
═══════════════════════════════════════════════════════════════════════════════
CHILD UI — Gradio Interface with Streaming and Emotion Badge
═══════════════════════════════════════════════════════════════════════════════

TWO WAYS TO USE THIS:
1. Standalone (connects to the FastAPI backend):
   python ui/gradio_app.py
   Then open http://localhost:7860

2. Embedded (calls the graph directly, no backend needed for dev):
   Set USE_DIRECT=True below

THE INTERFACE:
- Left panel: chat window with streaming responses
- Right panel: emotion badge + intent + last memories retrieved
- Below: parent dashboard link (shows emotion trend graph)
═══════════════════════════════════════════════════════════════════════════════
"""

import os
import uuid
import json
import gradio as gr
import httpx

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
USE_DIRECT = os.environ.get("USE_DIRECT", "false").lower() == "true"

# Emotion → emoji + color mapping
EMOTION_DISPLAY = {
    "happy": {"emoji": "😊", "color": "#22c55e", "label": "Happy"},
    "excited": {"emoji": "⭐", "color": "#f59e0b", "label": "Excited"},
    "sad": {"emoji": "😢", "color": "#3b82f6", "label": "Sad"},
    "angry": {"emoji": "😤", "color": "#ef4444", "label": "Angry"},
    "disappointed": {"emoji": "😔", "color": "#8b5cf6", "label": "Disappointed"},
    "surprised": {"emoji": "😮", "color": "#06b6d4", "label": "Surprised"},
    "neutral": {"emoji": "😐", "color": "#6b7280", "label": "Neutral"},
}


# ─────────────────────────────────────────────────────────────────────────────
# STATE
# ─────────────────────────────────────────────────────────────────────────────

session_state = {}

def get_or_create_session(child_id: str) -> str:
    """Get existing session or create a new one."""
    if child_id not in session_state:
        session_state[child_id] = {
            "session_id": str(uuid.uuid4()),
            "turn_count": 0,
        }
    return session_state[child_id]["session_id"]


# ─────────────────────────────────────────────────────────────────────────────
# CHAT FUNCTION (streaming)
# ─────────────────────────────────────────────────────────────────────────────

def chat_with_wisegpt(message: str, history: list, child_id: str):
    """
    Gradio chat function with streaming support.

    This is a GENERATOR function — it yields partial responses.
    Gradio displays each yielded value in the chat window,
    creating the streaming effect.

    GRADIO STREAMING PATTERN:
    def respond(message, history):
        response_so_far = ""
        for token in stream():
            response_so_far += token
            yield response_so_far  # Update the UI each time
    """
    if not message.strip():
        return

    session_id = get_or_create_session(child_id or "demo")
    response_text = ""
    emotion_info = {"emotion": "neutral", "intent": "casual"}

    if USE_DIRECT:
        # Direct mode: call the graph without the HTTP server
        from agents.state import ChildProfile, ChatRequest
        from graph.agent_graph import run_conversation

        try:
            profile = ChildProfile.from_profile_txt("profile.txt")
        except Exception:
            # Demo profile if file not found
            from agents.state import ChildProfile
            profile = ChildProfile(
                child_id="demo",
                first_name="Demo", last_name="User", nickname="Demo",
                age=9, gender="unknown",
                personality_traits="curious and friendly",
                interests="games, animals, stories",
                favorite_things="blue, dogs",
                strengths="creativity", weaknesses="",
                parent_instructions="Be kind and educational.",
            )

        history_msgs = []
        for human, assistant in history:
            history_msgs.append({"role": "user", "content": human})
            history_msgs.append({"role": "assistant", "content": assistant})

        initial_state = {
            "session_id": session_id,
            "user_message": message,
            "child_profile": profile,
            "chat_history": history_msgs,
            "emotion_result": None,
            "intent_result": None,
            "safety_result": None,
            "memory_result": None,
            "response": None,
            "response_type": None,
            "turn_number": len(history),
            "timestamp": "",
            "agent_trace": [],
            "total_latency_ms": None,
        }

        final_state = run_conversation(initial_state)
        response_text = final_state.get("response", "I'm sorry, something went wrong.")

        if final_state.get("emotion_result"):
            emotion_info["emotion"] = final_state["emotion_result"].primary_emotion
        if final_state.get("intent_result"):
            emotion_info["intent"] = final_state["intent_result"].intent

        yield response_text

    else:
        # API mode: connect to the FastAPI backend with streaming
        try:
            with httpx.stream(
                "POST",
                f"{API_BASE_URL}/chat/stream",
                json={
                    "session_id": session_id,
                    "message": message,
                    "child_id": child_id or "demo",
                },
                timeout=30.0,
            ) as response:
                for line in response.iter_lines():
                    if line.startswith("data: "):
                        try:
                            data = json.loads(line[6:])
                            if "token" in data:
                                response_text += data["token"]
                                yield response_text
                            elif data.get("done"):
                                emotion_info["emotion"] = data.get("emotion", "neutral")
                        except json.JSONDecodeError:
                            pass

        except httpx.ConnectError:
            yield (
                "⚠️ Cannot connect to the API server. "
                f"Please make sure the server is running at {API_BASE_URL}\n\n"
                "To start it: `python -m uvicorn api.main:app --reload`"
            )


# ─────────────────────────────────────────────────────────────────────────────
# GRADIO UI
# ─────────────────────────────────────────────────────────────────────────────

def create_ui():
    with gr.Blocks(
        title="WiseOldGPT",
        theme=gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="blue",
        ),
        css="""
        .emotion-badge {
            font-size: 1.4em;
            padding: 8px 16px;
            border-radius: 20px;
            display: inline-block;
        }
        .title { font-size: 1.8em; font-weight: bold; }
        """,
    ) as demo:

        gr.Markdown("# 🦉 WiseOldGPT — Multi-Agent Edition")
        gr.Markdown("*A wise, caring companion for school-age children*")

        with gr.Row():
            with gr.Column(scale=3):
                # Main chat interface
                chatbot = gr.Chatbot(
                    label="Chat with WiseOldGPT",
                    height=500,
                    avatar_images=(None, "https://i.imgur.com/7yVmLDX.png"),
                    bubble_full_width=False,
                )

                with gr.Row():
                    message_input = gr.Textbox(
                        placeholder="Type your message here...",
                        label="",
                        scale=8,
                        container=False,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

            with gr.Column(scale=1):
                # Status panel
                gr.Markdown("### Current Status")

                child_id_input = gr.Textbox(
                    label="Child ID",
                    value="demo",
                    info="Matches a profile in the profiles/ directory"
                )

                emotion_display = gr.HTML(
                    value='<div style="text-align:center;padding:20px;border-radius:12px;background:#f3f4f6;">😐 Neutral</div>',
                    label="Detected Emotion",
                )

                intent_display = gr.Textbox(
                    label="Conversation Intent",
                    value="casual",
                    interactive=False,
                )

                gr.Markdown("---")
                gr.Markdown("### Parent Dashboard")
                dashboard_link = gr.HTML(
                    f'<a href="{API_BASE_URL}/dashboard/demo/emotions" target="_blank" '
                    f'style="color:#7c3aed">View emotion trend →</a>'
                )

                gr.Markdown("### API Docs")
                gr.HTML(
                    f'<a href="{API_BASE_URL}/docs" target="_blank" '
                    f'style="color:#7c3aed">View OpenAPI docs →</a>'
                )

        # Example messages
        gr.Examples(
            examples=[
                ["Tell me a story about a brave animal!"],
                ["I had a really bad day at school today..."],
                ["Can you help me understand fractions?"],
                ["My friend said something mean to me"],
                ["I'm SO excited for my birthday next week!!!"],
            ],
            inputs=message_input,
            label="Example messages",
        )

        # ── Event Handlers ─────────────────────────────────────────────────

        def user_submit(message, history, child_id):
            """Called when the user sends a message."""
            if not message.strip():
                return "", history

            # Add user message to history immediately
            history = history + [[message, None]]
            return "", history

        def bot_respond(history, child_id):
            """Called to generate the bot response. Supports streaming."""
            if not history or history[-1][1] is not None:
                return history

            user_message = history[-1][0]

            # Stream the response
            for partial_response in chat_with_wisegpt(user_message, history[:-1], child_id):
                history[-1][1] = partial_response
                yield history

        # Wire up the UI
        message_input.submit(
            user_submit,
            inputs=[message_input, chatbot, child_id_input],
            outputs=[message_input, chatbot],
        ).then(
            bot_respond,
            inputs=[chatbot, child_id_input],
            outputs=[chatbot],
        )

        send_btn.click(
            user_submit,
            inputs=[message_input, chatbot, child_id_input],
            outputs=[message_input, chatbot],
        ).then(
            bot_respond,
            inputs=[chatbot, child_id_input],
            outputs=[chatbot],
        )

    return demo


if __name__ == "__main__":
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,  # Set to True to get a public URL (for demos)
    )
