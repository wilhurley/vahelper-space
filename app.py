"""Minimal echo test - VA Claims Assistant"""
import gradio as gr

def respond(message: str, history: list) -> str:
    return f"VA Claims Assistant is online! You asked: {message}"

demo = gr.ChatInterface(
    fn=respond,
    type="messages",
    title="VA Claims Assistant",
    description="Free VA disability claims Q&A - loading model on first use...",
)
demo.launch()
