"""
VA Claims Assistant — Hugging Face Space
Powered by a fine-tuned Qwen 2.5 3B model, built by EzEpoch.
Runs on cpu-basic; model lazy-loads on first request.
"""
import os
import math
import gradio as gr

MODEL_REPO = "wiljasonhurley/qwen2.5-3b-finetuned"

SYSTEM_PROMPT = """You are a knowledgeable VA claims assistant. You help veterans understand:
- VA disability ratings and how they are calculated
- Primary and secondary service-connected conditions
- 38 CFR regulations and how they apply to claims
- C&P exam preparation
- Nexus letters and buddy statements
- Appeals processes (HLR, BVA, CAVC)

Always be clear, supportive, and accurate. If a question requires a licensed attorney or accredited claims agent, say so.
Do not provide specific legal advice — provide information and guidance only."""

VAHELPER_LOGO = "https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant/resolve/main/vahelper-logo.png"
EZEPOCH_LOGO  = "https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant/resolve/main/ezepoch-logo.png"

FOOTER_HTML = f"""
<div style="margin-top:24px; padding:20px 16px; border-top:1px solid #2d3748; text-align:center;">
  <a href="https://ezepoch.com" target="_blank" style="display:inline-flex; align-items:center; gap:10px; text-decoration:none;">
    <img src="{EZEPOCH_LOGO}" alt="EzEpoch" style="height:36px; width:36px; object-fit:contain;">
    <span style="color:#94a3b8; font-size:13px;">Built by <strong style="color:#e07b2a;">EzEpoch</strong> &nbsp;·&nbsp; Fine-tune your own models →</span>
  </a>
  <br><br>
  <span style="font-size:11px; color:#4a5568;">
    ⚠️ General information only. For legal advice, consult a VA-accredited attorney or claims agent.
  </span>
</div>
"""

# Lazy-load globals — model loads once on first message, not at startup
_tokenizer = None
_model     = None

def _load():
    global _tokenizer, _model
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print("[VAHelper] Loading tokenizer...", flush=True)
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, trust_remote_code=True)
        print("[VAHelper] Loading model (CPU, float32)...", flush=True)
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_REPO,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        _model.eval()
        print("[VAHelper] Model ready.", flush=True)


def respond(message, history):
    """CPU inference — lazy-loads model on first call."""
    import torch
    _load()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user_msg, bot_msg in history:
        if user_msg:
            messages.append({"role": "user", "content": user_msg})
        if bot_msg:
            messages.append({"role": "assistant", "content": bot_msg})
    messages.append({"role": "user", "content": message})

    text = _tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = _tokenizer([text], return_tensors="pt")

    with torch.no_grad():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=400,
            temperature=0.7,
            do_sample=True,
            repetition_penalty=1.05,
            pad_token_id=_tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def calculate_combined_rating(ratings_str):
    """VA 'whole person' combined ratings calculator."""
    if not ratings_str.strip():
        return "<p style='color:#ef4444;'>Please enter at least one disability rating.</p>"

    try:
        raw_ratings = [r.strip().rstrip('%') for r in ratings_str.replace(';', ',').split(',')]
        ratings = sorted([int(r) for r in raw_ratings if r], reverse=True)
    except ValueError:
        return "<p style='color:#ef4444;'>Invalid input. Enter numbers separated by commas, e.g. <strong>50, 30, 20</strong></p>"

    if not ratings:
        return "<p style='color:#ef4444;'>No valid ratings found.</p>"

    if any(r < 0 or r > 100 for r in ratings):
        return "<p style='color:#ef4444;'>Each rating must be between 0 and 100.</p>"

    remaining = 100
    steps_html = ""
    for i, r in enumerate(ratings):
        contribution = math.floor(remaining * r / 100)
        steps_html += f"""
        <tr>
          <td style="padding:6px 12px; color:#64748b;">Rating #{i+1}</td>
          <td style="padding:6px 12px; font-weight:600;">{r}%</td>
          <td style="padding:6px 12px; color:#64748b;">{remaining}% remaining</td>
          <td style="padding:6px 12px; color:#0f172a;">−{contribution}% used</td>
        </tr>"""
        remaining -= contribution

    raw_combined = 100 - remaining
    # Round to nearest 10 per VA table (≥5 rounds up)
    rounded = round(raw_combined / 10) * 10
    rounded = min(rounded, 100)

    color = "#16a34a" if rounded >= 70 else "#d97706" if rounded >= 30 else "#6b7280"

    return f"""
<div style="font-family:system-ui,sans-serif; max-width:600px; margin:0 auto;">
  <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; overflow:hidden;">
    <div style="background:{color}; color:white; padding:16px 20px; text-align:center;">
      <div style="font-size:14px; opacity:0.9; margin-bottom:4px;">Combined VA Disability Rating</div>
      <div style="font-size:48px; font-weight:800; line-height:1;">{rounded}%</div>
      <div style="font-size:12px; opacity:0.85; margin-top:4px;">Raw: {raw_combined:.1f}% → rounded to nearest 10%</div>
    </div>
    <div style="padding:16px 20px;">
      <p style="font-size:13px; color:#475569; margin:0 0 12px;">
        <strong>Step-by-step (Whole Person Method):</strong> Each rating is applied to the 
        veteran's remaining "whole person," not added directly.
      </p>
      <table style="width:100%; border-collapse:collapse; font-size:13px;">
        <thead>
          <tr style="background:#f1f5f9;">
            <th style="padding:6px 12px; text-align:left; color:#94a3b8;">Step</th>
            <th style="padding:6px 12px; text-align:left; color:#94a3b8;">Rating</th>
            <th style="padding:6px 12px; text-align:left; color:#94a3b8;">Before</th>
            <th style="padding:6px 12px; text-align:left; color:#94a3b8;">Applied</th>
          </tr>
        </thead>
        <tbody>{steps_html}
          <tr style="background:#f8fafc; border-top:2px solid #e2e8f0;">
            <td colspan="2" style="padding:8px 12px; font-weight:700; color:#1e293b;">Combined (unrounded)</td>
            <td colspan="2" style="padding:8px 12px; font-weight:700; color:{color};">{raw_combined:.1f}% → <strong>{rounded}%</strong></td>
          </tr>
        </tbody>
      </table>
      <p style="font-size:11px; color:#94a3b8; margin:12px 0 0;">
        ⚠️ This is an estimate. The VA uses official rating tables and may apply bilateral factor or 
        special rules. Always verify with your VSO or the 
        <a href="https://www.va.gov/disability/about-disability-ratings/combined-ratings-table/" 
           target="_blank" style="color:#7c3aed;">VA's official combined ratings table</a>.
      </p>
    </div>
  </div>
</div>"""


DARK_CSS = """
/* ── base dark overrides ── */
body, .gradio-container {
    background: #0d1117 !important;
    color: #e2e8f0 !important;
}
.dark, [data-testid="block"] { background: transparent !important; }

/* panels & cards */
.gr-panel, .gr-box, .svelte-1gfkn6j, .block {
    background: #161b22 !important;
    border-color: #30363d !important;
}

/* inputs */
textarea, input[type=text] {
    background: #1c2128 !important;
    color: #e2e8f0 !important;
    border-color: #30363d !important;
}

/* chat bubbles */
.message.user { background: #1e3a5f !important; color: #e2e8f0 !important; }
.message.bot  { background: #1c2128 !important; color: #e2e8f0 !important; }

/* tabs */
.tab-nav button { color: #94a3b8 !important; }
.tab-nav button.selected { color: #60a5fa !important; border-bottom-color: #60a5fa !important; }

/* header */
#vah-header {
    text-align: center;
    padding: 24px 0 12px;
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    border-bottom: 1px solid #30363d;
    margin-bottom: 12px;
}
#vah-header h1 { font-size: 1.6rem; color: #e2e8f0; margin: 8px 0 4px; letter-spacing: .03em; }
#vah-header p  { color: #64748b; margin: 2px 0; font-size: 0.88rem; }

/* primary button */
.gr-button-primary { background: #1d4ed8 !important; border-color: #1d4ed8 !important; }

/* footer */
#vah-footer { background: #0d1117; border-top: 1px solid #1e293b; }
"""

with gr.Blocks(
    title="VA Claims Assistant — Built by EzEpoch",
    theme=gr.themes.Base(),
    css=DARK_CSS,
) as demo:
    gr.HTML(f"""
    <div id="vah-header">
      <img src="{VAHELPER_LOGO}" alt="VAHelper" style="height:110px; object-fit:contain;">
      <h1>VA Claims Assistant</h1>
      <p>Disability ratings · 38 CFR · C&amp;P exams · Nexus letters · Appeals</p>
    </div>
    """)

    with gr.Tabs():
        with gr.Tab("💬 Ask the AI"):
            gr.ChatInterface(
                fn=respond,
                examples=[
                    "What is a combined VA disability rating?",
                    "How do secondary conditions work?",
                    "What should I expect at a C&P exam?",
                    "What is a nexus letter and do I need one?",
                    "How do I appeal a denied VA claim?",
                ],
                retry_btn=None,
                undo_btn="↩ Undo",
                clear_btn="🗑️ Clear",
            )

        with gr.Tab("🧮 Combined Ratings Calculator"):
            gr.Markdown("""
### VA Combined Ratings — Whole Person Method

The VA does **not** add disability ratings together. Instead each rating is applied to your 
remaining "whole person." Enter your ratings below (highest to lowest is ideal, but the 
calculator will sort them for you).
            """)
            with gr.Row():
                with gr.Column(scale=3):
                    ratings_input = gr.Textbox(
                        label="Disability ratings (comma-separated)",
                        placeholder="e.g.  50, 30, 20, 10",
                        lines=1,
                    )
                with gr.Column(scale=1, min_width=140):
                    calc_btn = gr.Button("Calculate", variant="primary", size="lg")

            result_output = gr.HTML(value="<p style='color:#94a3b8; font-size:13px;'>Enter ratings above and click Calculate.</p>")

            calc_btn.click(
                fn=calculate_combined_rating,
                inputs=ratings_input,
                outputs=result_output,
            )
            ratings_input.submit(
                fn=calculate_combined_rating,
                inputs=ratings_input,
                outputs=result_output,
            )

            gr.Markdown("""
---
**Quick examples:**
- `50, 30` → 65% raw → **70%**  
- `70, 50, 30` → 86.5% raw → **90%**  
- `90, 60, 20, 10` → 96.7% raw → **100%**
            """)

    gr.HTML(FOOTER_HTML)
demo.launch(server_name="0.0.0.0", server_port=7860)