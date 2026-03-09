import math
import os
import pickle
import spaces
import gradio as gr
import numpy as np

MODEL_REPO = "wiljasonhurley/qwen2.5-3b-finetuned"

SYSTEM_PROMPT = (
    "You are a knowledgeable VA claims assistant. Help veterans understand "
    "VA disability ratings, combined ratings, 38 CFR regulations, C&P exam "
    "preparation, nexus letters, buddy statements, and appeals (HLR, BVA, CAVC). "
    "Be clear, supportive, and accurate. Do not provide specific legal advice."
)

VAHELPER_LOGO = (
    "https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant"
    "/resolve/main/vahelper-logo.png"
)
EZEPOCH_LOGO = (
    "https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant"
    "/resolve/main/ezepoch-logo.png"
)

_tokenizer = None
_model = None

# ── RAG globals ──────────────────────────────────────────────────────────────
_rag_index = None
_rag_docs: list | None = None
_rag_embedder = None


def _load_rag() -> None:
    """Load FAISS index + sentence-transformer embedder once at startup."""
    global _rag_index, _rag_docs, _rag_embedder
    if _rag_index is not None:
        return
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
        base = os.path.dirname(os.path.abspath(__file__))
        idx_path = os.path.join(base, "va_rag.index")
        pkl_path = os.path.join(base, "va_rag_docs.pkl")
        if not os.path.exists(idx_path):
            print("[VAHelper] RAG index not found, running without RAG.", flush=True)
            return
        print("[VAHelper] Loading RAG index ...", flush=True)
        _rag_index = faiss.read_index(idx_path)
        with open(pkl_path, "rb") as f:
            _rag_docs = pickle.load(f)
        _rag_embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        print(f"[VAHelper] RAG ready: {_rag_index.ntotal:,} docs indexed.", flush=True)
    except Exception as e:
        print(f"[VAHelper] RAG load failed ({e}), running without RAG.", flush=True)


def _retrieve(query: str, k: int = 3) -> str:
    """Return top-k relevant chunks for query, formatted for the system prompt."""
    if _rag_index is None or _rag_docs is None or _rag_embedder is None:
        return ""
    try:
        vec = _rag_embedder.encode([query], normalize_embeddings=True)
        _, ids = _rag_index.search(vec.astype(np.float32), k)
        chunks = []
        for i in ids[0]:
            if 0 <= i < len(_rag_docs):
                # Truncate very long chunks to keep prompt size reasonable
                chunk = _rag_docs[i]
                if len(chunk) > 1200:
                    chunk = chunk[:1200] + " ..."
                chunks.append(chunk)
        return "\n\n---\n\n".join(chunks)
    except Exception as e:
        print(f"[VAHelper] RAG retrieval error: {e}", flush=True)
        return ""


# Pre-load RAG at module startup (fast — no GPU needed)
_load_rag()


def _load():
    global _tokenizer, _model
    if _model is not None:
        return
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("[VAHelper] Loading tokenizer ...", flush=True)
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, trust_remote_code=True)
    print("[VAHelper] Loading model (CPU float32) ...", flush=True)
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_REPO,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    _model.eval()
    print("[VAHelper] Model ready.", flush=True)


def _run_inference(message: str, history: list) -> str:
    """Core inference logic - device-agnostic."""
    import torch
    _load()
    # Inject retrieved VA regulatory context into system prompt
    context = _retrieve(message, k=3)
    if context:
        system = (
            SYSTEM_PROMPT
            + "\n\nRELEVANT VA REGULATIONS AND GUIDANCE:\n"
            + context
            + "\n\nUse the above context when relevant to give accurate, regulation-backed answers."
        )
    else:
        system = SYSTEM_PROMPT
    msgs = [{"role": "system", "content": system}]
    msgs.extend(history)
    msgs.append({"role": "user", "content": message})
    text = _tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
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


@spaces.GPU
def _respond_gpu(message: str, history: list) -> str:
    """ZeroGPU: allocates H200 GPU burst for this call."""
    return _run_inference(message, history)


def respond(message: str, history: list) -> str:
    """Try ZeroGPU first; fall back to CPU if unavailable."""
    try:
        return _respond_gpu(message, history)
    except Exception as e:
        print(f"[VAHelper] ZeroGPU unavailable ({e}), falling back to CPU ...", flush=True)
        return _run_inference(message, history)


def calculate_combined_rating(ratings_str: str) -> str:
    if not ratings_str.strip():
        return "<p style='color:#ef4444;'>Please enter at least one rating.</p>"
    try:
        parts = [r.strip().rstrip("%") for r in ratings_str.replace(";", ",").split(",")]
        ratings = sorted([int(p) for p in parts if p], reverse=True)
    except ValueError:
        return "<p style='color:#ef4444;'>Invalid input - use numbers like: 50, 30, 20</p>"
    if not ratings:
        return "<p style='color:#ef4444;'>No valid ratings found.</p>"
    if any(r < 0 or r > 100 for r in ratings):
        return "<p style='color:#ef4444;'>Each rating must be 0-100.</p>"
    remaining = 100
    rows = ""
    for i, r in enumerate(ratings):
        used = math.floor(remaining * r / 100)
        rows += (
            f"<tr><td style='padding:5px 10px;color:#64748b;'>#{i+1}</td>"
            f"<td style='padding:5px 10px;font-weight:600;'>{r}%</td>"
            f"<td style='padding:5px 10px;color:#64748b;'>{remaining}% left</td>"
            f"<td style='padding:5px 10px;'>-{used}%</td></tr>"
        )
        remaining -= used
    raw = 100 - remaining
    rounded = min(round(raw / 10) * 10, 100)
    color = "#16a34a" if rounded >= 70 else "#d97706" if rounded >= 30 else "#6b7280"
    return f"""
<div style="max-width:580px;margin:0 auto;font-family:system-ui,sans-serif;">
  <div style="background:{color};color:#fff;padding:14px 20px;border-radius:10px 10px 0 0;text-align:center;">
    <div style="font-size:13px;opacity:.9;">Combined VA Disability Rating</div>
    <div style="font-size:52px;font-weight:800;line-height:1.1;">{rounded}%</div>
    <div style="font-size:12px;opacity:.85;">Raw {raw:.1f}% rounded to nearest 10</div>
  </div>
  <div style="border:1px solid #e2e8f0;border-top:none;border-radius:0 0 10px 10px;padding:14px;">
    <table style="width:100%;border-collapse:collapse;font-size:13px;">
      <thead><tr style="background:#f1f5f9;">
        <th style="padding:5px 10px;text-align:left;color:#94a3b8;">Step</th>
        <th style="padding:5px 10px;text-align:left;color:#94a3b8;">Rating</th>
        <th style="padding:5px 10px;text-align:left;color:#94a3b8;">Remaining</th>
        <th style="padding:5px 10px;text-align:left;color:#94a3b8;">Used</th>
      </tr></thead>
      <tbody>{rows}</tbody>
    </table>
    <p style="font-size:11px;color:#94a3b8;margin:10px 0 0;">
      Estimate only. Verify with your VSO or the VA official combined ratings table.
    </p>
  </div>
</div>"""


DARK_CSS = """
body, .gradio-container { background:#0d1117 !important; color:#e2e8f0 !important; }
.block, .panel { background:#161b22 !important; border-color:#30363d !important; }
textarea, input { background:#1c2128 !important; color:#e2e8f0 !important;
                  border-color:#30363d !important; }
button.primary { background:#1d4ed8 !important; border-color:#1d4ed8 !important; }
"""


with gr.Blocks(title="VA Claims Assistant", css=DARK_CSS) as demo:

    gr.HTML(
        f'''<div style="text-align:center;padding:20px 0 10px;">
      <img src="{VAHELPER_LOGO}" alt="VAHelper" style="height:100px;object-fit:contain;">
      <h1 style="color:#e2e8f0;font-size:1.5rem;margin:8px 0 4px;">VA Claims Assistant</h1>
      <p style="color:#64748b;font-size:.88rem;margin:0;">
        Disability ratings &middot; 38 CFR &middot; C&amp;P exams
        &middot; Nexus letters &middot; Appeals
      </p>
    </div>'''
    )

    with gr.Tab("Chat with the AI"):
        gr.ChatInterface(
            fn=respond,
            type="messages",
            examples=[
                "What is a combined VA disability rating?",
                "How do secondary conditions work?",
                "What should I expect at a C&P exam?",
                "What is a nexus letter and do I need one?",
                "How do I appeal a denied VA claim?",
            ],
        )

    with gr.Tab("Combined Ratings Calculator"):
        gr.Markdown(
            "### VA Combined Ratings - Whole Person Method\n"
            "The VA applies each rating to your **remaining** whole person."
        )
        with gr.Row():
            ratings_box = gr.Textbox(
                label="Ratings (comma-separated)",
                placeholder="50, 30, 20, 10",
                scale=4,
            )
            calc_btn = gr.Button("Calculate", variant="primary", scale=1)
        calc_out = gr.HTML(
            "<p style='color:#94a3b8;font-size:13px;'>Enter ratings above.</p>"
        )
        calc_btn.click(fn=calculate_combined_rating, inputs=ratings_box, outputs=calc_out)
        ratings_box.submit(fn=calculate_combined_rating, inputs=ratings_box, outputs=calc_out)

    gr.HTML(
        f'''<div style="text-align:center;padding:16px;border-top:1px solid #2d3748;margin-top:12px;">
      <a href="https://ezepoch.com" target="_blank"
         style="display:inline-flex;align-items:center;gap:8px;text-decoration:none;justify-content:center;">
        <img src="{EZEPOCH_LOGO}" alt="EzEpoch" style="height:32px;width:32px;object-fit:contain;">
        <span style="color:#94a3b8;font-size:13px;">
          Built by <strong style="color:#e07b2a;">EzEpoch</strong>
          &nbsp;&middot;&nbsp; Fine-tune your own AI models
        </span>
      </a><br>
      <small style="color:#4a5568;font-size:11px;">
        General information only. Consult a VA-accredited attorney for legal advice.
      </small>
    </div>'''
    )

demo.launch()
