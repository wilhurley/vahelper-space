import math
import os
import pickle
import gradio as gr
import numpy as np
import requests

# ── Inference tier config ─────────────────────────────────────────────────────
# Tier 1: Local RTX 3060 via Cloudflare Tunnel (always warm, free)
#   Set VAHELPER_GPU_URL in HF Space secrets, e.g. https://vahelper-gpu.yourdomain.com
# Tier 2: RunPod Serverless (GPU fallback)
#   Set RUNPOD_ENDPOINT_ID and RUNPOD_API_KEY in HF Space secrets
# Tier 3: CPU inference on the Space itself (always available, slowest)
_GPU_URL         = os.environ.get("VAHELPER_GPU_URL", "").rstrip("/")
_RUNPOD_ENDPOINT = os.environ.get("RUNPOD_ENDPOINT_ID", "")
_RUNPOD_KEY      = os.environ.get("RUNPOD_API_KEY", "")

# ── Model download (CPU fallback only) ───────────────────────────────────────
_MODEL_REPO = "wiljasonhurley/vahelper-models"
_MODEL_FILE = "va-qwen25-3b-q4_k_m.gguf"
_MODEL_CACHE = os.path.join("/tmp", _MODEL_FILE)


def _ensure_model() -> str:
    """Return local path to GGUF, downloading from HF Hub if needed."""
    if os.path.exists(_MODEL_CACHE):
        return _MODEL_CACHE
    print(f"[VAHelper] Downloading {_MODEL_FILE} from {_MODEL_REPO} ...", flush=True)
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        repo_id=_MODEL_REPO,
        filename=_MODEL_FILE,
        local_dir="/tmp",
        local_dir_use_symlinks=False,
    )
    print(f"[VAHelper] Model downloaded to {path}", flush=True)
    return path

SYSTEM_PROMPT = (
    "You are a knowledgeable VA claims assistant. Help veterans understand "
    "VA disability ratings, combined ratings, 38 CFR regulations, C&P exam "
    "preparation, nexus letters, buddy statements, and appeals (HLR, BVA, CAVC). "
    "Be clear, supportive, and accurate. Do not provide specific legal advice."
)

VAHELPER_LOGO = (
    "https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant"
    "/resolve/main/vahelperlogo.png"
)
EZEPOCH_LOGO = (
    "https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant"
    "/resolve/main/ezepoch-logo.png"
)

_llm = None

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
    global _llm
    if _llm is not None:
        return
    from llama_cpp import Llama
    model_path = _ensure_model()
    print(f"[VAHelper] Loading GGUF model from {model_path} ...", flush=True)
    _llm = Llama(
        model_path=model_path,
        n_ctx=8192,
        n_threads=4,
        n_batch=512,
        n_gpu_layers=0,   # CPU inference — no GPU dependency on the Space
        verbose=False,
    )
    print("[VAHelper] Model ready.", flush=True)


def _build_prompt(system: str, history: list, user_msg: str) -> str:
    """Qwen ChatML format."""
    parts = [f"<|im_start|>system\n{system}<|im_end|>"]
    for turn in history:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append(f"<|im_start|>user\n{user_msg}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def _infer_local_gpu(prompt: str, max_tokens: int = 512) -> str | None:
    """Tier 1: call local RTX 3060 via Cloudflare Tunnel (OpenAI-compatible)."""
    if not _GPU_URL:
        return None
    try:
        resp = requests.post(
            f"{_GPU_URL}/v1/completions",
            json={
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.7,
                "repeat_penalty": 1.05,
                "stop": ["<|im_end|>", "<|im_start|>"],
                "echo": False,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["text"].strip()
    except Exception as e:
        print(f"[VAHelper] Local GPU unavailable ({e}), trying RunPod ...", flush=True)
        return None


def _infer_runpod(prompt: str, max_tokens: int = 512) -> str | None:
    """Tier 2: RunPod serverless endpoint."""
    if not _RUNPOD_ENDPOINT or not _RUNPOD_KEY:
        return None
    try:
        resp = requests.post(
            f"https://api.runpod.io/v2/{_RUNPOD_ENDPOINT}/runsync",
            headers={"Authorization": f"Bearer {_RUNPOD_KEY}"},
            json={"input": {"prompt": prompt, "max_tokens": max_tokens}},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        # runsync wraps output; handle both direct and nested formats
        output = data.get("output") or data
        if isinstance(output, dict):
            return output.get("text", "").strip() or None
        return str(output).strip() or None
    except Exception as e:
        print(f"[VAHelper] RunPod unavailable ({e}), falling back to CPU ...", flush=True)
        return None


def _infer_cpu(prompt: str, max_tokens: int = 512) -> str | None:
    """Tier 3: CPU inference on the Space itself."""
    try:
        _load()
        result = _llm(
            prompt,
            max_tokens=max_tokens,
            temperature=0.7,
            repeat_penalty=1.05,
            stop=["<|im_end|>", "<|im_start|>"],
            echo=False,
        )
        return result["choices"][0]["text"].strip()
    except Exception as e:
        print(f"[VAHelper] CPU inference failed: {e}", flush=True)
        return None


def respond(message: str, history: list) -> str:
    """3-tier inference: local GPU → RunPod → CPU."""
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

    prompt = _build_prompt(system, history, message)

    result = _infer_local_gpu(prompt) or _infer_runpod(prompt) or _infer_cpu(prompt)
    if result:
        return result
    return (
        "I'm sorry, all inference backends are currently unavailable. "
        "Please try again in a moment. (Local GPU, RunPod, and CPU fallback all failed.)"
    )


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
/* ── Base ───────────────────────────────────────────────────── */
body, .gradio-container {
  background: #0d1117 !important;
  color: #e2e8f0 !important;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.block, .panel { background: #161b22 !important; border-color: #30363d !important; }

/* ── Inputs ─────────────────────────────────────────────────── */
textarea, input[type="text"], input[type="search"] {
  background: #1c2128 !important;
  color: #e2e8f0 !important;
  border-color: #30363d !important;
  border-radius: 12px !important;
  font-size: 16px !important; /* prevents iOS zoom */
}

/* ── Buttons ────────────────────────────────────────────────── */
button.primary, .submit-btn {
  background: #1d4ed8 !important;
  border-color: #1d4ed8 !important;
  border-radius: 12px !important;
  color: #fff !important;
}
button { border-radius: 10px !important; }

/* ── Example questions — iPhone fix ────────────────────────── */
.examples-holder, .examples { background: transparent !important; }
.example, .examples button, button.example {
  background: #1e3a5f !important;
  color: #93c5fd !important;
  border: 1px solid #2563eb !important;
  border-radius: 10px !important;
  font-size: 13px !important;
  padding: 8px 12px !important;
  margin: 4px !important;
  white-space: normal !important;
  text-align: left !important;
}
.example:hover, button.example:hover {
  background: #1d4ed8 !important;
  color: #fff !important;
}

/* ── Chat bubbles ───────────────────────────────────────────── */
/* User bubble — explicit text color critical for iOS Safari */
.message.user,
.message.user *,
[data-testid="user"],
[data-testid="user"] * {
  background: #1e3a5f !important;
  color: #e2e8f0 !important;
  border-radius: 16px 16px 4px 16px !important;
  -webkit-text-fill-color: #e2e8f0 !important;
}
/* Bot / assistant bubble */
.message.bot,
.message.bot *,
.message.assistant,
.message.assistant *,
[data-testid="bot"],
[data-testid="bot"] * {
  background: #1a2332 !important;
  color: #e2e8f0 !important;
  border-radius: 16px 16px 16px 4px !important;
  -webkit-text-fill-color: #e2e8f0 !important;
}
/* Gradio newer bubble wrappers */
.bubble-wrap, .message-wrap, .chat-message {
  color: #e2e8f0 !important;
  -webkit-text-fill-color: #e2e8f0 !important;
}

/* ── Hide ZeroGPU / queue toast popups ──────────────────────── */
/* These show "Waiting for GPU" — normal HF behavior, but noisy on mobile */
.toast-wrap, .toast-body, .toast-title,
.gradio-container .toast,
div[class*="toast"], div[id*="toast"] {
  display: none !important;
  visibility: hidden !important;
  opacity: 0 !important;
  pointer-events: none !important;
}

/* ── Tabs ───────────────────────────────────────────────────── */
.tab-nav button {
  background: transparent !important;
  color: #94a3b8 !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  font-weight: 600 !important;
}
.tab-nav button.selected {
  color: #60a5fa !important;
  border-bottom-color: #2563eb !important;
}

/* ── Mobile app feel ────────────────────────────────────────── */
@media (max-width: 640px) {
  .gradio-container { padding: 0 !important; }
  .contain { max-width: 100% !important; padding: 0 8px !important; }
  .chatbot { border-radius: 0 !important; }
  footer { display: none !important; }
}

/* ── Speech buttons ─────────────────────────────────────────── */
#mic-btn, #tts-btn {
  background: #1c2128 !important;
  border: 1px solid #30363d !important;
  border-radius: 50% !important;
  width: 42px !important;
  height: 42px !important;
  font-size: 20px !important;
  cursor: pointer !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  transition: background 0.2s !important;
}
#mic-btn.active { background: #7f1d1d !important; border-color: #ef4444 !important; }
#tts-btn.active { background: #14532d !important; border-color: #22c55e !important; }
"""

SPEECH_JS = """
() => {
  // ── Wait for Gradio to render ──────────────────────────────
  function init() {
    const chatInput = document.querySelector('.chat-interface textarea, #chat-input textarea');
    const sendBtn   = document.querySelector('.chat-interface button.submit-btn, button[aria-label="Submit"]');
    const chatbot   = document.querySelector('.chatbot');

    if (!chatInput) { setTimeout(init, 600); return; }
    if (document.getElementById('va-speech-bar')) return;

    // ── Build speech control bar ───────────────────────────────
    const bar = document.createElement('div');
    bar.id = 'va-speech-bar';
    bar.style.cssText = 'display:flex;align-items:center;gap:8px;padding:6px 4px;';

    const micBtn = document.createElement('button');
    micBtn.id = 'mic-btn';
    micBtn.title = 'Speak your question';
    micBtn.innerHTML = '🎤';

    const ttsBtn = document.createElement('button');
    ttsBtn.id = 'tts-btn';
    ttsBtn.title = 'Read last answer aloud';
    ttsBtn.innerHTML = '🔊';

    const statusEl = document.createElement('span');
    statusEl.style.cssText = 'color:#64748b;font-size:12px;flex:1;';

    bar.appendChild(micBtn);
    bar.appendChild(ttsBtn);
    bar.appendChild(statusEl);

    // Insert bar above the chat input row
    chatInput.closest('.chat-interface, .block')?.querySelector('.input-row, .row')?.prepend(bar)
      || chatInput.parentElement?.parentElement?.prepend(bar);

    // ── Speech-to-Text ─────────────────────────────────────────
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRecognition) {
      const rec = new SpeechRecognition();
      rec.lang = 'en-US';
      rec.continuous = false;
      rec.interimResults = false;

      micBtn.addEventListener('click', () => {
        if (micBtn.classList.contains('active')) {
          rec.stop();
        } else {
          rec.start();
          micBtn.classList.add('active');
          statusEl.textContent = 'Listening…';
        }
      });

      rec.onresult = (e) => {
        const transcript = e.results[0][0].transcript;
        // Set Gradio textarea value via native input event
        const nativeInputValueSetter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
        nativeInputValueSetter.call(chatInput, transcript);
        chatInput.dispatchEvent(new Event('input', { bubbles: true }));
        statusEl.textContent = '';
      };

      rec.onend = () => { micBtn.classList.remove('active'); };
      rec.onerror = (e) => {
        micBtn.classList.remove('active');
        statusEl.textContent = 'Mic error: ' + e.error;
        setTimeout(() => { statusEl.textContent = ''; }, 3000);
      };
    } else {
      micBtn.style.opacity = '0.4';
      micBtn.title = 'Speech recognition not supported in this browser';
    }

    // ── Text-to-Speech ─────────────────────────────────────────
    let ttsActive = false;

    ttsBtn.addEventListener('click', () => {
      if (ttsActive) {
        window.speechSynthesis.cancel();
        ttsBtn.classList.remove('active');
        ttsActive = false;
        return;
      }
      // Grab last bot message
      const msgs = document.querySelectorAll('.message.bot, .message.assistant, [data-testid="bot"]');
      if (!msgs.length) { statusEl.textContent = 'No answer to read yet.'; setTimeout(()=>{statusEl.textContent='';},2000); return; }
      const lastText = msgs[msgs.length - 1].innerText.replace(/[#*_`]/g, '').trim();
      const utterance = new SpeechSynthesisUtterance(lastText);
      utterance.lang = 'en-US';
      utterance.rate = 0.95;
      utterance.onend = () => { ttsBtn.classList.remove('active'); ttsActive = false; };
      window.speechSynthesis.speak(utterance);
      ttsBtn.classList.add('active');
      ttsActive = true;
    });
  }

  setTimeout(init, 1000);
}
"""


PWA_HEAD = """
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="VAHelper">
<meta name="theme-color" content="#0f172a">
<link rel="icon" type="image/png" href="https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant/resolve/main/vahelperlogo.png">
<link rel="apple-touch-icon" href="https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant/resolve/main/vahelperlogo.png">
<script>
  (function() {
    var manifest = {
      name: 'VAHelper — VA Claims Assistant',
      short_name: 'VAHelper',
      description: 'Free AI assistant for VA disability claims',
      start_url: '/',
      display: 'standalone',
      background_color: '#0f172a',
      theme_color: '#0f172a',
      orientation: 'portrait-primary',
      icons: [{
        src: 'https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant/resolve/main/vahelperlogo.png',
        sizes: '512x512',
        type: 'image/png',
        purpose: 'any maskable'
      }]
    };
    var blob = new Blob([JSON.stringify(manifest)], {type: 'application/manifest+json'});
    var link = document.createElement('link');
    link.rel = 'manifest';
    link.href = URL.createObjectURL(blob);
    document.head.appendChild(link);
  })();
<\/script>
"""

with gr.Blocks(title="VA Claims Assistant", css=DARK_CSS, js=SPEECH_JS, head=PWA_HEAD) as demo:

    gr.HTML(
        f'''<div style="display:flex;align-items:center;justify-content:center;gap:12px;padding:14px 16px 8px;">
      <img src="{VAHELPER_LOGO}" alt="VAHelper"
           style="height:52px;width:auto;object-fit:contain;flex-shrink:0;"
           onerror="this.style.display='none'">
      <div style="text-align:left;">
        <h1 style="color:#e2e8f0;font-size:1.4rem;margin:0 0 3px;font-weight:700;">
          VA Claims Assistant
        </h1>
        <p style="color:#64748b;font-size:.83rem;margin:0;">
          38 CFR &middot; Disability ratings &middot; C&amp;P exams
          &middot; Nexus letters &middot; Appeals
        </p>
      </div>
    </div>'''
    )

    with gr.Tab("💬 Chat"):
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
            chatbot=gr.Chatbot(height=420, bubble_full_width=False),
        )

    with gr.Tab("🧮 Ratings Calculator"):
        gr.HTML("<p style='color:#94a3b8;font-size:13px;margin:0 0 12px;'>The VA applies each rating to your <strong>remaining</strong> whole person — not a simple sum.</p>")
        with gr.Row():
            ratings_box = gr.Textbox(
                label="Your ratings (comma-separated)",
                placeholder="e.g. 50, 30, 20, 10",
                scale=4,
            )
            calc_btn = gr.Button("Calculate", variant="primary", scale=1)
        calc_out = gr.HTML(
            "<p style='color:#64748b;font-size:13px;'>Enter your ratings above and press Calculate.</p>"
        )
        calc_btn.click(fn=calculate_combined_rating, inputs=ratings_box, outputs=calc_out)
        ratings_box.submit(fn=calculate_combined_rating, inputs=ratings_box, outputs=calc_out)

    gr.HTML(
        f'''<div style="text-align:center;padding:14px 12px;border-top:1px solid #1e293b;margin-top:8px;">

      <!-- Donate -->
      <a href="https://ko-fi.com/vahelper" target="_blank"
         style="display:inline-flex;align-items:center;gap:6px;background:#1c2128;
                border:1px solid #30363d;border-radius:20px;padding:7px 16px;
                text-decoration:none;margin-bottom:10px;">
        <span style="font-size:18px;">☕</span>
        <span style="color:#e2e8f0;font-size:13px;font-weight:600;">Support this project on Ko-fi</span>
      </a>

      <br>

      <!-- Built by -->
      <a href="https://ezepoch.com" target="_blank"
         style="display:inline-flex;align-items:center;gap:6px;text-decoration:none;justify-content:center;">
        <img src="{EZEPOCH_LOGO}" alt="EzEpoch"
             style="height:24px;width:24px;object-fit:contain;"
             onerror="this.style.display='none'">
        <span style="color:#64748b;font-size:12px;">
          Built by <strong style="color:#e07b2a;">EzEpoch</strong>
          &nbsp;&middot;&nbsp; Fine-tune your own AI models
        </span>
      </a>

      <br>
      <small style="color:#374151;font-size:11px;">
        General information only &mdash; not legal advice. Consult a VA-accredited attorney for your specific situation.
      </small>
    </div>'''
    )

demo.launch()
