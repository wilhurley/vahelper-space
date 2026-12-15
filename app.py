import math
import os
import pickle
import gradio as gr
import numpy as np
import requests

# ── ZeroGPU / torch — safe import (no-op on cpu-basic) ───────────────────────
try:
    import spaces
    import torch
    _HAS_SPACES = True
except ImportError:
    _HAS_SPACES = False
    # Stub so @spaces.GPU(...) is a no-op when running on cpu-basic
    class spaces:  # noqa: N801
        @staticmethod
        def GPU(duration=60):
            def decorator(fn):
                return fn
            return decorator

# ── ZeroGPU model globals ─────────────────────────────────────────────────────
_ZG_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
_zg_tokenizer = None
_zg_model = None


def _load_zg_model():
    """Load Qwen2.5-3B-Instruct into GPU (called inside @spaces.GPU context)."""
    global _zg_tokenizer, _zg_model
    if _zg_model is not None:
        return
    from transformers import AutoTokenizer, AutoModelForCausalLM
    _zg_tokenizer = AutoTokenizer.from_pretrained(_ZG_MODEL_ID)
    _zg_model = AutoModelForCausalLM.from_pretrained(
        _ZG_MODEL_ID, torch_dtype=torch.float16, device_map="auto"
    )
    _zg_model.eval()

# ── Inference tier config ─────────────────────────────────────────────────────
# Tier 0: Local RTX 5080 via Cloudflare Tunnel → Ollama (fastest, ~400ms)
# Tier 1: ZeroGPU (HF A10G, free per-request via @spaces.GPU)
# Tier 1.5: HF Inference Endpoint — VA fine-tuned Qwen2.5-3B, scale-to-zero
# Tier 2: RunPod Serverless fallback
_LOCAL_OLLAMA_URL  = os.environ.get("LOCAL_OLLAMA_URL", "").rstrip("/")
_LOCAL_OLLAMA_MODEL = os.environ.get("LOCAL_OLLAMA_MODEL", "va-qwen25-3b")
_HF_ENDPOINT_URL   = os.environ.get("HF_ENDPOINT_URL", "").rstrip("/")
_HF_TOKEN          = os.environ.get("VA_HF_TOKEN", "")
_RUNPOD_ENDPOINT   = os.environ.get("RUNPOD_ENDPOINT_ID", "")
_RUNPOD_KEY        = os.environ.get("RUNPOD_API_KEY", "")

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

_llm = None  # kept for compatibility; unused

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


def _infer_local_ollama(system: str, history: list, user_msg: str, max_tokens: int = 512) -> str | None:
    """Tier 0: Local RTX 5080 via Cloudflare Tunnel → Ollama (fastest tier)."""
    if not _LOCAL_OLLAMA_URL:
        return None
    try:
        # Build messages array for /api/chat
        messages = [{"role": "system", "content": system}]
        for turn in history:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_msg})

        resp = requests.post(
            f"{_LOCAL_OLLAMA_URL}/api/chat",
            json={
                "model": _LOCAL_OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"num_predict": max_tokens, "temperature": 0.4},
            },
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data.get("message", {}).get("content", "").strip()
        return text or None
    except Exception as e:
        print(f"[VAHelper] Local Ollama unavailable ({e}), falling to ZeroGPU ...", flush=True)
        return None


@spaces.GPU(duration=60)
def _infer_zero_gpu(prompt: str, max_tokens: int = 512) -> str | None:
    """Tier 1: ZeroGPU — free A10G via HuggingFace ZeroGPU."""
    try:
        _load_zg_model()
        inputs = _zg_tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = _zg_model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=0.7,
                do_sample=True,
                repetition_penalty=1.05,
                pad_token_id=_zg_tokenizer.eos_token_id,
            )
        new_ids = out[0][inputs.input_ids.shape[1]:]
        text = _zg_tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        # Strip any trailing ChatML markers
        for stop in ["<|im_end|>", "<|im_start|>"]:
            text = text.split(stop)[0].strip()
        return text or None
    except Exception as e:
        print(f"[VAHelper] ZeroGPU inference failed ({e}), trying RunPod ...", flush=True)
        return None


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


def _infer_hf_endpoint(prompt: str, max_tokens: int = 512) -> str | None:
    """Tier 1.5: HF Inference Endpoint — VA fine-tuned Qwen2.5-3B (scale-to-zero)."""
    if not _HF_ENDPOINT_URL:
        return None
    try:
        resp = requests.post(
            _HF_ENDPOINT_URL,
            headers={"Authorization": f"Bearer {_HF_TOKEN}", "Content-Type": "application/json"},
            json={"inputs": prompt, "parameters": {"max_new_tokens": max_tokens, "temperature": 0.4}},
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            text = data[0].get("generated_text", "")
        else:
            text = data.get("generated_text", "")
        # Strip the echoed prompt — split on the last assistant marker
        # (startswith can fail on whitespace/encoding mismatches)
        assistant_marker = "<|im_start|>assistant\n"
        if assistant_marker in text:
            text = text.split(assistant_marker)[-1]
        elif text.startswith(prompt):
            text = text[len(prompt):]
        # Strip any trailing ChatML markers
        for stop in ["<|im_end|>", "<|im_start|>"]:
            text = text.split(stop)[0]
        return text.strip() or None
    except Exception as e:
        print(f"[VAHelper] HF Endpoint unavailable ({e}), falling back to RunPod ...", flush=True)
        return None


def _infer_runpod(prompt: str, max_tokens: int = 512) -> str | None:
    """Tier 2: RunPod serverless endpoint (fallback when ZeroGPU queue is full)."""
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
            text = output.get("text", "").strip()
        else:
            text = str(output).strip()
        # Strip echoed prompt if worker returns full text
        assistant_marker = "<|im_start|>assistant\n"
        if assistant_marker in text:
            text = text.split(assistant_marker)[-1]
        for stop in ["<|im_end|>", "<|im_start|>"]:
            text = text.split(stop)[0]
        return text.strip() or None
    except Exception as e:
        print(f"[VAHelper] RunPod unavailable ({e}), falling back to CPU ...", flush=True)
        return None


def _infer_cpu(prompt: str, max_tokens: int = 512) -> str | None:
    """Tier 3 (disabled): CPU inference removed — too slow for chat use."""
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

    # Tier 0: Local RTX 5080 via Cloudflare Tunnel
    result = _infer_local_ollama(system, history, message)
    if result:
        return result

    # Tier 1: ZeroGPU
    try:
        zg_result = _infer_zero_gpu(prompt)
    except Exception as e:
        print(f"[VAHelper] ZeroGPU decorator/quota error ({e}), falling back to HF Endpoint ...", flush=True)
        zg_result = None

    if zg_result:
        return zg_result

    # Tier 1.5: HF Inference Endpoint (VA fine-tuned model, scale-to-zero)
    result = _infer_hf_endpoint(prompt)
    if result:
        return result

    # Tier 2: RunPod
    result = _infer_runpod(prompt)
    if result:
        return result
    return (
        "I'm sorry, all inference backends are currently unavailable. "
        "Please try again in a moment. (ZeroGPU, HF Endpoint, and RunPod all failed.)"
    )


VA_RATES_DATE = "2026 VA rates, effective December 1, 2025"
VA_RATES_SOURCE_URL = "https://www.va.gov/disability/compensation-rates/veteran-rates/"


def _va_disclaimer_html(color: str = "#94a3b8", with_rates: bool = False) -> str:
    """Standard disclaimer shown with every calculator result and on the calculator tabs."""
    rates = (
        f" Rates shown: {VA_RATES_DATE}."
        f' Source: <a href="{VA_RATES_SOURCE_URL}" target="_blank" rel="noopener" '
        f'style="color:{color};text-decoration:underline;">va.gov/disability/compensation-rates/veteran-rates/</a>.'
        if with_rates
        else ""
    )
    return (
        f'<p style="font-size:12px;line-height:1.5;color:{color};margin:8px 10px 10px;">'
        "<strong>Unofficial estimate.</strong> This is not a VA decision, not legal advice "
        "and not financial advice. VA decides your actual pay. Check VA's current official "
        f'rates at <a href="https://www.va.gov" target="_blank" rel="noopener" '
        f'style="color:{color};text-decoration:underline;">va.gov</a>.{rates} '
        "VAHelper is not affiliated with the Department of Veterans Affairs."
        "</p>"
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
    {_va_disclaimer_html("#64748b")}
  </div>
</div>"""


# ── 2026 VA Disability Compensation Rates (effective Dec 1, 2025) ───────────
# Confirmed: 10%=$180.42, 20%=$356.66 (va.gov, accessed Dec 2025).
# 30–100% computed via 2.797% COLA applied to 2025 table — verify at va.gov.
# Source: va.gov/disability/compensation-rates/veteran-rates/
_VA_BASE = {
    10: 180.42,
    20: 356.66,
    30: 538.98,
    40: 776.41,
    50: 1105.23,
    60: 1399.98,
    70: 1764.30,
    80: 2050.83,
    90: 2304.61,
    100: 3842.43,
}
# Add-ons per month for dependents (applicable at 30%+) — 2026 estimated via COLA
_VA_SPOUSE       = {30:64,  40:82,  50:101, 60:120, 70:139, 80:157, 90:176, 100:316}
_VA_CHILD_U18    = {30:34,  40:48,  50:58,  60:67,  70:76,  80:85,  90:95,  100:127}
_VA_CHILD_SCHOOL = {30:112, 40:126, 50:141, 60:156, 70:171, 80:185, 90:200, 100:412}
_VA_SPOUSE_AA    = 59  # flat monthly add-on if spouse receives Aid & Attendance


def calculate_va_payment(
    rating_str: str,
    status: str,
    children_u18: int,
    children_school: int,
) -> str:
    """Estimate monthly VA disability compensation based on rating and dependents."""
    try:
        rating = int(rating_str.split("%")[0].strip())
    except (ValueError, IndexError):
        return "<p style='color:#ef4444;'>Please select a disability rating.</p>"

    if rating not in _VA_BASE:
        return "<p style='color:#ef4444;'>Invalid rating — use 10%–100% in 10% steps.</p>"

    base = _VA_BASE[rating]
    rows = []
    rows.append(("Base rate (veteran)", base))

    spouse_add = 0
    aa_add = 0
    if rating >= 30:
        has_spouse = status in ("Married", "Married — Spouse receives Aid & Attendance")
        if has_spouse:
            spouse_add = _VA_SPOUSE[rating]
            rows.append(("Spouse add-on", spouse_add))
            if status == "Married — Spouse receives Aid & Attendance":
                aa_add = _VA_SPOUSE_AA
                rows.append(("Spouse Aid & Attendance add-on", aa_add))

        if children_u18 > 0:
            c_add = _VA_CHILD_U18[rating] * children_u18
            rows.append((f"Children under 18 ({children_u18} × ${_VA_CHILD_U18[rating]:,.0f})", c_add))
        if children_school > 0:
            s_add = _VA_CHILD_SCHOOL[rating] * children_school
            rows.append((f"School children 18–23 ({children_school} × ${_VA_CHILD_SCHOOL[rating]:,.0f})", s_add))
    else:
        if children_u18 > 0 or children_school > 0 or status != "Single":
            rows.append(("Note: dependent add-ons apply at 30%+", 0))

    total = sum(v for _, v in rows)
    annual = total * 12

    color = "#16a34a" if rating >= 70 else "#d97706" if rating >= 30 else "#6b7280"

    dep_summary_parts = []
    if status != "Single":
        dep_summary_parts.append(status)
    if children_u18:
        dep_summary_parts.append(f"{children_u18} child{'ren' if children_u18>1 else ''} under 18")
    if children_school:
        dep_summary_parts.append(f"{children_school} school child{'ren' if children_school>1 else ''} (18–23)")
    dep_summary = " · ".join(dep_summary_parts) if dep_summary_parts else "No dependents"

    row_html = "".join(
        f"<tr>"
        f"<td style='padding:6px 10px;color:#94a3b8;font-size:13px;'>{label}</td>"
        f"<td style='padding:6px 10px;text-align:right;font-weight:600;font-size:13px;color:{'#22c55e' if val>0 else '#64748b'};'>"
        f"{'$' + f'{val:,.2f}' if val else '—'}</td>"
        f"</tr>"
        for label, val in rows
    )

    return f"""
<div style="max-width:540px;margin:0 auto;font-family:system-ui,sans-serif;">
  <div style="background:{color};color:#fff;padding:16px 20px;border-radius:10px 10px 0 0;text-align:center;">
    <div style="font-size:12px;opacity:.9;margin-bottom:2px;">{dep_summary}</div>
    <div style="font-size:48px;font-weight:800;line-height:1.1;">${total:,.2f}<span style="font-size:16px;font-weight:400;opacity:.85;">/mo</span></div>
    <div style="font-size:13px;opacity:.85;margin-top:4px;">≈ ${annual:,.0f}/year &nbsp;·&nbsp; {rating}% combined rating</div>
  </div>
  <div style="border:1px solid #30363d;border-top:none;border-radius:0 0 10px 10px;background:#161b22;">
    <table style="width:100%;border-collapse:collapse;">
      {row_html}
      <tr style="border-top:1px solid #30363d;">
        <td style="padding:8px 10px;font-weight:700;color:#e2e8f0;">Monthly total</td>
        <td style="padding:8px 10px;text-align:right;font-weight:800;color:#60a5fa;">$
{total:,.2f}</td>
      </tr>
    </table>
    <p style="font-size:11px;color:#475569;margin:8px 10px 10px;"
       >Estimate based on 2026 VA rates (effective Dec 1, 2025). 10% &amp; 20% rates confirmed;
        30–100% rates estimated via COLA — always verify at
        <strong>va.gov/disability/compensation-rates/</strong>.
        Does not include SMC, TDIU, or other special benefits.
    </p>
    {_va_disclaimer_html("#94a3b8", with_rates=True)}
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
.tab-nav button,
.tabs button,
button[role="tab"],
[role="tablist"] button {
  background: rgba(255,255,255,0.07) !important;
  color: #ffffff !important;
  border-bottom: 2px solid rgba(255,255,255,0.15) !important;
  border-radius: 6px 6px 0 0 !important;
  font-weight: 600 !important;
}
.tab-nav button:hover,
.tabs button:hover,
button[role="tab"]:hover,
[role="tablist"] button:hover {
  background: rgba(255,255,255,0.13) !important;
  color: #ffffff !important;
}
.tab-nav button.selected,
.tabs button.selected,
button[role="tab"][aria-selected="true"],
[role="tablist"] button[aria-selected="true"] {
  background: rgba(234,88,12,0.20) !important;
  color: #fb923c !important;
  border-bottom-color: #ea580c !important;
  font-weight: 700 !important;
}

/* ── Hide HuggingFace Space header/banner ───────────────────── */
#main-header, .main-header, [data-testid="space-header"],
.hf-space-header, .hf-header, .space-info-bar,
div[class*="SpaceHeader"], div[class*="space-header"],
nav[class*="header"], .svelte-1pijsyv,
header, .header, [class*="header"],
[class*="Banner"], [class*="banner"],
[id*="header"], [id*="Banner"],
.embed-container > header,
.gradio-container > header {
  display: none !important;
}

/* ── Mobile app feel ────────────────────────────────────────── */
@media (max-width: 640px) {
  .gradio-container { padding: 0 !important; }
  .contain { max-width: 100% !important; padding: 0 8px !important; }
  .chatbot { border-radius: 0 !important; }
  footer { display: none !important; }

  /* Prevent tab labels from truncating to "..." on mobile */
  .tab-nav button,
  .tabs button,
  button[role="tab"],
  [role="tablist"] button {
    font-size: 11px !important;
    padding: 6px 4px !important;
    white-space: normal !important;
    word-break: break-word !important;
    line-height: 1.2 !important;
    min-width: 0 !important;
  }
  /* Selected tab — solid dark bg so orange text is always readable */
  .tab-nav button.selected,
  .tabs button.selected,
  button[role="tab"][aria-selected="true"],
  [role="tablist"] button[aria-selected="true"] {
    background: #7c2d12 !important;
    color: #fed7aa !important;
    border-bottom-color: #ea580c !important;
  }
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

  // ── Fix favicon (Gradio overrides <link rel="icon"> in <head>) ──
  function fixFavicon() {
    document.querySelectorAll('link[rel~="icon"]').forEach(l => l.remove());
    const lnk = document.createElement('link');
    lnk.rel = 'icon';
    lnk.type = 'image/png';
    lnk.href = 'https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant/resolve/main/vahelperlogo.png';
    document.head.appendChild(lnk);
  }
  fixFavicon();
  const _faviconObs = new MutationObserver(() => {
    const cur = document.querySelector('link[rel~="icon"]');
    if (!cur || !cur.href.includes('vahelperlogo')) fixFavicon();
  });
  _faviconObs.observe(document.head, { childList: true, subtree: true });

  // ── Aggressively hide HF Space banner (mobile + desktop) ─────
  function hideHFBanner() {
    const killSelectors = [
      '[class*="SpaceHeader"]', '[class*="spaceHeader"]',
      '[class*="SpaceName"]',  '[class*="spaceName"]',
      '[class*="SpaceTitle"]', '[class*="spaceTitle"]',
      '[class*="SpaceInfo"]',  '[class*="spaceInfo"]',
      '[class*="UserAvatar"]', '[class*="RepoName"]',
      '[data-testid="space-header"]', '[data-testid="repo-header"]',
      '.space-info-bar', '.hf-space-header', '.hf-header',
    ];
    killSelectors.forEach(sel => {
      document.querySelectorAll(sel).forEach(el => { el.style.display = 'none'; });
    });
    // Also hide any element whose text contains the space owner slug
    document.querySelectorAll('header, nav, [class*="header"], [class*="Header"], [class*="banner"], [class*="Banner"]').forEach(el => {
      if (el.innerText && el.innerText.toLowerCase().includes('wiljasonhurley')) {
        el.style.display = 'none';
      }
    });
  }
  hideHFBanner();
  const _bannerObs = new MutationObserver(hideHFBanner);
  _bannerObs.observe(document.documentElement, { childList: true, subtree: true });

  // ── Mobile-only "Get the full VAHelper app" promo strip ───────
  (function buildPromoBar() {
    if (document.getElementById('va-promo-bar')) return;
    const isMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent)
                     || window.innerWidth < 768;
    if (!isMobile) return;
    const bar = document.createElement('div');
    bar.id = 'va-promo-bar';
    bar.style.cssText = [
      'position:fixed', 'bottom:0', 'left:0', 'right:0', 'z-index:99999',
      'background:linear-gradient(90deg,#7c2d12,#ea580c)',
      'color:#fff', 'font-size:13px', 'font-weight:600',
      'display:flex', 'align-items:center', 'justify-content:space-between',
      'padding:8px 12px', 'padding-bottom:calc(8px + env(safe-area-inset-bottom))',
      'box-shadow:0 -2px 8px rgba(0,0,0,.4)',
      'font-family:system-ui,sans-serif'
    ].join(';');
    bar.innerHTML = `
      <span>🎖️ Get the full <strong>VAHelper</strong> app</span>
      <a href="https://vahelper.com?noredir=1" target="_blank" rel="noopener"
         style="background:#fff;color:#ea580c;border-radius:20px;
                padding:4px 12px;text-decoration:none;font-size:12px;
                font-weight:700;white-space:nowrap;margin-left:8px">
        Sign Up ↗
      </a>
    `;
    document.body.appendChild(bar);
    // push gradio container up so bar doesn't overlap content
    const gc = document.querySelector('.gradio-container');
    if (gc) gc.style.paddingBottom = 'calc(56px + env(safe-area-inset-bottom))';
  })();

  // ── Floating speech bar (fixed position — always visible) ────
  function buildBar() {
    if (document.getElementById('va-speech-bar')) return;

    const bar = document.createElement('div');
    bar.id = 'va-speech-bar';
    bar.style.cssText = [
      'position:fixed',
      'bottom:72px',
      'right:16px',
      'z-index:9999',
      'display:flex',
      'align-items:center',
      'gap:8px',
      'background:#1c2128',
      'border:1px solid #30363d',
      'border-radius:24px',
      'padding:6px 12px 6px 8px',
      'box-shadow:0 4px 16px rgba(0,0,0,.5)',
    ].join(';');

    const micBtn = document.createElement('button');
    micBtn.id = 'mic-btn';
    micBtn.title = 'Speak your question';
    micBtn.innerHTML = '🎤';

    const ttsBtn = document.createElement('button');
    ttsBtn.id = 'tts-btn';
    ttsBtn.title = 'Read last answer aloud';
    ttsBtn.innerHTML = '🔊';

    const statusEl = document.createElement('span');
    statusEl.id = 'va-speech-status';
    statusEl.style.cssText = 'color:#64748b;font-size:11px;max-width:120px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;';

    bar.appendChild(micBtn);
    bar.appendChild(ttsBtn);
    bar.appendChild(statusEl);
    document.body.appendChild(bar);

    // ── Speech-to-Text ────────────────────────────────────────
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRecognition) {
      const rec = new SpeechRecognition();
      rec.lang = 'en-US';
      rec.continuous = false;
      rec.interimResults = false;

      micBtn.addEventListener('click', () => {
        if (micBtn.classList.contains('active')) {
          rec.stop();
          return;
        }
        // Find active textarea in the chat tab
        const ta = document.querySelector(
          '.chat-interface textarea, [data-testid="textbox"] textarea, textarea#component-'
            + [...document.querySelectorAll('textarea')]
                .map((e,i)=>i).join(', textarea#component-')
        ) || document.querySelector('textarea');
        if (!ta) { statusEl.textContent = 'No input found'; return; }
        window._vaTa = ta;
        rec.start();
        micBtn.classList.add('active');
        statusEl.textContent = 'Listening…';
      });

      rec.onresult = (e) => {
        const transcript = e.results[0][0].transcript;
        const ta = window._vaTa || document.querySelector('textarea');
        if (ta) {
          const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
          setter.call(ta, transcript);
          ta.dispatchEvent(new Event('input', { bubbles: true }));
        }
        statusEl.textContent = '';
      };

      rec.onend = () => { micBtn.classList.remove('active'); };
      rec.onerror = (e) => {
        micBtn.classList.remove('active');
        statusEl.textContent = 'Mic: ' + e.error;
        setTimeout(() => { statusEl.textContent = ''; }, 3000);
      };
    } else {
      micBtn.style.opacity = '0.3';
      micBtn.title = 'Speech input not supported in this browser';
    }

    // ── Text-to-Speech ────────────────────────────────────────
    if (!window.speechSynthesis) {
      ttsBtn.style.opacity = '0.3';
      ttsBtn.title = 'TTS not supported in this browser';
      return;
    }

    let ttsActive = false;

    ttsBtn.addEventListener('click', () => {
      if (ttsActive) {
        window.speechSynthesis.cancel();
        ttsBtn.classList.remove('active');
        ttsBtn.innerHTML = '🔊';
        ttsActive = false;
        return;
      }

      const text = getLastBotText();
      if (!text) {
        statusEl.textContent = 'No answer yet';
        setTimeout(() => { statusEl.textContent = ''; }, 2000);
        return;
      }

      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = 'en-US';
      utterance.rate = 0.95;
      utterance.onstart = () => { ttsBtn.innerHTML = '⏹'; };
      utterance.onend = utterance.onerror = () => {
        ttsBtn.classList.remove('active');
        ttsBtn.innerHTML = '🔊';
        ttsActive = false;
      };
      window.speechSynthesis.speak(utterance);
      ttsBtn.classList.add('active');
      ttsActive = true;
    });
  }

  // ── Grab the last bot message text (Gradio 5 compatible) ────
  function getLastBotText() {
    // Try every known Gradio 4/5 selector pattern
    const attempts = [
      // Gradio 5 type="messages"
      '[data-testid="bot"] .prose',
      '[data-testid="bot"]',
      // Gradio 5 generic
      '.message-bubble-border',
      // Gradio 4
      '.message.bot .prose',
      '.message.bot',
      '.message.assistant',
      // Catch-all: last .message in chatbot
      '.chatbot .message',
      '[data-testid="chatbot"] .message',
    ];

    for (const sel of attempts) {
      const els = document.querySelectorAll(sel);
      if (!els.length) continue;
      // Filter to those inside a chatbot container if possible
      const chatbot = document.querySelector('.chatbot, [data-testid="chatbot"]');
      const candidates = chatbot
        ? [...els].filter(el => chatbot.contains(el))
        : [...els];
      if (!candidates.length) continue;
      const raw = candidates[candidates.length - 1].innerText || '';
      const cleaned = raw.replace(/[#*_`>]/g, '').trim();
      if (cleaned) return cleaned;
    }

    // Last-resort: walk all text nodes inside the chatbot
    const chatbot = document.querySelector('.chatbot, [data-testid="chatbot"]');
    if (chatbot) {
      const text = chatbot.innerText.trim();
      if (text) {
        // Return only the second half (bot turns alternate with user turns)
        const lines = text.split('\\n').filter(l => l.trim());
        return lines.slice(Math.ceil(lines.length / 2)).join(' ').slice(0, 2000) || text.slice(-2000);
      }
    }
    return null;
  }

  // ── Android Chrome: capture beforeinstallprompt ────────────
  let _deferredInstallPrompt = null;
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    _deferredInstallPrompt = e;
    // Show banner immediately if not already dismissed
    if (!localStorage.getItem('va-install-dismissed')) {
      buildInstallBanner();
    }
  });

  // ── "Add to Home Screen" install prompt ──────────────────────
  function buildInstallBanner() {
    if (document.getElementById('va-install-banner')) return;
    const isIOS = /iphone|ipad|ipod/i.test(navigator.userAgent);
    const isAndroid = /android/i.test(navigator.userAgent);
    const isStandalone = window.navigator.standalone === true
      || window.matchMedia('(display-mode: standalone)').matches;
    if (isStandalone) return;                    // already installed
    try { if (localStorage.getItem('va-install-dismissed')) return; } catch(e) {}
    // Show on iOS, Android, and desktop Chrome (beforeinstallprompt fires on desktop too)

    const banner = document.createElement('div');
    banner.id = 'va-install-banner';
    banner.style.cssText = [
      'position:fixed',
      'bottom:0',
      'left:0',
      'right:0',
      'z-index:10000',
      'background:#1e293b',
      'border-top:2px solid #ea580c',
      'padding:12px 16px 12px 14px',
      'display:flex',
      'align-items:center',
      'gap:12px',
      'font-family:-apple-system,sans-serif',
      'font-size:13px',
      'color:#e2e8f0',
      'box-shadow:0 -4px 24px rgba(0,0,0,.65)',
    ].join(';');

    const icon = document.createElement('img');
    icon.src = 'https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant/resolve/main/vahelperlogo.png';
    icon.style.cssText = 'width:40px;height:40px;border-radius:10px;flex-shrink:0;';

    const text = document.createElement('div');
    text.style.cssText = 'flex:1;line-height:1.4;';

    if (_deferredInstallPrompt) {
      // Android Chrome or desktop Chrome — native one-click install
      text.innerHTML = '<strong style="color:#fb923c;">Install VAHelper</strong><br><span style="color:#94a3b8;font-size:12px;">Add to your home screen for the best experience</span>';
      const installBtn = document.createElement('button');
      installBtn.textContent = 'Install';
      installBtn.style.cssText = [
        'background:#ea580c',
        'color:#fff',
        'border:none',
        'border-radius:8px',
        'padding:7px 14px',
        'font-size:13px',
        'font-weight:700',
        'cursor:pointer',
        'flex-shrink:0',
      ].join(';');
      installBtn.addEventListener('click', async () => {
        banner.remove();
        _deferredInstallPrompt.prompt();
        const { outcome } = await _deferredInstallPrompt.userChoice;
        if (outcome === 'accepted') try { localStorage.setItem('va-install-dismissed', '1'); } catch(e) {}
        _deferredInstallPrompt = null;
      });
      banner.appendChild(icon);
      banner.appendChild(text);
      banner.appendChild(installBtn);
    } else if (isIOS) {
      text.innerHTML = '<strong style="color:#fb923c;">Add VAHelper to Home Screen</strong><br><span style="color:#94a3b8;font-size:12px;">Tap <strong>Share ↗</strong> then <strong>"Add to Home Screen"</strong></span>';
      const closeBtn = document.createElement('button');
      closeBtn.innerHTML = '&times;';
      closeBtn.style.cssText = 'background:none;border:none;color:#64748b;font-size:24px;cursor:pointer;padding:0 4px;line-height:1;flex-shrink:0;';
      closeBtn.addEventListener('click', () => {
        banner.remove();
        try { localStorage.setItem('va-install-dismissed', '1'); } catch(e) {}
      });
      banner.appendChild(icon);
      banner.appendChild(text);
      banner.appendChild(closeBtn);
    } else if (isAndroid) {
      // Android without beforeinstallprompt (Samsung Browser etc.)
      text.innerHTML = '<strong style="color:#fb923c;">Install VAHelper</strong><br><span style="color:#94a3b8;font-size:12px;">Tap ⋮ menu then <strong>"Add to Home Screen"</strong></span>';
      const closeBtn = document.createElement('button');
      closeBtn.innerHTML = '&times;';
      closeBtn.style.cssText = 'background:none;border:none;color:#64748b;font-size:24px;cursor:pointer;padding:0 4px;line-height:1;flex-shrink:0;';
      closeBtn.addEventListener('click', () => {
        banner.remove();
        try { localStorage.setItem('va-install-dismissed', '1'); } catch(e) {}
      });
      banner.appendChild(icon);
      banner.appendChild(text);
      banner.appendChild(closeBtn);
    } else {
      return; // desktop without install prompt — nothing to show
    }

    document.body.appendChild(banner);
  }

  // Build bar immediately + retry in case body isn't ready
  if (document.body) {
    buildBar();
    buildInstallBanner();
  } else {
    document.addEventListener('DOMContentLoaded', () => { buildBar(); buildInstallBanner(); });
  }
  // Also rebuild speech bar if it disappears (Gradio re-renders)
  setInterval(() => { if (!document.getElementById('va-speech-bar')) buildBar(); }, 3000);
}
"""


PWA_HEAD = """
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black">
<meta name="apple-mobile-web-app-title" content="VAHelper">
<meta name="theme-color" content="#0f172a">
<link rel="icon" type="image/png" href="https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant/resolve/main/vahelperlogo.png">
<link rel="apple-touch-icon" sizes="192x192" href="https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant/resolve/main/vahelperlogo.png">
<link rel="apple-touch-icon" sizes="512x512" href="https://huggingface.co/spaces/wiljasonhurley/va-claims-assistant/resolve/main/vahelperlogo.png">
<link rel="manifest" href="/file=manifest.json">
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
        gr.HTML("<p style='color:#94a3b8;font-size:13px;margin:0 0 12px;'>The VA applies each rating to your <strong>remaining</strong> whole person — not a simple sum.</p>" + _va_disclaimer_html("#94a3b8"))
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

    with gr.Tab("💵 Payment Estimator"):
        gr.HTML(
            "<p style='color:#94a3b8;font-size:13px;margin:0 0 14px;'>"
            "Estimate your monthly VA disability compensation based on your combined "
            "rating and family situation. Based on <strong style='color:#e2e8f0;'>2026 VA rates</strong> (effective Dec 1, 2025)."
            "</p>"
            + _va_disclaimer_html("#94a3b8", with_rates=True)
        )
        with gr.Row():
            pay_rating = gr.Dropdown(
                choices=[f"{r}%" for r in range(10, 110, 10)],
                value="70%",
                label="Combined Disability Rating",
                scale=2,
            )
            pay_status = gr.Dropdown(
                choices=[
                    "Single",
                    "Married",
                    "Married — Spouse receives Aid & Attendance",
                ],
                value="Single",
                label="Marital Status",
                scale=3,
            )
        with gr.Row():
            pay_c_u18 = gr.Slider(
                minimum=0, maximum=8, step=1, value=0,
                label="Children under 18",
            )
            pay_c_school = gr.Slider(
                minimum=0, maximum=4, step=1, value=0,
                label="School-age children 18–23 (in qualifying program)",
            )
        pay_btn = gr.Button("Calculate Payment", variant="primary")
        pay_out = gr.HTML(
            "<p style='color:#64748b;font-size:13px;'>Select your rating and dependents, then press Calculate.</p>"
        )
        pay_btn.click(
            fn=calculate_va_payment,
            inputs=[pay_rating, pay_status, pay_c_u18, pay_c_school],
            outputs=pay_out,
        )
        pay_rating.change(
            fn=calculate_va_payment,
            inputs=[pay_rating, pay_status, pay_c_u18, pay_c_school],
            outputs=pay_out,
        )
        pay_status.change(
            fn=calculate_va_payment,
            inputs=[pay_rating, pay_status, pay_c_u18, pay_c_school],
            outputs=pay_out,
        )
        pay_c_u18.change(
            fn=calculate_va_payment,
            inputs=[pay_rating, pay_status, pay_c_u18, pay_c_school],
            outputs=pay_out,
        )
        pay_c_school.change(
            fn=calculate_va_payment,
            inputs=[pay_rating, pay_status, pay_c_u18, pay_c_school],
            outputs=pay_out,
        )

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
      <br>
      <small style="color:#94a3b8;font-size:11px;">
        Not legal or financial advice. VAHelper is not affiliated with the Department of Veterans Affairs.
        Official VA rates: <a href="{VA_RATES_SOURCE_URL}" target="_blank" rel="noopener"
        style="color:#94a3b8;text-decoration:underline;">va.gov</a> ({VA_RATES_DATE}).
      </small>
    </div>'''
    )

demo.launch(allowed_paths=["manifest.json"])
