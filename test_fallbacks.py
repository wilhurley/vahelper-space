#!/usr/bin/env python3
"""
VAHelper Inference Fallback Test Script
Tests each inference tier independently and simulates fallback scenarios.

Usage:
    python test_fallbacks.py [--tier 0|1|1.5|2|all] [--simulate-tier0-down]

Requires: requests (pip install requests)
Env vars (optional — reads from .env if present):
    LOCAL_OLLAMA_URL, LOCAL_OLLAMA_MODEL, HF_ENDPOINT_URL, VA_HF_TOKEN,
    RUNPOD_ENDPOINT_ID, RUNPOD_API_KEY
"""

import os
import sys
import time
import json
import argparse
import requests
from dotenv import load_dotenv  # optional — wrap in try/except

try:
    load_dotenv()
except Exception:
    pass  # dotenv not installed, use env vars directly

# ── Config (mirrors app.py) ──────────────────────────────────────────────────
LOCAL_OLLAMA_URL   = os.environ.get("LOCAL_OLLAMA_URL", "").rstrip("/")
LOCAL_OLLAMA_MODEL = os.environ.get("LOCAL_OLLAMA_MODEL", "va-qwen25-3b")
HF_ENDPOINT_URL    = os.environ.get("HF_ENDPOINT_URL", "").rstrip("/")
HF_TOKEN           = os.environ.get("VA_HF_TOKEN", "")
RUNPOD_ENDPOINT    = os.environ.get("RUNPOD_ENDPOINT_ID", "")
RUNPOD_KEY         = os.environ.get("RUNPOD_API_KEY", "")

# Simple test question
TEST_MSG = "What is the VA combined disability rating formula?"
SYSTEM   = "You are a VA claims assistant. Answer briefly and accurately."

# ChatML prompt for tiers that need it
def _build_prompt(user_msg):
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

# ── Color helpers ────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RESET  = "\033[0m"

def ok(msg):   print(f"{GREEN}  ✓ {msg}{RESET}")
def fail(msg): print(f"{RED}  ✗ {msg}{RESET}")
def warn(msg): print(f"{YELLOW}  ! {msg}{RESET}")
def info(msg): print(f"{CYAN}  → {msg}{RESET}")

# ── Tier 0: Local Ollama ─────────────────────────────────────────────────────
def test_tier0(url_override=None):
    print(f"\n{'='*60}")
    print("TIER 0 — Local RTX 5080 → Ollama (Cloudflare Tunnel)")
    print('='*60)

    url = url_override if url_override is not None else LOCAL_OLLAMA_URL

    if not url:
        warn("LOCAL_OLLAMA_URL not set — tier 0 is disabled, will skip to next tier.")
        return False

    info(f"URL: {url}")
    info(f"Model: {LOCAL_OLLAMA_MODEL}")

    # 1. Health check
    try:
        t0 = time.time()
        r = requests.get(f"{url}/api/tags", timeout=10)
        elapsed = (time.time() - t0) * 1000
        r.raise_for_status()
        models = [m.get("name") for m in r.json().get("models", [])]
        ok(f"Health check passed ({elapsed:.0f}ms) — {len(models)} model(s) available")
        if models:
            info(f"Models: {', '.join(models)}")
    except Exception as e:
        fail(f"Health check failed: {e}")
        return False

    # 2. Model availability
    if LOCAL_OLLAMA_MODEL not in " ".join(models):
        warn(f"Model '{LOCAL_OLLAMA_MODEL}' not found in model list. Chat may fail.")

    # 3. Inference test
    try:
        t0 = time.time()
        payload = {
            "model": LOCAL_OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user",   "content": TEST_MSG},
            ],
            "stream": False,
            "options": {"num_predict": 100, "temperature": 0.4},
        }
        r = requests.post(f"{url}/api/chat", json=payload, timeout=60)
        elapsed = (time.time() - t0) * 1000
        r.raise_for_status()
        data = r.json()
        text = data.get("message", {}).get("content", "").strip()
        if text:
            ok(f"Inference success ({elapsed:.0f}ms)")
            info(f"Response preview: {text[:120]}...")
            return True
        else:
            fail("Inference returned empty response")
            return False
    except Exception as e:
        fail(f"Inference failed: {e}")
        return False


# ── Tier 1: ZeroGPU ──────────────────────────────────────────────────────────
def test_tier1():
    print(f"\n{'='*60}")
    print("TIER 1 — ZeroGPU (HF A10G, requires @spaces.GPU)")
    print('='*60)
    warn("ZeroGPU can only be tested from inside the HuggingFace Space.")
    warn("To test: deploy the Space and check logs for ZeroGPU tier activation.")
    warn("Tip: set LOCAL_OLLAMA_URL='' temporarily to force fall-through to ZeroGPU.")
    return None  # Can't test locally


# ── Tier 1.5: HF Inference Endpoint ─────────────────────────────────────────
def test_tier15():
    print(f"\n{'='*60}")
    print("TIER 1.5 — HF Inference Endpoint (scale-to-zero)")
    print('='*60)

    if not HF_ENDPOINT_URL:
        warn("HF_ENDPOINT_URL not set — tier 1.5 is disabled.")
        return False

    info(f"Endpoint: {HF_ENDPOINT_URL}")
    info(f"Token: {'set (' + HF_TOKEN[:8] + '...)' if HF_TOKEN else 'NOT SET'}")

    prompt = _build_prompt(TEST_MSG)

    try:
        t0 = time.time()
        r = requests.post(
            HF_ENDPOINT_URL,
            headers={"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"},
            json={"inputs": prompt, "parameters": {"max_new_tokens": 100, "temperature": 0.4}},
            timeout=120,
        )
        elapsed = (time.time() - t0) * 1000

        if r.status_code == 503:
            warn(f"Endpoint returned 503 — model is scaling up. Wait ~30s and retry.")
            info(f"Response: {r.text[:200]}")
            return False

        r.raise_for_status()
        data = r.json()

        if isinstance(data, list):
            text = data[0].get("generated_text", "")
        else:
            text = data.get("generated_text", "")

        # Strip echoed prompt
        marker = "<|im_start|>assistant\n"
        if marker in text:
            text = text.split(marker)[-1]
        for stop in ["<|im_end|>", "<|im_start|>"]:
            text = text.split(stop)[0]
        text = text.strip()

        if text:
            ok(f"Inference success ({elapsed:.0f}ms)")
            info(f"Response preview: {text[:120]}...")
            return True
        else:
            fail("Inference returned empty text after stripping prompt")
            info(f"Raw response: {json.dumps(data)[:300]}")
            return False

    except Exception as e:
        fail(f"HF Endpoint failed: {e}")
        return False


# ── Tier 2: RunPod ────────────────────────────────────────────────────────────
def test_tier2():
    print(f"\n{'='*60}")
    print("TIER 2 — RunPod Serverless")
    print('='*60)

    if not RUNPOD_ENDPOINT or not RUNPOD_KEY:
        warn("RUNPOD_ENDPOINT_ID or RUNPOD_API_KEY not set — tier 2 is disabled.")
        return False

    info(f"Endpoint ID: {RUNPOD_ENDPOINT}")
    info(f"API Key: {RUNPOD_KEY[:8]}...")

    prompt = _build_prompt(TEST_MSG)

    try:
        t0 = time.time()
        r = requests.post(
            f"https://api.runpod.io/v2/{RUNPOD_ENDPOINT}/runsync",
            headers={"Authorization": f"Bearer {RUNPOD_KEY}"},
            json={"input": {"prompt": prompt, "max_tokens": 100}},
            timeout=120,
        )
        elapsed = (time.time() - t0) * 1000
        r.raise_for_status()
        data = r.json()

        output = data.get("output") or data
        if isinstance(output, dict):
            text = output.get("text", "").strip()
        else:
            text = str(output).strip()

        marker = "<|im_start|>assistant\n"
        if marker in text:
            text = text.split(marker)[-1]
        for stop in ["<|im_end|>", "<|im_start|>"]:
            text = text.split(stop)[0]
        text = text.strip()

        if text:
            ok(f"Inference success ({elapsed:.0f}ms)")
            info(f"Response preview: {text[:120]}...")
            return True
        else:
            fail("RunPod returned empty response")
            info(f"Raw output: {json.dumps(data)[:300]}")
            return False

    except Exception as e:
        fail(f"RunPod failed: {e}")
        return False


# ── Simulate: Tier 0 down → full fallback chain ───────────────────────────────
def test_simulate_tier0_down():
    print(f"\n{'='*60}")
    print("SIMULATION — Tier 0 (Ollama) DOWN → testing fallback chain")
    print('='*60)
    warn("Simulating LOCAL_OLLAMA_URL pointing to unreachable host...")
    
    # Test Tier 0 with bogus URL to confirm it gracefully fails
    t0_ok = test_tier0(url_override="http://localhost:12345")
    if not t0_ok:
        ok("Tier 0 correctly failed (as expected in simulation)")
    else:
        fail("Tier 0 should have failed but didn't — check simulation URL")

    # Now test the remaining tiers in sequence
    print("\n--- Fallback chain test ---")
    t15_ok = test_tier15()
    t2_ok  = test_tier2()

    print(f"\n{'='*60}")
    print("SIMULATION RESULTS")
    print('='*60)
    print(f"  Tier 0 (Ollama down):        {'GRACEFUL FAIL ✓' if not t0_ok else 'UNEXPECTED PASS'}")
    print(f"  Tier 1 (ZeroGPU):            UNTESTABLE locally — needs HF Space")
    print(f"  Tier 1.5 (HF Endpoint):      {'PASS ✓' if t15_ok else 'FAIL / NOT CONFIGURED'}")
    print(f"  Tier 2 (RunPod):             {'PASS ✓' if t2_ok else 'FAIL / NOT CONFIGURED'}")

    if t15_ok or t2_ok:
        ok("Fallback chain has at least one working tier — users won't hit dead end")
    else:
        fail("ALL fallback tiers failed or unconfigured — users will see error message")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="VAHelper inference tier tester")
    parser.add_argument(
        "--tier",
        choices=["0", "1", "1.5", "2", "all"],
        default="all",
        help="Which tier to test (default: all)",
    )
    parser.add_argument(
        "--simulate-tier0-down",
        action="store_true",
        help="Simulate Tier 0 being down and test the fallback chain",
    )
    args = parser.parse_args()

    print(f"\n{CYAN}VAHelper Inference Tier Test{RESET}")
    print(f"Test question: \"{TEST_MSG}\"\n")

    if args.simulate_tier0_down:
        test_simulate_tier0_down()
        return

    if args.tier in ("0", "all"):
        test_tier0()

    if args.tier in ("1", "all"):
        test_tier1()

    if args.tier in ("1.5", "all"):
        test_tier15()

    if args.tier in ("2", "all"):
        test_tier2()

    if args.tier == "all":
        print(f"\n{'='*60}")
        print("SUMMARY")
        print('='*60)
        print("Run with --simulate-tier0-down to test the full fallback chain.")
        print("To test ZeroGPU (Tier 1): deploy to HF Space and monitor logs.")


if __name__ == "__main__":
    main()
