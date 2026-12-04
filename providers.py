"""Shared provider definitions and a streaming chat call with timing."""
import json
import os
import time
import uuid
from pathlib import Path

import httpx

CFG = Path.home() / ".config" / "llm-bench"


def _env(path, name):
    if name in os.environ:
        return os.environ[name]
    for line in (CFG / path).read_text().splitlines():
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip()
    raise SystemExit(f"{name} not found")


PROVIDERS = {
    "deepseek": dict(
        url="https://api.deepseek.com/chat/completions",
        model="deepseek-flash",
        key=lambda: os.environ["DEEPSEEK_API_KEY"],
    ),
    "ollama": dict(
        url="https://ollama.com/v1/chat/completions",
        model="deepseek-v4.1-flash",
        key=lambda: _env("ollama.env", "OLLAMA_API_KEY"),
    ),
    "opencode-go": dict(
        url="https://opencode.ai/inference/go/openai/v1/chat/completions",
        model="deepseek-v4.1-flash",
        key=lambda: _env("opencode-go.env", "OPENCODE_GO_API_KEY"),
    ),
    "openrouter": dict(
        url="https://openrouter.ai/api/v1/chat/completions",
        model="deepseek/deepseek-v4.1-flash",
        key=lambda: _env("openrouter.env", "OPENROUTER_API_KEY"),
    ),
    "qwencloud": dict(
        url="https://token-plan.maas.qwencloudapi.com/compatible-mode/v1/chat/completions",
        model="deepseek-v4.1-flash-1017",
        key=lambda: _env("qwencloud.env", "QWENCLOUD_API_KEY"),
    ),
}

PROVIDERS["otari"] = dict(
    url="https://eu.api.otari.ai/api/v1/chat/completions",
    model="deepseek/deepseek-v4.1-flash-1017",
    key=lambda: os.environ["OTARI_API_KEY"],
)

UA = "llm-bench/0.1 (provider parity check)"


def make_client():
    return httpx.Client(timeout=httpx.Timeout(600, connect=30), trust_env=True)


def chat(client, provider, messages, thinking=True, max_tokens=8192,
         extra=None, session=None):
    """Stream one chat completion; return dict with text, reasoning, timings, usage."""
    p = PROVIDERS[provider]
    body = {
        "model": p["model"],
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "thinking": {"type": "enabled" if thinking else "disabled"},
    }
    # Ollama ignores `thinking`; it needs reasoning_effort=none to disable it.
    if provider == "ollama" and not thinking:
        body["reasoning_effort"] = "none"
    # OpenRouter ignores `thinking` too; its own switch is `reasoning.enabled`.
    if provider == "openrouter" and not thinking:
        body["reasoning"] = {"enabled": False}
    # A stable session_id keeps OpenRouter on one upstream, so its cache is reused.
    if provider == "openrouter" and session:
        body["session_id"] = session
    if provider == "otari":
        body.pop("thinking")
        body["reasoning_effort"] = "high" if thinking else "none"
    if extra:
        body.update(extra)
    headers = {
        "Authorization": "Bearer " + p["key"](),
        "User-Agent": UA,
        "x-opencode-session": session or str(uuid.uuid4()),
    }
    if provider == "otari":
        headers.pop("x-opencode-session")
        if session:
            headers["Otari-Conversation-Id"] = session
    out = dict(provider=provider, content="", reasoning="", tool_calls={},
               usage=None, model=None, error=None, finish=None)
    t0 = time.perf_counter()
    first_any = first_content = None
    chunks = 0
    try:
        with client.stream("POST", p["url"], json=body, headers=headers) as r:
            out["status"] = r.status_code
            if r.status_code != 200:
                if provider == "otari":
                    out["error"] = f"HTTP {r.status_code}"
                else:
                    out["error"] = r.read().decode(errors="replace")[:500]
                out["total_s"] = time.perf_counter() - t0
                return out
            if provider == "otari":
                out["upstream"] = r.headers.get("Otari-Provider")
                out["upstream_model"] = r.headers.get("Otari-Model")
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if provider == "otari" and ev.get("error"):
                    out["error"] = "Otari returned an error in the stream"
                    break
                if ev.get("model"):
                    out["model"] = ev["model"]
                if ev.get("system_fingerprint"):
                    out["fp"] = ev["system_fingerprint"]
                if ev.get("provider"):  # OpenRouter names the upstream that served it
                    out["upstream"] = ev["provider"]
                if ev.get("usage"):
                    out["usage"] = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    now = time.perf_counter()
                    rc = d.get("reasoning_content") or d.get("reasoning")
                    if not rc and provider == "otari":
                        fields = d.get("provider_specific_fields") or {}
                        rc = fields.get("reasoning_content")
                    c = d.get("content")
                    if rc:
                        out["reasoning"] += rc
                    if c:
                        out["content"] += c
                        if first_content is None:
                            first_content = now
                    for tc in d.get("tool_calls") or []:
                        slot = out["tool_calls"].setdefault(
                            tc.get("index", 0), {"name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                        if first_content is None:
                            first_content = now
                    if (rc or c or d.get("tool_calls")) and first_any is None:
                        first_any = now
                    if rc or c or d.get("tool_calls"):
                        chunks += 1
                    if ch.get("finish_reason"):
                        out["finish"] = ch["finish_reason"]
    except Exception as e:  # network errors are data for the report
        out["error"] = f"{type(e).__name__}: {e}"[:500]
    if provider == "otari" and not out["error"] and not (out["finish"] and out["usage"]):
        out["error"] = "Incomplete Otari stream (missing finish reason or usage)"
    t1 = time.perf_counter()
    out["total_s"] = t1 - t0
    out["ttft_s"] = (first_any - t0) if first_any else None
    out["ttfc_s"] = (first_content - t0) if first_content else None
    out["chunks"] = chunks
    gen = (t1 - first_any) if first_any else None
    ct = (out["usage"] or {}).get("completion_tokens")
    out["out_tps"] = (ct / gen) if (ct and gen and gen > 0.05) else None
    out["tool_calls"] = list(out["tool_calls"].values())
    return out
