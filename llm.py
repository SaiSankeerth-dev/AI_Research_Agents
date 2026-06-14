"""
llm.py — Local LLM interface via Ollama (http://localhost:11434).
No API keys, no cloud, no telemetry. Pure stdlib (urllib) so the only
hard dependency for inference is Ollama itself.
"""

import json
import os
import urllib.request
import urllib.error
import time

OLLAMA_URL = "http://localhost:11434/api/chat"

# Disable reasoning-model "thinking" monologue (Qwen3 etc.). The long internal
# chain-of-thought is the main cause of slowness on CPU-only machines: the
# model emits hundreds of tokens of musing before the real answer. Prepending
# /no_think to the system prompt turns it off for Qwen3. Harmless for models
# that don't recognize it. Override with NO_THINK=0 if you ever want it back.
NO_THINK = os.environ.get("NO_THINK", "1") != "0"

# Between-token timeout (seconds). Streaming means this applies per chunk, not
# to the whole generation. Raise via OLLAMA_TIMEOUT for very slow machines.
DEFAULT_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "180"))


class OllamaError(RuntimeError):
    pass


def chat(messages, model="qwen3:8b", temperature=0.4, max_retries=3,
         num_ctx=8192, timeout=None):
    """
    Send a STREAMING chat request to the local Ollama server and return the
    assistant text. Streaming means `timeout` applies between chunks, not to
    the whole generation. keep_alive holds the model in RAM between agent
    calls. /no_think (when NO_THINK) suppresses the slow reasoning monologue.
    """
    if timeout is None:
        timeout = DEFAULT_TIMEOUT
    msgs = [dict(m) for m in messages]
    if NO_THINK and msgs and msgs[0].get("role") == "system":
        if "/no_think" not in msgs[0]["content"]:
            msgs[0]["content"] = "/no_think\n" + msgs[0]["content"]
    payload = {
        "model": model,
        "messages": msgs,
        "stream": True,
        "keep_alive": "30m",
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
    }
    data = json.dumps(payload).encode("utf-8")

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                OLLAMA_URL, data=data,
                headers={"Content-Type": "application/json"},
            )
            parts = []
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for line in resp:
                    if not line.strip():
                        continue
                    obj = json.loads(line.decode("utf-8"))
                    if "message" in obj:
                        parts.append(obj["message"].get("content", ""))
                    if obj.get("done"):
                        break
            return _strip_thinking("".join(parts)).strip()
        except urllib.error.URLError as e:
            last_err = e
            if attempt == 1 and "refused" in str(e).lower():
                raise OllamaError(
                    "Cannot reach Ollama at localhost:11434.\n"
                    "  1. Install:  https://ollama.com/download\n"
                    "  2. Start:    ollama serve\n"
                    "  3. Pull a model, e.g.:  ollama pull qwen3:14b"
                ) from e
            time.sleep(2 * attempt)
        except (KeyError, json.JSONDecodeError, TimeoutError, OSError) as e:
            last_err = e
            time.sleep(2 * attempt)

    raise OllamaError(
        f"Ollama request failed after {max_retries} attempts: {last_err}\n"
        "If this is a timeout, the model may be too large for your RAM — "
        "try a smaller one, e.g.:  python main.py --model qwen3:8b")


def ask(system, user, **kw):
    """Single-turn convenience wrapper."""
    return chat(
        [{"role": "system", "content": system},
         {"role": "user", "content": user}],
        **kw,
    )


def ask_json(system, user, **kw):
    """
    Ask for strict JSON and parse it. Retries once with a repair prompt
    if the model returns malformed JSON (common with local models).
    """
    raw = ask(system + "\nRespond with VALID JSON only. No markdown fences, "
              "no commentary.", user, **kw)
    for candidate in (raw, _strip_fences(raw)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    # one repair attempt
    repaired = ask(
        "You fix malformed JSON. Output only the corrected JSON.",
        raw, temperature=0.0, **{k: v for k, v in kw.items() if k != "temperature"},
    )
    return json.loads(_strip_fences(repaired))


def ask_json_validated(system, user, required_keys, max_tries=3, **kw):
    """
    Like ask_json but guarantees the result is a dict containing every key in
    required_keys. Re-asks (with escalating firmness) up to max_tries before
    raising, so a single malformed/incomplete local-model reply can never
    silently propagate a broken artifact downstream.
    """
    last = None
    for attempt in range(1, max_tries + 1):
        firmness = "" if attempt == 1 else (
            f"\nYour previous reply was missing required keys "
            f"{required_keys}. Return ALL of them this time. JSON only.")
        try:
            obj = ask_json(system + firmness, user, **kw)
        except (json.JSONDecodeError, ValueError) as e:
            last = e
            continue
        if isinstance(obj, dict) and all(k in obj for k in required_keys):
            return obj
        last = ValueError(
            f"missing keys: {[k for k in required_keys if k not in obj]}")
    raise ValueError(
        f"Agent did not return a valid artifact after {max_tries} tries "
        f"({last}). This usually means the local model is too small or is a "
        f"coder model. Try a general instruct model, e.g. --model qwen3:14b.")


def _strip_thinking(text):
    """Remove <think>...</think> blocks emitted by reasoning models (Qwen3
    etc.) so chain-of-thought never leaks into the manuscript."""
    import re as _re
    return _re.sub(r"<think>.*?</think>", "", text, flags=_re.DOTALL)


def _strip_fences(text):
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()
