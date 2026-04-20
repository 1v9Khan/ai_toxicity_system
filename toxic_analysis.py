#!/usr/bin/env python3
"""
Game Teammate Sentiment Classifier (GUI) using Ollama (qwen2.5:1.5b)

This tool analyzes short snippets of in-game chat/voice transcriptions and
classifies whether the player is being a positive or negative teammate.

- Model: qwen2.5:1.5b via Ollama HTTP API
- Output: JSON with label, confidence, rationale, and quoted evidence
- GUI: Tkinter (bundled with Python)

Design goals:
- Functional and robust: clear separation of concerns (UI, API, parsing, logic)
- Complete error handling with user-friendly messages in the UI
- KISS/DRY/SOLID-ish: small cohesive classes; no placeholders
- Extensible: drop-in replacement of the model or rules

Author: You
"""

from __future__ import annotations

import atexit
import json
import os
import re
import signal
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests
import tkinter as tk
from tkinter import ttk, messagebox


# --------------------------- Configuration -----------------------------------

MODEL_NAME = "qwen2.5:1.5b"
OLLAMA_HOST = "http://localhost:11434"
CHAT_ENDPOINT = f"{OLLAMA_HOST}/api/chat"
TAGS_ENDPOINT = f"{OLLAMA_HOST}/api/tags"

# Timeouts & budgets (seconds/chars)
MODEL_CHECK_TIMEOUT_S = 5
CLASSIFY_TIMEOUT_S = int(os.getenv("CLASSIFY_TIMEOUT_S", "30"))
CHAR_BUDGET = int(os.getenv("CHAR_BUDGET", "8000"))

# Threads/batch tuned for local
CPU_THREADS = max(1, (os.cpu_count() or 4))
BATCH_SIZE = int(os.getenv("OLLAMA_BATCH_SIZE", "32"))
KEEP_ALIVE_MINUTES = int(os.getenv("OLLAMA_KEEP_ALIVE_MINUTES", "10"))

# Inference options: small JSON â†’ small cap + deterministic defaults
OLLAMA_OPTIONS = {
    "temperature": 0.1,        # lower = more deterministic
    "top_p": 0.85,
    "top_k": 50,
    "repeat_penalty": 1.05,    # discourage rambling
    "num_ctx": 4096,
    "num_predict": 128,        # plenty for our tiny JSON
    "num_thread": CPU_THREADS,
    "num_batch": BATCH_SIZE,
    "seed": 1337,              # deterministic runs
}

# System prompt to steer the model. Keep it short, specific, and testable.
SYSTEM_PROMPT = """You are a strict referee for team communication in competitive multiplayer games.
Given player utterances (short chat/voice lines), decide whether the player is being a
positive teammate, negative teammate, neutral, or mixed.

Definitions:
- Positive teammate: constructive, supportive, ownership-taking, calm, coordinating.
- Negative teammate: insults, harassment, slurs, blame-shifting, threats, griefing, quitting.
- Neutral: factual/status updates without tone or value judgement.
- Mixed: clearly both positive and negative elements.

Rules:
- Focus only on the given lines, not imagined context.
- Ignore game skill; judge tone/intent and team impact.
- Quote the exact fragments that justify your decision.
- Output STRICT JSON only (no markdown, no code fences).

JSON schema:
{
  "label": "positive" | "negative" | "neutral" | "mixed",
  "confidence": number,               // 0.0 to 1.0
  "rationale": string,                // 1-3 sentences
  "quotes": string[]                  // short evidence snippets from input
}
"""

# Robust classification constants
ALLOWED_LABELS = {"positive", "negative", "neutral", "mixed"}
MAX_RETRIES = int(os.getenv("OLLAMA_MAX_RETRIES", "2"))

# Ask Ollama to validate against this strict schema (supported in recent Ollama)
CLASSIFICATION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label", "confidence", "rationale", "quotes"],
    "properties": {
        "label": {"type": "string", "enum": sorted(list(ALLOWED_LABELS))},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "rationale": {"type": "string"},
        "quotes": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 0,
            "maxItems": 8
        },
    },
}

# A tiny reminder injected on retry if the first output was invalid
REPAIR_REMINDER = (
    "Return ONLY a single JSON object that matches the schema exactly. "
    "Do not include markdown, code fences, comments, or extra keys."
)


# --------------------------- Utilities ---------------------------------------

def sanitize_and_trim(text: str) -> str:
    """
    Normalize newlines, drop NULs, collapse very long blank runs, and enforce a char budget.
    """
    t = text.replace("\x00", " ").replace("\r\n", "\n")
    t = "\n".join(line.rstrip() for line in t.splitlines())
    # collapse 3+ blank lines â†’ 2
    t = re.sub(r"\n{3,}", "\n\n", t)
    # keep the most recent content if over budget
    if len(t) > CHAR_BUDGET:
        t = t[-CHAR_BUDGET:]
    return t.strip()


# --------------------------- Cleanup (process-wide) ---------------------------

# We keep a global registry of models we've touched, and an idempotent cleanup
# routine that unloads them from Ollama. This gets invoked on:
#  - normal exit (atexit),
#  - SIGINT/SIGTERM/SIGHUP/SIGBREAK (Ctrl+C / termination),
#  - any uncaught exception (sys.excepthook),
#  - Tkinter callback exceptions (App.report_callback_exception).

SEEN_MODELS: set[str] = set()
_SHUTDOWN_LOCK = threading.Lock()
_SHUTDOWN_DONE = False


def register_seen_model(name: str) -> None:
    """Record that we used a model this session."""
    if name:
        SEEN_MODELS.add(name)


def _http_unload_model(model: str, timeout: float = 3.0) -> None:
    """
    Issue best-effort unload to Ollama. Uses both chat and generate endpoints
    with keep_alive=0 to force an unload.
    """
    try:
        # Preferred: /api/chat with empty messages
        requests.post(
            CHAT_ENDPOINT,
            json={"model": model, "messages": [], "keep_alive": 0, "stream": False},
            timeout=timeout,
        ).raise_for_status()
        return
    except Exception:
        pass
    try:
        # Fallback: /api/generate with empty prompt
        gen_url = CHAT_ENDPOINT.replace("/api/chat", "/api/generate")
        requests.post(
            gen_url,
            json={"model": model, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=timeout,
        ).raise_for_status()
    except Exception:
        pass  # never raise during shutdown


def unload_all_models() -> None:
    """
    Idempotent, process-wide cleanup: unload every model we touched so no VRAM/CPU is kept.
    Safe to call multiple times and from any thread/signal handler.
    """
    global _SHUTDOWN_DONE
    with _SHUTDOWN_LOCK:
        if _SHUTDOWN_DONE:
            return
        models = list(SEEN_MODELS) or [MODEL_NAME]
        for m in models:
            try:
                _http_unload_model(m, timeout=3.0)
            except Exception:
                pass
        _SHUTDOWN_DONE = True


# Register atexit immediately (covers normal interpreter termination)
atexit.register(unload_all_models)


def _signal_handler(signum, frame):
    """
    Handle termination signals (Ctrl+C etc.): unload models, then exit fast.
    Use os._exit after best-effort cleanup to avoid being blocked by UI loops.
    """
    try:
        unload_all_models()
    finally:
        # Try to close Tk gracefully if present
        try:
            if tk._default_root is not None:
                try:
                    tk._default_root.quit()
                except Exception:
                    pass
        except Exception:
            pass
        # Exit with code similar to how shells encode signals: 128 + signal
        os._exit(128 + (signum % 128))


# Attach signal handlers where available
for _sig_name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGBREAK"):
    _sig = getattr(signal, _sig_name, None)
    if _sig is not None:
        try:
            signal.signal(_sig, _signal_handler)
        except Exception:
            # Some signals can't be set on some platforms; ignore
            pass


def _excepthook(exctype, value, tb):
    """
    Ensure we unload even on uncaught exceptions; then delegate to default hook.
    """
    try:
        unload_all_models()
    finally:
        sys.__excepthook__(exctype, value, tb)


sys.excepthook = _excepthook


# --------------------------- Data Models -------------------------------------

@dataclass(frozen=True)
class Classification:
    label: str
    confidence: float
    rationale: str
    quotes: List[str]

    @property
    def is_positive_teammate(self) -> Optional[bool]:
        """
        Derive an overall positive/negative boolean if unambiguous.
        Returns:
            True for positive, False for negative, None for neutral/mixed.
        """
        if self.label == "positive":
            return True
        if self.label == "negative":
            return False
        return None


# --------------------------- Core Logic --------------------------------------

class OllamaClient:
    """
    Thin wrapper around the Ollama chat API to talk to a specific model.
    """

    def __init__(self, model: str = MODEL_NAME, endpoint: str = CHAT_ENDPOINT):
        self.model = model
        self.endpoint = endpoint

    def model_is_available(self, timeout: float = MODEL_CHECK_TIMEOUT_S) -> Tuple[bool, Optional[str]]:
        """
        Check if the requested model exists locally and can be loaded.
        """
        try:
            resp = requests.get(TAGS_ENDPOINT, timeout=timeout)
            resp.raise_for_status()
            tags = resp.json().get("models", [])
            names = {m.get("name", "") for m in tags}
            
            if self.model not in names:
                return (False, f"Model '{self.model}' not found in available models")
            
            # Try a quick test to see if the model can actually be loaded
            try:
                test_payload = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": "test"}],
                    "stream": False,
                    "keep_alive": "1m",
                    "options": {"num_predict": 1}  # Just 1 token for quick test
                }
                test_resp = requests.post(self.endpoint, json=test_payload, timeout=10)
                test_resp.raise_for_status()
                return (True, None)
            except Exception as test_e:
                return (False, f"Model '{self.model}' exists but cannot be loaded: {test_e}")
                
        except Exception as e:
            return (False, f"Could not reach Ollama at {TAGS_ENDPOINT}: {e}")

    def classify(self, text: str, timeout: float = CLASSIFY_TIMEOUT_S) -> Classification:
        """
        Call the chat API with a strict JSON schema and parse the result.
        Retries once with a 'repair' reminder if the first response is invalid.
        On persistent schema failure, returns a neutral, low-confidence fallback
        instead of raising (so the UI doesn't crash).
        """
        def _build_payload(user_text: str, add_repair_hint: bool = False) -> Dict[str, Any]:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text if not add_repair_hint else f"{user_text}\n\n{REPAIR_REMINDER}"},
            ]
            return {
                "model": self.model,
                "format": CLASSIFICATION_SCHEMA,   # <-- strict schema enforcement
                "stream": False,
                "keep_alive": f"{KEEP_ALIVE_MINUTES}m",
                "options": OLLAMA_OPTIONS,
                "messages": messages,
            }

        last_error: Optional[str] = None

        for attempt in range(MAX_RETRIES):
            payload = _build_payload(text, add_repair_hint=(attempt > 0))
            try:
                resp = requests.post(self.endpoint, json=payload, timeout=timeout)
                resp.raise_for_status()
            except requests.exceptions.RequestException as e:
                # Hard failure (server/network) â†’ raise immediately
                raise RuntimeError(
                    f"Failed to reach Ollama at {self.endpoint}. "
                    f"Ensure 'ollama serve' is running. Details: {e}"
                ) from e

            # Parse envelope
            try:
                data = resp.json()
            except Exception as e:
                last_error = f"Ollama returned non-JSON HTTP body: {e}"
                continue

            # Non-stream shape: {"message": {"role":"assistant","content": ...}, ...}
            msg = data.get("message", {}) if isinstance(data, dict) else {}
            content = msg.get("content")

            # Some Ollama versions may already return a dict (since we used a schema)
            try:
                if isinstance(content, dict):
                    parsed = content
                elif isinstance(content, str):
                    parsed = self._extract_first_json_object(content)
                else:
                    # Fallback: some servers put JSON at top level "content"
                    top_content = data.get("content")
                    if isinstance(top_content, dict):
                        parsed = top_content
                    elif isinstance(top_content, str):
                        parsed = self._extract_first_json_object(top_content)
                    else:
                        raise RuntimeError(f"Unexpected Ollama response structure: {data}")
            except Exception as e:
                last_error = f"Could not parse JSON from model output: {e}"
                continue

            # Validate/coerce
            label = str(parsed.get("label", "")).lower().strip()
            if label not in ALLOWED_LABELS:
                last_error = f"Model returned invalid label: {label!r}"
                continue

            # Confidence
            confidence_raw = parsed.get("confidence", 0.0)
            try:
                confidence = float(confidence_raw)
            except Exception:
                confidence = 0.0
            confidence = max(0.0, min(1.0, confidence))

            # Rationale and quotes
            rationale = str(parsed.get("rationale", "")).strip()
            quotes = parsed.get("quotes", [])
            if not isinstance(quotes, list):
                quotes = []
            quotes = [str(q) for q in quotes if isinstance(q, (str, int, float))][:8]

            return Classification(
                label=label,
                confidence=confidence,
                rationale=rationale,
                quotes=quotes,
            )

        # If we got here, schema/parse failed even after retry. Return a safe fallback.
        fallback_reason = last_error or "Unknown schema/parse error"
        return Classification(
            label="neutral",
            confidence=0.0,
            rationale=f"Automatic fallback because the model output did not match the schema after {MAX_RETRIES} attempt(s). "
                      f"Details: {fallback_reason}",
            quotes=[],
        )

    @staticmethod
    def _extract_first_json_object(text: Any) -> Dict[str, Any]:
        """
        Extract and load the first JSON object found.
        Accepts an already-parsed dict, a clean JSON string, a fenced block,
        or a chunk with extra chatter.
        """
        if isinstance(text, dict):
            return text

        if not isinstance(text, str):
            raise RuntimeError(f"Expected JSON string or dict, got: {type(text).__name__}")

        # Fast path
        try:
            return json.loads(text)
        except Exception:
            pass

        # Strip code fences if present
        fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE)
        try:
            return json.loads(fenced)
        except Exception:
            pass

        # Greedy brace match
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = text[start : end + 1]
            return json.loads(candidate)

        raise RuntimeError("No JSON object found in model output.")

    def unload_model(self, model_name: Optional[str] = None, timeout: float = 5.0) -> None:
        """
        Instruct Ollama to unload a model from memory immediately.
        Tries /api/chat first (empty messages), then falls back to /api/generate (empty prompt).
        """
        name = (model_name or self.model).strip()
        if not name:
            return
        # Preferred: /api/chat with empty messages
        try:
            requests.post(
                self.endpoint.replace("/api/chat", "/api/chat"),
                json={"model": name, "messages": [], "keep_alive": 0, "stream": False},
                timeout=timeout,
            ).raise_for_status()
            return
        except Exception:
            pass
        # Fallback: /api/generate with empty prompt
        try:
            requests.post(
                self.endpoint.replace("/api/chat", "/api/generate"),
                json={"model": name, "prompt": "", "keep_alive": 0, "stream": False},
                timeout=timeout,
            ).raise_for_status()
        except Exception:
            # Last-resort: ignoreâ€”shutdown must not hang on unload
            pass




# --------------------------- GUI Layer ---------------------------------------

class App(tk.Tk):
    """
    Tkinter application for teammate sentiment classification.
    """

    def __init__(self):
        super().__init__()
        self.title("Teammate Sentiment Classifier (Ollama â€¢ qwen2.5:1.5b)")
        self.geometry("860x640")
        self.minsize(760, 540)

        self._client = OllamaClient()
        self._seen_models: set[str] = set()

        # Handle window close â†’ run unloads first
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Build UI then check model availability
        self._build_widgets()
        self._post_init_check()

    # Catch Tkinter callback exceptions â†’ cleanup + exit
    def report_callback_exception(self, exc, val, tb):
        try:
            self._set_status("Fatal errorâ€¦ cleaning up model memory")
            try:
                # Also log to the output pane (best effort)
                self._append_output("".join(traceback.format_exception(exc, val, tb))[:2000] + "\n")
            except Exception:
                pass
            unload_all_models()
        finally:
            try:
                messagebox.showerror("Unhandled Error", f"{exc.__name__}: {val}")
            except Exception:
                pass
            try:
                self.destroy()
            finally:
                # Ensure the process stops even if mainloop is stubborn
                os._exit(1)

    def _build_widgets(self):
        # Top frame: model/status
        top = ttk.Frame(self, padding=10)
        top.pack(side=tk.TOP, fill=tk.X)

        self.model_var = tk.StringVar(value=MODEL_NAME)
        ttk.Label(top, text="Model:", width=8).pack(side=tk.LEFT)
        self.model_entry = ttk.Entry(top, textvariable=self.model_var, width=30)
        self.model_entry.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(top, text="Check Model", command=self._on_check_model).pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Ready")
        status_lbl = ttk.Label(top, textvariable=self.status_var, foreground="#555")
        status_lbl.pack(side=tk.RIGHT)

        # Middle: input text
        middle = ttk.LabelFrame(self, text="Player Lines (one or many, pasted from chat/voice transcription)", padding=10)
        middle.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.input_text = tk.Text(middle, height=10, wrap=tk.WORD)
        self.input_text.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.input_text.insert(
            "1.0",
            "Example:\n"
            "nice rotate team, weâ€™ve got this\n"
            "group up on point please\n"
            "my bad for overextending, wonâ€™t happen again\n"
        )

        # Controls
        ctrl = ttk.Frame(self, padding=(10, 0))
        ctrl.pack(side=tk.TOP, fill=tk.X)
        self.btn_analyze = ttk.Button(ctrl, text="Analyze", command=self._on_analyze_clicked)
        self.btn_analyze.pack(side=tk.LEFT)
        ttk.Button(ctrl, text="Clear", command=self._on_clear_clicked).pack(side=tk.LEFT, padx=(10, 0))

        # Results
        res = ttk.LabelFrame(self, text="Result", padding=10)
        res.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(10, 10))

        grid = ttk.Frame(res)
        grid.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(grid, text="Label:").grid(row=0, column=0, sticky="w")
        self.label_var = tk.StringVar(value="-")
        self.label_value = ttk.Label(grid, textvariable=self.label_var, font=("TkDefaultFont", 11, "bold"))
        self.label_value.grid(row=0, column=1, sticky="w", padx=(8, 0))

        ttk.Label(grid, text="Confidence:").grid(row=0, column=2, sticky="w", padx=(20, 0))
        self.conf_var = tk.StringVar(value="-")
        ttk.Label(grid, textvariable=self.conf_var).grid(row=0, column=3, sticky="w", padx=(8, 0))

        ttk.Label(grid, text="Positive teammate?").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.posneg_var = tk.StringVar(value="-")
        self.posneg_lbl = ttk.Label(grid, textvariable=self.posneg_var)
        self.posneg_lbl.grid(row=1, column=1, sticky="w", padx=(8, 0), pady=(8, 0))

        # Rationale / quotes as a read-only text box
        ttk.Label(res, text="Rationale & Quotes:").pack(side=tk.TOP, anchor="w", pady=(10, 2))
        self.output_text = tk.Text(res, height=10, wrap=tk.WORD, state="disabled")
        self.output_text.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Footer
        footer = ttk.Frame(self, padding=10)
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        self.footer_var = tk.StringVar(value="")
        ttk.Label(footer, textvariable=self.footer_var, foreground="#777").pack(side=tk.LEFT)

    def _post_init_check(self):
        """
        Check model availability on startup without blocking UI.
        """
        def _check():
            ok, err = self._client.model_is_available()
            if ok:
                self._set_status(f"Model '{self.model_var.get()}' is available.")
            else:
                self._set_status("Model not found or Ollama unreachable.")
                if err:
                    self._append_output(f"[Startup] {err}\n"
                                        f"If the model is missing, run:  ollama pull {self.model_var.get()}\n")
        threading.Thread(target=_check, daemon=True).start()

    def _set_status(self, text: str):
        self.status_var.set(text)

    def _append_output(self, text: str):
        self.output_text.configure(state="normal")
        self.output_text.insert("end", text)
        self.output_text.see("end")
        self.output_text.configure(state="disabled")

    def _on_clear_clicked(self):
        self.input_text.delete("1.0", "end")
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        self.output_text.configure(state="disabled")
        self.label_var.set("-")
        self.conf_var.set("-")
        self.posneg_var.set("-")
        self.posneg_lbl.configure(foreground="")
        self.footer_var.set("")
        self._set_status("Cleared.")

    def _on_check_model(self):
        self._set_status("Checking model...")
        model_name = self.model_var.get().strip()
        self._client.model = model_name or MODEL_NAME

        def _check():
            ok, err = self._client.model_is_available()
            if ok:
                self._set_status(f"Model '{self._client.model}' is available.")
            else:
                msg = f"Model '{self._client.model}' not found or Ollama unreachable."
                if err:
                    msg += f"\n{err}"
                self._set_status(msg)
                messagebox.showwarning("Model Unavailable", msg)

        threading.Thread(target=_check, daemon=True).start()

    def _on_analyze_clicked(self):
        raw = self.input_text.get("1.0", "end")
        text = sanitize_and_trim(raw)
        model_name = self.model_var.get().strip() or MODEL_NAME
        self._seen_models.add(model_name)        # local record (not strictly needed now)
        register_seen_model(model_name)          # global record used by signal/atexit paths
        if not text:
            messagebox.showinfo("No Input", "Please paste one or more lines to analyze.")
            return

        # Lock UI during request
        self.btn_analyze.configure(state="disabled")
        self._set_status("Analyzingâ€¦")

        def _task():
            started = time.time()
            self._client.model = model_name or MODEL_NAME
            try:
                ok, error_msg = self._client.model_is_available()
                if not ok:
                    raise RuntimeError(f"Model unavailable: {error_msg}")
                
                result = self._client.classify(text)
                elapsed = time.time() - started
                self.after(0, lambda: self._update_results(result, elapsed))
                
            except Exception as e:
                # Show error to user
                elapsed = time.time() - started
                error_msg = f"[Error] {e}\nAnalysis failed after {elapsed:.2f}s\n\n"
                self.after(0, lambda: self._show_error(error_msg))

        threading.Thread(target=_task, daemon=True).start()

    def _update_results(self, c: Classification, elapsed_sec: float):
        # Label + confidence
        self.label_var.set(c.label)
        self.conf_var.set(f"{c.confidence:.2f}")

        # Positive teammate? with color cue
        verdict = c.is_positive_teammate
        if verdict is True:
            self.posneg_var.set("Yes (positive)")
            self.posneg_lbl.configure(foreground="#0a7a1f")
        elif verdict is False:
            self.posneg_var.set("No (negative)")
            self.posneg_lbl.configure(foreground="#b00020")
        else:
            self.posneg_var.set("Ambiguous (neutral/mixed)")
            self.posneg_lbl.configure(foreground="#8a6d3b")

        # Rationale + quotes
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.output_text.insert("end", f"[{timestamp}] Analysis completed in {elapsed_sec:.2f}s\n\n")
        self.output_text.insert("end", "Rationale:\n")
        self.output_text.insert("end", f"{c.rationale}\n\n")
        if c.quotes:
            self.output_text.insert("end", "Evidence (quotes):\n")
            for q in c.quotes:
                self.output_text.insert("end", f" â€¢ {q}\n")
        self.output_text.insert("end", "\n")
        self.output_text.configure(state="disabled")

        self.footer_var.set(
            f"Model: {self._client.model} â€¢ Options: "
            f"temp={OLLAMA_OPTIONS['temperature']}, top_p={OLLAMA_OPTIONS['top_p']}, "
            f"num_predict={OLLAMA_OPTIONS['num_predict']}, seed={OLLAMA_OPTIONS['seed']}, "
            f"threads={OLLAMA_OPTIONS['num_thread']}, batch={OLLAMA_OPTIONS['num_batch']}, "
            f"keep_alive={KEEP_ALIVE_MINUTES}m"
        )
        self._set_status("Done.")
        self.btn_analyze.configure(state="normal")

    def _show_error(self, error_msg: str):
        """Display error message to user and reset UI state"""
        # Clear previous results
        self.label_var.set("-")
        self.conf_var.set("-")
        self.posneg_var.set("-")
        self.posneg_lbl.configure(foreground="")
        
        # Show error in output area
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", "end")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.output_text.insert("end", f"[{timestamp}] Analysis failed\n\n")
        self.output_text.insert("end", error_msg)
        self.output_text.configure(state="disabled")
        
        # Update status and footer
        self._set_status("Analysis failed - check output for details")
        self.footer_var.set(f"Model: {self._client.model} â€¢ Error occurred")
        
        # Re-enable analyze button
        self.btn_analyze.configure(state="normal")

    def _on_close(self):
        """Handle window close - unload models before destroying window"""
        # Prevent new requests and give the user feedback
        try:
            self.btn_analyze.configure(state="disabled")
        except Exception:
            pass
        self._set_status("Shutting downâ€¦ freeing model memory")
        self.update_idletasks()

        # Best-effort unload (fast; ~<1s)
        try:
            unload_all_models()
        finally:
            # Destroy window no matter what
            self.destroy()


# --------------------------- Entrypoint --------------------------------------

def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
