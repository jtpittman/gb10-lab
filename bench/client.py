"""Minimal OpenAI-compatible `/v1` HTTP client and workspace tool runner."""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import random
import re
import signal
import statistics as st
import subprocess
import threading
import time
import urllib.error
import urllib.request
from typing import Any

_XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>")


def parse_fallback_xml_tool_calls(content: str) -> list[dict[str, Any]]:
    calls = []
    for idx, m in enumerate(_XML_TOOL_CALL_RE.finditer(content or "")):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and obj.get("name"):
                args = obj.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args)
                calls.append(
                    {
                        "id": f"xml_call_{idx}",
                        "type": "function",
                        "function": {"name": str(obj["name"]), "arguments": args},
                    }
                )
        except Exception:
            continue
    return calls


class OpenAIClient:
    """Stdlib `/v1/chat/completions` client with tool-call and server timing support."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "local",
        model: str | None = None,
        thinking: str = "default",
        reasoning_effort: str = "",
        temperature: float = 0.6,
        top_p: float | None = None,
        top_k: int | None = None,
        preserve_thinking: str = "default",
        thinking_budget: int = 0,
        custom_logit_processor: str = "",
        system_prompt: str = "",
        timeout: int = 1800,
        max_inflight: int = 0,
        max_retries: int = 6,
        retry_base_s: float = 0.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.preserve_thinking = preserve_thinking
        self.thinking_budget = thinking_budget
        self.custom_logit_processor = custom_logit_processor
        self.system_prompt = system_prompt.strip()
        self.timeout = timeout
        self.max_inflight = max_inflight
        self._sem: Any = threading.Semaphore(max_inflight) if max_inflight > 0 else contextlib.nullcontext()
        self.max_retries = max_retries
        self.retry_base_s = retry_base_s
        self.model = model or self.detect_model()

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def detect_model(self) -> str:
        req = urllib.request.Request(f"{self.base_url}/models", headers=self._headers())
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        data = payload.get("data") or []
        if data and isinstance(data[0], dict) and data[0].get("id"):
            return str(data[0]["id"])
        raise RuntimeError(f"Could not detect model from {self.base_url}/models")

    def chat_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 8192,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        thinking: str | None = None,
    ) -> dict[str, Any]:
        temp = self.temperature if temperature is None else temperature
        eff_thinking = self.thinking if thinking is None else thinking
        eff_effort = self.reasoning_effort if reasoning_effort is None else reasoning_effort
        eff_msgs = list(messages)
        if self.system_prompt:
            if eff_msgs and eff_msgs[0].get("role") == "system":
                if self.system_prompt not in eff_msgs[0]["content"]:
                    eff_msgs[0] = {**eff_msgs[0], "content": f"{eff_msgs[0]['content']}\n\n{self.system_prompt}"}
            else:
                eff_msgs.insert(0, {"role": "system", "content": self.system_prompt})

        body: dict[str, Any] = {
            "model": self.model,
            "messages": eff_msgs,
            "max_tokens": max_tokens,
            "temperature": temp,
            "stream": False,
        }
        if self.top_p is not None:
            body["top_p"] = self.top_p
        if self.top_k is not None:
            body["top_k"] = self.top_k
        if tools:
            body["tools"] = tools

        is_openrouter = "openrouter.ai" in self.base_url
        if is_openrouter:
            if eff_thinking == "off":
                body["reasoning"] = {"enabled": False}
            elif eff_effort:
                body["reasoning"] = {"effort": eff_effort}
        else:
            if eff_thinking == "off":
                body["chat_template_kwargs"] = {"enable_thinking": False}
            elif eff_thinking == "on":
                body["chat_template_kwargs"] = {"enable_thinking": True}
            if self.preserve_thinking in ("true", "false"):
                ctk = dict(body.get("chat_template_kwargs") or {})
                ctk["preserve_thinking"] = self.preserve_thinking == "true"
                body["chat_template_kwargs"] = ctk
            if eff_effort and eff_thinking != "off":
                try:
                    num_effort = float(eff_effort)
                except (TypeError, ValueError):
                    body["reasoning_effort"] = eff_effort
                else:
                    ctk = dict(body.get("chat_template_kwargs") or {})
                    ctk["reasoning_effort"] = num_effort
                    body["chat_template_kwargs"] = ctk
            if self.custom_logit_processor and self.thinking_budget > 0:
                body["custom_logit_processor"] = self.custom_logit_processor
                body["custom_params"] = {"thinking_budget": int(self.thinking_budget)}
            elif self.thinking_budget > 0:
                body["thinking_token_budget"] = int(self.thinking_budget)

        payload_bytes = json.dumps(body).encode("utf-8")
        with self._sem:
            for attempt in range(self.max_retries + 1):
                req = urllib.request.Request(
                    f"{self.base_url}/chat/completions",
                    data=payload_bytes,
                    headers=self._headers(),
                    method="POST",
                )
                t0 = time.perf_counter()
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        raw = json.loads(resp.read().decode("utf-8"))
                    elapsed = time.perf_counter() - t0
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code in (429, 503) and attempt < self.max_retries:
                        rh = exc.headers.get("Retry-After") if exc.headers else None
                        try:
                            wait_s = float(rh) if rh else min(15.0, self.retry_base_s * (2**attempt))
                        except ValueError:
                            wait_s = min(15.0, self.retry_base_s * (2**attempt))
                        time.sleep(wait_s + random.uniform(0.0, 0.2))
                        continue
                    raise
                except (TimeoutError, urllib.error.URLError):
                    if attempt < min(2, self.max_retries):
                        wait_s = min(15.0, self.retry_base_s * (2**attempt)) + random.uniform(0.5, 2.0)
                        time.sleep(wait_s)
                        continue
                    raise

        ch0 = (raw.get("choices") or [{}])[0]
        msg = ch0.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls and tools and "<tool_call>" in content:
            tool_calls = parse_fallback_xml_tool_calls(content)

        usage = raw.get("usage") or {}
        tf_meta = raw.get("tensorfold") or {}
        spec_meta = raw.get("speculative") or {}
        timings = raw.get("timings") or {}

        prompt_tok = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
        comp_tok = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
        cached_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or timings.get("cache_n") or 0)
        reasoning_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)

        ttft_s = float(tf_meta.get("time_to_first_token") or 0.0)
        if tf_meta.get("tokens_per_second"):
            decode_tok_s = float(tf_meta["tokens_per_second"])
        elif timings.get("predicted_per_second"):
            decode_tok_s = float(timings["predicted_per_second"])
        else:
            dec_win = max(1e-6, elapsed - ttft_s)
            decode_tok_s = comp_tok / dec_win if comp_tok > 0 else 0.0

        return {
            "message": msg,
            "content": content,
            "reasoning_content": reasoning,
            "tool_calls": tool_calls,
            "finish_reason": ch0.get("finish_reason"),
            "elapsed_s": round(elapsed, 4),
            "ttft_s": round(ttft_s, 4),
            "prompt_tokens": prompt_tok,
            "cached_tokens": cached_tok,
            "completion_tokens": comp_tok,
            "reasoning_tokens": reasoning_tok,
            "decode_tok_s": round(decode_tok_s, 2),
            "draft_acceptance": spec_meta.get("acceptance_rate"),
        }


WORKSPACE_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in the workspace.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 file relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 file relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact substring `old_text` with `new_text` inside a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_cmd",
            "description": "Execute a shell command inside the workspace root (25s timeout).",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def _safe_path(workdir: pathlib.Path, rel_path: str) -> pathlib.Path:
    if not rel_path or "\x00" in rel_path:
        raise ValueError("empty or invalid path")
    root = workdir.resolve()
    cand = (root / rel_path.lstrip("/")).resolve()
    cand.relative_to(root)
    return cand


def execute_workspace_tool(workdir: pathlib.Path, name: str, raw_args: str | dict[str, Any]) -> str:
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
    except Exception as exc:
        return f"ERROR: invalid JSON tool arguments: {exc}"

    try:
        if name == "list_files":
            rels = sorted(
                str(p.relative_to(workdir))
                for p in workdir.rglob("*")
                if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
            )
            return "\n".join(rels) if rels else "(empty)"

        if name == "read_file":
            target = _safe_path(workdir, str(args["path"]))
            if not target.is_file():
                return f"ERROR: file not found: {args['path']}"
            txt = target.read_text(encoding="utf-8", errors="replace")
            if len(txt) <= 24000:
                return txt
            return txt[:13000] + f"\n...[truncated {len(txt) - 24000} middle chars]...\n" + txt[-11000:]

        if name == "write_file":
            target = _safe_path(workdir, str(args["path"]))
            target.parent.mkdir(parents=True, exist_ok=True)
            content = str(args["content"])
            target.write_text(content, encoding="utf-8")
            return f"OK: wrote {len(content)} chars to {args['path']}"

        if name == "edit_file":
            target = _safe_path(workdir, str(args["path"]))
            if not target.is_file():
                return f"ERROR: file not found: {args['path']}"
            cur = target.read_text(encoding="utf-8")
            old = str(args["old_text"])
            new = str(args["new_text"])
            if not old or old not in cur:
                return f"ERROR: `old_text` not found in {args['path']}; call read_file to inspect exact contents."
            cnt = cur.count(old)
            if cnt > 1:
                return f"ERROR: `old_text` matched {cnt} locations in {args['path']}; include more surrounding lines."
            target.write_text(cur.replace(old, new, 1), encoding="utf-8")
            return f"OK: updated {args['path']}"

        if name == "run_cmd":
            cmd = str(args["command"])
            env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/local/bin"),
                "HOME": str(workdir),
                "TMPDIR": str(workdir),
                "LANG": "C.UTF-8",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            proc = subprocess.Popen(
                ["bash", "-c", cmd],
                cwd=str(workdir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=True,
            )
            try:
                out_s, err_s = proc.communicate(timeout=25.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.communicate(timeout=0.5)
                except Exception:
                    pass
                return "ERROR: command timed out after 25s"
            combined = f"exit_code={proc.returncode}\n"
            if out_s:
                combined += f"stdout:\n{out_s}\n"
            if err_s:
                combined += f"stderr:\n{err_s}\n"
            if len(combined) <= 12000:
                return combined
            return combined[:6500] + f"\n...[truncated {len(combined) - 12000} middle chars]...\n" + combined[-5500:]

        return f"ERROR: unknown tool {name!r}"
    except subprocess.TimeoutExpired:
        return "ERROR: command timed out after 25s"
    except Exception as exc:
        return f"ERROR: {exc}"


def summarize_turn_telemetry(turns: list[dict[str, Any]], wall_s: float, n_tasks: int) -> dict[str, Any]:
    dec_rates = [t["decode_tok_s"] for t in turns if t.get("decode_tok_s", 0) > 0]
    accepts = [float(t["draft_acceptance"]) for t in turns if t.get("draft_acceptance") is not None]
    prompt_sum = sum(t.get("prompt_tokens", 0) for t in turns)
    cached_sum = sum(t.get("cached_tokens", 0) for t in turns)
    comp_sum = sum(t.get("completion_tokens", 0) for t in turns)
    reasoning_sum = sum(t.get("reasoning_tokens", 0) for t in turns)
    truncated_turns = sum(1 for t in turns if t.get("finish_reason") == "length")
    dec_sorted = sorted(dec_rates)
    p10 = dec_sorted[max(0, int(0.10 * len(dec_sorted)))] if dec_sorted else 0.0
    return {
        "api_turns": len(turns),
        "suite_wall_s": round(wall_s, 3),
        "tasks_per_hour": round((n_tasks / max(1e-6, wall_s)) * 3600.0, 2),
        "total_prompt_tokens": prompt_sum,
        "total_cached_tokens": cached_sum,
        "cache_hit_share": round(cached_sum / max(1, prompt_sum), 4),
        "total_completion_tokens": comp_sum,
        "total_reasoning_tokens": reasoning_sum,
        "truncated_turns": truncated_turns,
        "truncation_rate": round(truncated_turns / max(1, len(turns)), 4),
        "aggregate_completion_tok_s": round(comp_sum / max(1e-6, wall_s), 2),
        "decode_tok_s_median": round(st.median(dec_rates), 2) if dec_rates else 0.0,
        "decode_tok_s_p10": round(p10, 2),
        "draft_acceptance_median": round(st.median(accepts), 4) if accepts else None,
    }
