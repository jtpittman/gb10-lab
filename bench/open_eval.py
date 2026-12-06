#!/usr/bin/env python3
"""Generalized non-verifiable open-ended eval harness (WildBench + inference-time strategies).

Supports:
  - generate: run a strategy (`low`, `high`, `premortem`, `self_moa`, `genselect`)
    over a WildBench manifest with strict USD budget guardrails.
  - judge: blind, position-swapped, checklist-backed pairwise judging across
    multiple independent frontier judges, reporting win/tie/loss, position-flip
    rate, inter-judge agreement, length ratio, and per-bucket scores.
  - report: print a clean comparison table across multiple judged reports.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_TARGET_MODEL = "deepseek/deepseek-v4.1-flash-1017"
DEFAULT_JUDGES = ("anthropic/claude-sonnet-5.5", "google/gemini-4-hydrogen")

# Measured 2x GB10 TensorFold throughput constants for local wall-time projection.
LOCAL_SOLO_TOK_S = 87.2
LOCAL_C4_PER_STREAM_TOK_S = 32.0
LOCAL_PREFILL_TOK_S = 993.0


class BudgetExceededError(RuntimeError):
    """Raised when cumulative API spend reaches --max-usd."""


class BudgetTracker:
    def __init__(self, max_usd: float) -> None:
        self.max_usd = float(max_usd)
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self.max_usd > 0 and self.spent_usd >= self.max_usd:
                raise BudgetExceededError(
                    f"Budget cap reached: ${self.spent_usd:.4f} >= ${self.max_usd:.4f}"
                )

    def add(self, cost_usd: float) -> float:
        with self._lock:
            self.spent_usd += max(0.0, float(cost_usd))
            return self.spent_usd


def estimate_fallback_cost(model: str, prompt_tok: int, comp_tok: int) -> float:
    m = model.lower()
    if "deepseek-v4.1-flash" in m:
        return prompt_tok * 0.02e-6 + comp_tok * 0.20e-6
    if "claude-sonnet" in m:
        return prompt_tok * 2.0e-6 + comp_tok * 10.0e-6
    if "gemini-4-hydrogen" in m or "gemini-hydrogen" in m:
        return prompt_tok * 1.5e-6 + comp_tok * 7.5e-6
    if "gpt-5" in m:
        return prompt_tok * 2.0e-6 + comp_tok * 12.0e-6
    return prompt_tok * 2.0e-6 + comp_tok * 10.0e-6


class ChatAPI:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        budget: BudgetTracker,
        timeout: int = 300,
        max_retries: int = 5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.budget = budget
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.6,
        max_tokens: int = 16384,
        reasoning_effort: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.budget.check()
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        is_or = "openrouter.ai" in self.base_url
        if reasoning_effort:
            if reasoning_effort == "none":
                body["reasoning"] = {"enabled": False} if is_or else None
                if not is_or:
                    body.pop("reasoning", None)
                    body["reasoning_effort"] = "none"
            else:
                if is_or:
                    body["reasoning"] = {"effort": reasoning_effort}
                else:
                    body["reasoning_effort"] = reasoning_effort
        if response_format:
            body["response_format"] = response_format

        raw_body = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "HTTP-Referer": "https://github.com/gb10-lab",
            "X-Title": "gb10-lab-open-eval",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self.budget.check()
            t0 = time.monotonic()
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=raw_body, headers=headers
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                wall_s = time.monotonic() - t0
                if "error" in payload:
                    raise RuntimeError(f"API error payload: {payload['error']}")
                choices = payload.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices in API response: {str(payload)[:200]}")
                c0 = choices[0]
                msg = c0.get("message") or {}
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
                usage = payload.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                cost = usage.get("cost")
                if not isinstance(cost, (int, float)):
                    cost = estimate_fallback_cost(model, pt, ct)
                self.budget.add(float(cost))
                return {
                    "content": content,
                    "reasoning": reasoning,
                    "finish_reason": c0.get("finish_reason"),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "reasoning_tokens": rt,
                    "cost_usd": float(cost),
                    "wall_s": round(wall_s, 3),
                }
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", "replace")[:300]
                last_err = RuntimeError(f"HTTP {exc.code}: {err_txt}")
                if exc.code in (400, 401, 402, 403, 404):
                    raise last_err
            except Exception as exc:
                last_err = exc
            if attempt < self.max_retries:
                sleep_s = min(30.0, (1.5 ** attempt) + random.uniform(0.0, 0.5))
                time.sleep(sleep_s)
        raise RuntimeError(f"ChatAPI failed after retries: {last_err}")


def format_conversation_for_meta(conv: list[dict[str, str]]) -> str:
    if len(conv) == 1 and conv[0].get("role") == "user":
        return conv[0]["content"]
    parts = []
    for m in conv:
        parts.append(f"[{m.get('role', 'user').upper()}]\n{m.get('content', '')}")
    return "\n\n".join(parts)


def parse_json_object(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    if not s:
        raise ValueError("Empty text")
    # Strip markdown code fence if present
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", s)
    if m:
        s = m.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end != -1 and end > start:
            s = s[start : end + 1]
    obj = json.loads(s)
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")
    return obj


def _estimate_local_wall_s(stages: list[tuple[int, int, int]]) -> float:
    """Estimate local 2x GB10 wall time from stages: list of (concurrency, prompt_tok, max_comp_tok)."""
    tot = 0.0
    for conc, pt, ct in stages:
        tot += pt / LOCAL_PREFILL_TOK_S
        tok_s = LOCAL_SOLO_TOK_S if conc <= 1 else LOCAL_C4_PER_STREAM_TOK_S
        tot += ct / tok_s
    return round(tot, 2)


def run_strategy(
    api: ChatAPI,
    model: str,
    task: dict[str, Any],
    strategy: str,
    *,
    max_tokens_low: int = 16384,
    max_tokens_high: int = 24576,
    n_samples: int = 4,
    single_effort: str | None = "low",
) -> dict[str, Any]:
    conv = task["conversation_input"]
    req_text = format_conversation_for_meta(conv)
    t0 = time.monotonic()

    if strategy == "single":
        r = api.chat(
            model=model,
            messages=conv,
            temperature=0.6,
            max_tokens=max_tokens_low,
            reasoning_effort=single_effort,
        )
        return {
            "id": task["id"],
            "bucket": task["bucket"],
            "primary_tag": task["primary_tag"],
            "strategy": strategy,
            "response": r["content"],
            "total_prompt_tokens": r["prompt_tokens"],
            "total_completion_tokens": r["completion_tokens"],
            "total_reasoning_tokens": r["reasoning_tokens"],
            "total_cost_usd": round(r["cost_usd"], 6),
            "wall_s": round(time.monotonic() - t0, 2),
            "est_local_wall_s": _estimate_local_wall_s([(1, r["prompt_tokens"], r["completion_tokens"])]),
            "meta": {"finish_reason": r["finish_reason"], "model": model},
        }

    if strategy == "low":
        r = api.chat(
            model=model, messages=conv, temperature=0.6, max_tokens=max_tokens_low, reasoning_effort="low"
        )
        return {
            "id": task["id"],
            "bucket": task["bucket"],
            "primary_tag": task["primary_tag"],
            "strategy": strategy,
            "response": r["content"],
            "total_prompt_tokens": r["prompt_tokens"],
            "total_completion_tokens": r["completion_tokens"],
            "total_reasoning_tokens": r["reasoning_tokens"],
            "total_cost_usd": round(r["cost_usd"], 6),
            "wall_s": round(time.monotonic() - t0, 2),
            "est_local_wall_s": _estimate_local_wall_s([(1, r["prompt_tokens"], r["completion_tokens"])]),
            "meta": {"finish_reason": r["finish_reason"]},
        }

    if strategy == "high":
        r = api.chat(
            model=model, messages=conv, temperature=0.6, max_tokens=max_tokens_high, reasoning_effort="high"
        )
        return {
            "id": task["id"],
            "bucket": task["bucket"],
            "primary_tag": task["primary_tag"],
            "strategy": strategy,
            "response": r["content"],
            "total_prompt_tokens": r["prompt_tokens"],
            "total_completion_tokens": r["completion_tokens"],
            "total_reasoning_tokens": r["reasoning_tokens"],
            "total_cost_usd": round(r["cost_usd"], 6),
            "wall_s": round(time.monotonic() - t0, 2),
            "est_local_wall_s": _estimate_local_wall_s([(1, r["prompt_tokens"], r["completion_tokens"])]),
            "meta": {"finish_reason": r["finish_reason"]},
        }

    if strategy == "premortem":
        # Pass 1: fast low draft
        r1 = api.chat(
            model=model, messages=conv, temperature=0.6, max_tokens=max_tokens_low, reasoning_effort="low"
        )
        # Pass 2: hostile premortem red-team at high
        critique_prompt = (
            "You are a blunt, skeptical reviewer doing an adversarial premortem.\n"
            "Assume the draft response below disappointed the user or failed in practice.\n"
            "Identify the 3 to 5 most concrete flaws: missed constraints, technical/factual bugs, "
            "weak reasoning, edge cases, generic filler, or missed opportunities for sharpness/originality.\n"
            "Be brutally specific and concise. Do not praise.\n\n"
            f"### Original User Request\n{req_text}\n\n"
            f"### Draft Response\n{r1['content']}"
        )
        r2 = api.chat(
            model=model,
            messages=[{"role": "user", "content": critique_prompt}],
            temperature=0.4,
            max_tokens=max_tokens_high,
            reasoning_effort="high",
        )
        # Pass 3: clean revision at low
        revise_prompt = (
            "Write an improved final response to the original user request below.\n"
            "Fix every valid flaw identified in the critique while keeping the response direct, "
            "concrete, well-structured, and free of unnecessary padding.\n"
            "Reply directly to the user — never mention the draft or the critique.\n\n"
            f"### Original User Request\n{req_text}\n\n"
            f"### Draft Response\n{r1['content']}\n\n"
            f"### Critique\n{r2['content']}"
        )
        r3 = api.chat(
            model=model,
            messages=[{"role": "user", "content": revise_prompt}],
            temperature=0.6,
            max_tokens=max_tokens_low,
            reasoning_effort="low",
        )
        calls = [r1, r2, r3]
        return {
            "id": task["id"],
            "bucket": task["bucket"],
            "primary_tag": task["primary_tag"],
            "strategy": strategy,
            "response": r3["content"],
            "total_prompt_tokens": sum(c["prompt_tokens"] for c in calls),
            "total_completion_tokens": sum(c["completion_tokens"] for c in calls),
            "total_reasoning_tokens": sum(c["reasoning_tokens"] for c in calls),
            "total_cost_usd": round(sum(c["cost_usd"] for c in calls), 6),
            "wall_s": round(time.monotonic() - t0, 2),
            "est_local_wall_s": _estimate_local_wall_s(
                [(1, c["prompt_tokens"], c["completion_tokens"]) for c in calls]
            ),
            "meta": {
                "draft_chars": len(r1["content"]),
                "critique_chars": len(r2["content"]),
                "final_chars": len(r3["content"]),
            },
        }

    if strategy in (
        "self_moa",
        "self_moa_2x_low",
        "self_moa_fast",
        "self_moa_3x_temp",
        "self_moa_3x_high",
        "self_moa_3x_adapt",
        "self_moa_combo",
        "genselect",
    ):
        # Pass 1: N parallel independent drafts
        if strategy == "self_moa_2x_low":
            draft_temps = [0.75, 0.75]
        elif strategy in ("self_moa_3x_temp", "self_moa_3x_high", "self_moa_combo"):
            draft_temps = [0.4, 0.7, 1.0]
        elif strategy in ("self_moa_fast", "self_moa_3x_adapt"):
            draft_temps = [0.75, 0.75, 0.75]
        else:
            draft_temps = [0.75] * n_samples
        eff_n = len(draft_temps)
        draft_effort = "high" if strategy == "self_moa_3x_high" else "low"
        use_low_synth = strategy in ("self_moa_2x_low", "self_moa_fast", "self_moa_3x_temp")
        synth_effort = "low" if use_low_synth else "high"
        synth_max_tok = max_tokens_low if use_low_synth else max_tokens_high

        def _draft(idx: int) -> dict[str, Any]:
            return api.chat(
                model=model,
                messages=conv,
                temperature=draft_temps[idx],
                max_tokens=max_tokens_high if draft_effort == "high" else max_tokens_low,
                reasoning_effort=draft_effort,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_n) as pool:
            drafts = list(pool.map(_draft, range(eff_n)))

        non_empty = [d for d in drafts if (d["content"] or "").strip()] or drafts
        candidates_block = "\n\n".join(
            f"### Candidate {i + 1}\n{d['content']}" for i, d in enumerate(non_empty)
        )

        if strategy in (
            "self_moa",
            "self_moa_2x_low",
            "self_moa_fast",
            "self_moa_3x_temp",
            "self_moa_3x_high",
            "self_moa_3x_adapt",
            "self_moa_combo",
        ):
            if strategy == "self_moa_combo":
                synth_prompt = (
                    f"You are given {len(non_empty)} independent candidate responses to the user's request below.\n"
                    "First, in your internal reasoning, perform an adversarial premortem across all candidates: "
                    "identify every concrete flaw, missed constraint, technical/factual bug, edge case, "
                    "contradiction, cliché, or bit of generic filler.\n"
                    "Then synthesize ONE superior final response that fixes every flaw you caught, combines the "
                    "strongest insights and craft across candidates, and stays concise and sharp with zero padding.\n"
                    "Reply directly to the user — never mention the candidates or your critique.\n\n"
                    f"### Original User Request\n{req_text}\n\n"
                    f"{candidates_block}"
                )
            else:
                synth_prompt = (
                    f"You are given {len(non_empty)} independent candidate responses to the user's request below.\n"
                    "Synthesize a single superior final response that combines the strongest insights, "
                    "accuracy, completeness, and craft across the candidates, resolves any contradictions, "
                    "and eliminates repetition or filler.\n"
                    "Stay concise and sharp — do not bloat the answer by concatenating everything.\n"
                    "Reply directly to the user without mentioning the candidates.\n\n"
                    f"### Original User Request\n{req_text}\n\n"
                    f"{candidates_block}"
                )
            r_syn = api.chat(
                model=model,
                messages=[{"role": "user", "content": synth_prompt}],
                temperature=0.5,
                max_tokens=synth_max_tok,
                reasoning_effort=synth_effort,
            )
            all_calls = drafts + [r_syn]
            stages = [
                (eff_n, drafts[0]["prompt_tokens"], max(d["completion_tokens"] for d in drafts)),
                (1, r_syn["prompt_tokens"], r_syn["completion_tokens"]),
            ]
            fallback_used = False
            if strategy in ("self_moa_3x_adapt", "self_moa_combo") and (
                r_syn["finish_reason"] == "length" or not (r_syn["content"] or "").strip()
            ):
                r_syn2 = api.chat(
                    model=model,
                    messages=[{"role": "user", "content": synth_prompt}],
                    temperature=0.5,
                    max_tokens=max_tokens_low,
                    reasoning_effort="low",
                )
                all_calls.append(r_syn2)
                stages.append((1, r_syn2["prompt_tokens"], r_syn2["completion_tokens"]))
                r_syn = r_syn2
                fallback_used = True
            return {
                "id": task["id"],
                "bucket": task["bucket"],
                "primary_tag": task["primary_tag"],
                "strategy": strategy,
                "response": r_syn["content"],
                "total_prompt_tokens": sum(c["prompt_tokens"] for c in all_calls),
                "total_completion_tokens": sum(c["completion_tokens"] for c in all_calls),
                "total_reasoning_tokens": sum(c["reasoning_tokens"] for c in all_calls),
                "total_cost_usd": round(sum(c["cost_usd"] for c in all_calls), 6),
                "wall_s": round(time.monotonic() - t0, 2),
                "est_local_wall_s": _estimate_local_wall_s(stages),
                "meta": {
                    "n_samples": eff_n,
                    "draft_temps": draft_temps,
                    "synth_effort": "low(fallback)" if fallback_used else synth_effort,
                    "fallback_used": fallback_used,
                    "draft_chars": [len(d["content"]) for d in drafts],
                    "final_chars": len(r_syn["content"]),
                },
            }

        # genselect: comparative generative selector picks winning draft
        select_prompt = (
            f"You are an expert comparative evaluator. Below is a user request and {n_samples} "
            "independent candidate responses.\n"
            "Compare them carefully on correctness, adherence to constraints, depth, originality, "
            "and practical usefulness. Do NOT reward verbosity or filler — prefer the sharpest, "
            "most accurate, most helpful response.\n"
            f"Output ONLY a JSON object: {{\"winner\": <integer 1..{n_samples}>, \"reason\": \"<1-2 sentences>\"}}.\n\n"
            f"### Original User Request\n{req_text}\n\n"
            f"{candidates_block}"
        )
        r_sel = api.chat(
            model=model,
            messages=[{"role": "user", "content": select_prompt}],
            temperature=0.2,
            max_tokens=max_tokens_high,
            reasoning_effort="high",
        )
        winner_idx = 0
        sel_reason = ""
        try:
            parsed = parse_json_object(r_sel["content"])
            w = int(parsed.get("winner", 1))
            if 1 <= w <= n_samples:
                winner_idx = w - 1
            sel_reason = str(parsed.get("reason", ""))[:300]
        except Exception:
            m = re.search(r"\b([1-9])\b", r_sel["content"])
            if m and 1 <= int(m.group(1)) <= n_samples:
                winner_idx = int(m.group(1)) - 1
            sel_reason = "regex_fallback"

        all_calls = drafts + [r_sel]
        return {
            "id": task["id"],
            "bucket": task["bucket"],
            "primary_tag": task["primary_tag"],
            "strategy": strategy,
            "response": drafts[winner_idx]["content"],
            "total_prompt_tokens": sum(c["prompt_tokens"] for c in all_calls),
            "total_completion_tokens": sum(c["completion_tokens"] for c in all_calls),
            "total_reasoning_tokens": sum(c["reasoning_tokens"] for c in all_calls),
            "total_cost_usd": round(sum(c["cost_usd"] for c in all_calls), 6),
            "wall_s": round(time.monotonic() - t0, 2),
            "est_local_wall_s": _estimate_local_wall_s(
                [
                    (n_samples, drafts[0]["prompt_tokens"], max(d["completion_tokens"] for d in drafts)),
                    (1, r_sel["prompt_tokens"], r_sel["completion_tokens"]),
                ]
            ),
            "meta": {
                "n_samples": n_samples,
                "winner": winner_idx + 1,
                "selector_reason": sel_reason,
                "draft_chars": [len(d["content"]) for d in drafts],
            },
        }

    raise ValueError(f"Unknown strategy: {strategy}")


VERDICT_SCORE_B_VS_A = {
    "A++": -2.0,
    "A+": -1.0,
    "TIE": 0.0,
    "B+": 1.0,
    "B++": 2.0,
}


def normalize_verdict(raw: str) -> str:
    v = (raw or "").strip().upper().replace(" ", "")
    if v in VERDICT_SCORE_B_VS_A:
        return v
    if v in ("A", "A_BETTER", "A_MUCH_BETTER"):
        return "A+" if "MUCH" not in v else "A++"
    if v in ("B", "B_BETTER", "B_MUCH_BETTER"):
        return "B+" if "MUCH" not in v else "B++"
    return "TIE"


def score_swapped_pair(verdict_base_a_cand_b: str, verdict_cand_a_base_b: str) -> dict[str, Any]:
    """Combine two position-swapped verdicts into an unbiased score for Candidate vs Baseline.

    Positive score means Candidate won; negative means Baseline won.
    """
    v1 = normalize_verdict(verdict_base_a_cand_b)
    v2 = normalize_verdict(verdict_cand_a_base_b)
    # In pass 1, Candidate is B -> positive means Candidate won.
    s1 = VERDICT_SCORE_B_VS_A[v1]
    # In pass 2, Candidate is A -> negate so positive means Candidate won.
    s2 = -VERDICT_SCORE_B_VS_A[v2]
    avg = (s1 + s2) / 2.0
    position_flip = (s1 > 0 and s2 < 0) or (s1 < 0 and s2 > 0)
    if position_flip:
        outcome = "tie"
        avg = 0.0
    elif avg > 0:
        outcome = "win"
    elif avg < 0:
        outcome = "loss"
    else:
        outcome = "tie"
    return {
        "v_baseA_candB": v1,
        "v_candA_baseB": v2,
        "s1": s1,
        "s2": s2,
        "score": avg,
        "outcome": outcome,
        "position_flip": position_flip,
    }


JUDGE_SYSTEM_PROMPT = """You are an exacting, impartial evaluator comparing two AI responses (Response A and Response B) to a real user's prompt.

Rules:
1. Evaluate BOTH responses concretely against every item in the task checklist as well as accuracy, insight, craft, and usefulness.
2. ANTI-VERBOSITY RULE: Do NOT reward length, filler, boilerplate headers, or generic padding. If a shorter, sharper response hits the checklist and solves the user's need better, it MUST win.
3. Choose one verdict from: "A++", "A+", "TIE", "B+", "B++"
   - "A++" / "B++": clearly and meaningfully better
   - "A+" / "B+": slightly better
   - "TIE": roughly equal quality
4. Output ONLY valid JSON:
{"verdict": "A++|A+|TIE|B+|B++", "reason": "<concise 2-3 sentence justification referencing specific checklist items>"}"""


def judge_one_direction(
    api: ChatAPI,
    judge_model: str,
    task: dict[str, Any],
    resp_a: str,
    resp_b: str,
) -> dict[str, Any]:
    req_text = format_conversation_for_meta(task["conversation_input"])
    checklist_txt = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(task.get("checklist") or []))
    user_prompt = (
        f"### User Request\n{req_text}\n\n"
        f"### Evaluation Checklist\n{checklist_txt}\n\n"
        f"### Response A\n{resp_a}\n\n"
        f"### Response B\n{resp_b}\n\n"
        "Return ONLY the JSON verdict."
    )
    r = api.chat(
        model=judge_model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=1536,
        reasoning_effort="low",
    )
    verdict = "TIE"
    reason = ""
    try:
        parsed = parse_json_object(r["content"])
        verdict = normalize_verdict(str(parsed.get("verdict", "TIE")))
        reason = str(parsed.get("reason", ""))[:400]
    except Exception:
        m = re.search(r"\b(A\+\+|A\+|B\+\+|B\+|TIE)\b", r["content"].upper())
        if m:
            verdict = m.group(1)
        reason = f"parse_fallback: {r['content'][:200]}"
    return {"verdict": verdict, "reason": reason, "cost_usd": r["cost_usd"]}


def summarize_judgments(rows: list[dict[str, Any]], judges: list[str]) -> dict[str, Any]:
    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"n": 0}
        wins = sum(1 for r in subset if r["combined_outcome"] == "win")
        ties = sum(1 for r in subset if r["combined_outcome"] == "tie")
        losses = sum(1 for r in subset if r["combined_outcome"] == "loss")
        mean_score = statistics.mean(r["combined_score"] for r in subset)
        win_rate = (wins + 0.5 * ties) / len(subset)
        len_ratios = [r["length_ratio"] for r in subset if r["length_ratio"] > 0]
        return {
            "n": len(subset),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "win_rate_pct": round(win_rate * 100, 1),
            "strict_win_pct": round((wins / len(subset)) * 100, 1),
            "mean_score": round(mean_score, 3),
            "median_len_ratio": round(statistics.median(len_ratios), 2) if len_ratios else 1.0,
        }

    per_judge: dict[str, Any] = {}
    for j in judges:
        j_items = [r["judges"][j] for r in rows if j in r["judges"]]
        flips = sum(1 for x in j_items if x["position_flip"])
        wins = sum(1 for x in j_items if x["outcome"] == "win")
        ties = sum(1 for x in j_items if x["outcome"] == "tie")
        losses = sum(1 for x in j_items if x["outcome"] == "loss")
        per_judge[j] = {
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "win_rate_pct": round(((wins + 0.5 * ties) / max(1, len(j_items))) * 100, 1),
            "mean_score": round(statistics.mean(x["score"] for x in j_items), 3) if j_items else 0.0,
            "position_flips": flips,
            "flip_rate_pct": round((flips / max(1, len(j_items))) * 100, 1),
        }

    inter_agree = 0
    inter_disagree = 0
    if len(judges) >= 2:
        j0, j1 = judges[0], judges[1]
        for r in rows:
            o0 = r["judges"][j0]["outcome"]
            o1 = r["judges"][j1]["outcome"]
            if o0 == o1:
                inter_agree += 1
            elif {o0, o1} == {"win", "loss"}:
                inter_disagree += 1

    by_bucket: dict[str, Any] = {}
    buckets = sorted({r["bucket"] for r in rows})
    for b in buckets:
        by_bucket[b] = _agg([r for r in rows if r["bucket"] == b])

    return {
        "overall": _agg(rows),
        "by_bucket": by_bucket,
        "per_judge": per_judge,
        "inter_judge_exact_agree_pct": round((inter_agree / max(1, len(rows))) * 100, 1) if len(judges) >= 2 else None,
        "inter_judge_hard_disagree": inter_disagree if len(judges) >= 2 else None,
    }


def cmd_generate(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        if "openrouter.ai" in args.base_url:
            raise SystemExit("ERROR: set OPENROUTER_API_KEY / OPENAI_API_KEY or pass --api-key")
        api_key = "local"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    budget = BudgetTracker(args.max_usd)
    api = ChatAPI(args.base_url, api_key, budget=budget, timeout=args.timeout)

    existing: dict[str, dict[str, Any]] = {}
    if args.resume and args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        for r in prev.get("rows") or []:
            if r.get("response"):
                existing[r["id"]] = r

    todo = [t for t in tasks if t["id"] not in existing]
    results = dict(existing)
    t0 = time.monotonic()

    single_eff = None if args.effort == "default" else args.effort

    def _run(task: dict[str, Any]) -> dict[str, Any]:
        return run_strategy(
            api,
            args.model,
            task,
            args.strategy,
            max_tokens_low=args.max_tokens_low,
            max_tokens_high=args.max_tokens_high,
            n_samples=args.n_samples,
            single_effort=single_eff,
        )

    def _save_progress() -> dict[str, Any]:
        ordered = [results[t["id"]] for t in tasks if t["id"] in results]
        tot_cost = sum(r["total_cost_usd"] for r in ordered)
        tot_ct = sum(r["total_completion_tokens"] for r in ordered)
        avg_local = statistics.mean(r["est_local_wall_s"] for r in ordered) if ordered else 0.0
        out_obj = {
            "schema": "gb10_open_gen_v1",
            "manifest": str(args.manifest),
            "model": args.model,
            "strategy": args.strategy,
            "n_tasks": len(ordered),
            "summary": {
                "total_cost_usd": round(tot_cost, 4),
                "avg_completion_tokens": round(tot_ct / max(1, len(ordered)), 1),
                "avg_response_chars": round(statistics.mean(len(r["response"]) for r in ordered), 1) if ordered else 0.0,
                "avg_est_local_wall_s": round(avg_local, 1),
                "wall_s": round(time.monotonic() - t0, 1),
            },
            "rows": ordered,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        tmp.replace(args.out)
        return out_obj

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run, t): t for t in todo}
        done_n = len(existing)
        for fut in concurrent.futures.as_completed(futs):
            t = futs[fut]
            try:
                row = fut.result()
            except BudgetExceededError:
                _save_progress()
                raise
            except Exception as exc:
                print(f"  [{args.strategy}] WARN task {t['id']} failed: {exc}", file=sys.stderr, flush=True)
                continue
            results[t["id"]] = row
            done_n += 1
            print(
                f"  [{args.strategy} {done_n:03d}/{len(tasks):03d}] {t['bucket']:18s} "
                f"tok={row['total_completion_tokens']:5d} chars={len(row['response']):5d} "
                f"cost=${row['total_cost_usd']:.4f} est_local={row['est_local_wall_s']:.1f}s",
                flush=True,
            )
            if done_n % 10 == 0:
                _save_progress()

    out_obj = _save_progress()
    print(json.dumps({"strategy": args.strategy, **out_obj["summary"]}, indent=2))
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if not api_key:
        if "openrouter.ai" in args.base_url:
            raise SystemExit("ERROR: set OPENROUTER_API_KEY / OPENAI_API_KEY or pass --api-key")
        api_key = "local"
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks_by_id = {t["id"]: t for t in manifest["tasks"]}
    base_doc = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand_doc = json.loads(args.candidate.read_text(encoding="utf-8"))
    base_rows = {r["id"]: r for r in base_doc["rows"]}
    cand_rows = {r["id"]: r for r in cand_doc["rows"]}
    shared_ids = [t["id"] for t in manifest["tasks"] if t["id"] in base_rows and t["id"] in cand_rows]

    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    budget = BudgetTracker(args.max_usd)
    api = ChatAPI(args.base_url, api_key, budget=budget, timeout=args.timeout)

    def _judge_task(tid: str) -> dict[str, Any]:
        task = tasks_by_id[tid]
        b_resp = base_rows[tid]["response"]
        c_resp = cand_rows[tid]["response"]
        j_out: dict[str, Any] = {}
        cost = 0.0
        for jm in judges:
            # Position 1: A=baseline, B=candidate
            d1 = judge_one_direction(api, jm, task, b_resp, c_resp)
            # Position 2: A=candidate, B=baseline
            d2 = judge_one_direction(api, jm, task, c_resp, b_resp)
            scored = score_swapped_pair(d1["verdict"], d2["verdict"])
            scored["reason_baseA_candB"] = d1["reason"]
            scored["reason_candA_baseB"] = d2["reason"]
            j_out[jm] = scored
            cost += d1["cost_usd"] + d2["cost_usd"]

        comb_score = statistics.mean(j_out[jm]["score"] for jm in judges)
        if comb_score > 0:
            comb_outcome = "win"
        elif comb_score < 0:
            comb_outcome = "loss"
        else:
            comb_outcome = "tie"
        return {
            "id": tid,
            "bucket": task["bucket"],
            "primary_tag": task["primary_tag"],
            "intent": task.get("intent", ""),
            "base_chars": len(b_resp),
            "cand_chars": len(c_resp),
            "length_ratio": round(len(c_resp) / max(1, len(b_resp)), 3),
            "judges": j_out,
            "combined_score": round(comb_score, 3),
            "combined_outcome": comb_outcome,
            "judge_cost_usd": round(cost, 6),
        }

    rows_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        for r in prev.get("rows") or []:
            if all(jm in (r.get("judges") or {}) for jm in judges):
                rows_by_id[r["id"]] = r

    def _save_judge() -> dict[str, Any]:
        ordered = [rows_by_id[tid] for tid in shared_ids if tid in rows_by_id]
        summary = summarize_judgments(ordered, judges)
        summary["judge_cost_usd"] = round(sum(r["judge_cost_usd"] for r in ordered), 4)
        out_obj = {
            "schema": "gb10_open_judge_v1",
            "baseline_strategy": base_doc["strategy"],
            "candidate_strategy": cand_doc["strategy"],
            "baseline_summary": base_doc["summary"],
            "candidate_summary": cand_doc["summary"],
            "judges": judges,
            "summary": summary,
            "rows": ordered,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        tmp.replace(args.out)
        return out_obj

    todo_ids = [tid for tid in shared_ids if tid not in rows_by_id]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_judge_task, tid): tid for tid in todo_ids}
        done_n = len(rows_by_id)
        for fut in concurrent.futures.as_completed(futs):
            tid = futs[fut]
            try:
                row = fut.result()
            except BudgetExceededError:
                _save_judge()
                raise
            except Exception as exc:
                print(f"  [judge {cand_doc['strategy']}] WARN task {tid} failed: {exc}", file=sys.stderr, flush=True)
                continue
            rows_by_id[row["id"]] = row
            done_n += 1
            print(
                f"  [judge {cand_doc['strategy']:16s} {done_n:03d}/{len(shared_ids):03d}] "
                f"{row['bucket']:18s} -> {row['combined_outcome']:4s} (score={row['combined_score']:+.2f}, len_ratio={row['length_ratio']:.2f})",
                flush=True,
            )
            if done_n % 10 == 0:
                _save_judge()

    out_obj = _save_judge()
    print(json.dumps({"candidate": cand_doc["strategy"], **out_obj["summary"]}, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(
        f"{'Strategy':14s} | {'WinRate':7s} | {'W-T-L':9s} | {'Score':6s} | "
        f"{'Plan':6s} | {'Code':6s} | {'Creat':6s} | {'Advic':6s} | "
        f"{'LenX':5s} | {'AvgTok':6s} | {'LocalS':6s} | {'Flip%':5s} | {'JAgree':6s}"
    )
    print("-" * 124)
    for p in args.reports:
        d = json.loads(p.read_text(encoding="utf-8"))
        s = d["summary"]
        ov = s["overall"]
        bb = s["by_bucket"]
        cs = d.get("candidate_summary") or {}
        flips = [v["flip_rate_pct"] for v in (s.get("per_judge") or {}).values()]
        avg_flip = statistics.mean(flips) if flips else 0.0
        jagree = s.get("inter_judge_exact_agree_pct")
        jagree_s = f"{jagree:5.1f}%" if jagree is not None else "    -"
        print(
            f"{d['candidate_strategy']:14s} | "
            f"{ov['win_rate_pct']:6.1f}% | "
            f"{ov['wins']:2d}-{ov['ties']:2d}-{ov['losses']:2d}  | "
            f"{ov['mean_score']:+5.2f} | "
            f"{bb.get('planning_reasoning',{}).get('win_rate_pct',0):5.1f}% | "
            f"{bb.get('coding_arch',{}).get('win_rate_pct',0):5.1f}% | "
            f"{bb.get('creative_writing',{}).get('win_rate_pct',0):5.1f}% | "
            f"{bb.get('advice_everyday',{}).get('win_rate_pct',0):5.1f}% | "
            f"{ov['median_len_ratio']:4.2f}x | "
            f"{cs.get('avg_completion_tokens',0):6.0f} | "
            f"{cs.get('avg_est_local_wall_s',0):5.1f}s | "
            f"{avg_flip:4.1f}% | "
            f"{jagree_s}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generalized non-verifiable WildBench strategy harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pg = sub.add_parser("generate")
    pg.add_argument("--manifest", type=pathlib.Path, required=True)
    pg.add_argument(
        "--strategy",
        choices=[
            "single",
            "low",
            "high",
            "premortem",
            "self_moa",
            "self_moa_2x_low",
            "self_moa_fast",
            "self_moa_3x_temp",
            "self_moa_3x_high",
            "self_moa_3x_adapt",
            "self_moa_combo",
            "genselect",
        ],
        required=True,
    )
    pg.add_argument("--model", default=DEFAULT_TARGET_MODEL)
    pg.add_argument("--base-url", default=DEFAULT_OPENROUTER_URL)
    pg.add_argument("--api-key", default="")
    pg.add_argument("--effort", default="low", help="Reasoning effort for --strategy single ('default' omits field)")
    pg.add_argument("--max-tokens-low", type=int, default=16384)
    pg.add_argument("--max-tokens-high", type=int, default=24576)
    pg.add_argument("--n-samples", type=int, default=4)
    pg.add_argument("--workers", type=int, default=6)
    pg.add_argument("--limit", type=int, default=0)
    pg.add_argument("--max-usd", type=float, default=5.0)
    pg.add_argument("--timeout", type=int, default=300)
    pg.add_argument("--resume", action="store_true")
    pg.add_argument("--out", type=pathlib.Path, required=True)

    pj = sub.add_parser("judge")
    pj.add_argument("--manifest", type=pathlib.Path, required=True)
    pj.add_argument("--baseline", type=pathlib.Path, required=True)
    pj.add_argument("--candidate", type=pathlib.Path, required=True)
    pj.add_argument("--judges", default=",".join(DEFAULT_JUDGES))
    pj.add_argument("--base-url", default=DEFAULT_OPENROUTER_URL)
    pj.add_argument("--api-key", default="")
    pj.add_argument("--workers", type=int, default=6)
    pj.add_argument("--max-usd", type=float, default=5.0)
    pj.add_argument("--timeout", type=int, default=180)
    pj.add_argument("--resume", action="store_true")
    pj.add_argument("--out", type=pathlib.Path, required=True)

    pr = sub.add_parser("report")
    pr.add_argument("reports", nargs="+", type=pathlib.Path)

    args = ap.parse_args(argv)
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "judge":
        return cmd_judge(args)
    if args.cmd == "report":
        return cmd_report(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
