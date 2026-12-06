"""Unit tests for bench/open_eval.py (strategies, swapped judging, budget guard)."""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "bench"))
import open_eval as oe  # noqa: E402


def test_score_swapped_pair_consistent_win_loss_tie_and_flip():
    # Candidate is B in pass 1 (B++ -> +2) and A in pass 2 (A+ -> +1) => avg +1.5, win
    r = oe.score_swapped_pair("B++", "A+")
    assert r["outcome"] == "win"
    assert r["score"] == 1.5
    assert r["position_flip"] is False

    # Position flip: B+ in pass 1 (+1) and B+ in pass 2 (-1) => always picked second position!
    f = oe.score_swapped_pair("B+", "B+")
    assert f["position_flip"] is True
    assert f["outcome"] == "tie"
    assert f["score"] == 0.0

    # Consistent loss: A++ in pass 1 (-2) and B++ in pass 2 (-2)
    lo = oe.score_swapped_pair("A++", "B++")
    assert lo["outcome"] == "loss"
    assert lo["score"] == -2.0
    assert lo["position_flip"] is False


def test_budget_tracker_enforces_cap():
    bt = oe.BudgetTracker(max_usd=0.50)
    bt.check()
    bt.add(0.30)
    bt.check()
    bt.add(0.25)
    with pytest.raises(oe.BudgetExceededError):
        bt.check()


def test_parse_json_object_handles_fences_and_preamble():
    obj = oe.parse_json_object('Sure!\n```json\n{"verdict": "B+", "reason": "cleaner"}\n```')
    assert obj["verdict"] == "B+"
    obj2 = oe.parse_json_object('Result: {"winner": 3, "reason": "sharper"} done.')
    assert obj2["winner"] == 3


class FakeChatAPI:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        idx = len(self.calls) + 1
        self.calls.append(kwargs)
        prompt = kwargs["messages"][-1]["content"]
        if '"winner"' in prompt:
            content = '{"winner": 2, "reason": "candidate 2 is sharpest"}'
        elif "adversarial premortem" in prompt.lower():
            content = "1. Missed edge case X."
        elif "Synthesize a single superior" in prompt:
            content = "SYNTHESIZED_ANSWER"
        elif "improved final response" in prompt:
            content = "REVISED_ANSWER"
        else:
            content = f"DRAFT_{idx}"
        return {
            "content": content,
            "reasoning": "thought",
            "finish_reason": "stop",
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "reasoning_tokens": 20,
            "cost_usd": 0.001,
            "wall_s": 0.1,
        }


def test_strategies_execute_expected_call_graphs():
    task = {
        "id": "t1",
        "bucket": "planning_reasoning",
        "primary_tag": "Planning",
        "conversation_input": [{"role": "user", "content": "Design a cache."}],
    }

    api_pm = FakeChatAPI()
    res_pm = oe.run_strategy(api_pm, "m", task, "premortem")
    assert res_pm["response"] == "REVISED_ANSWER"
    assert [c["reasoning_effort"] for c in api_pm.calls] == ["low", "high", "low"]

    api_moa = FakeChatAPI()
    res_moa = oe.run_strategy(api_moa, "m", task, "self_moa", n_samples=4)
    assert res_moa["response"] == "SYNTHESIZED_ANSWER"
    assert len(api_moa.calls) == 5
    assert [c["reasoning_effort"] for c in api_moa.calls] == ["low", "low", "low", "low", "high"]

    api_moa_fast = FakeChatAPI()
    res_moa_fast = oe.run_strategy(api_moa_fast, "m", task, "self_moa_fast")
    assert res_moa_fast["response"] == "SYNTHESIZED_ANSWER"
    assert len(api_moa_fast.calls) == 4
    assert [c["reasoning_effort"] for c in api_moa_fast.calls] == ["low", "low", "low", "low"]

    api_2x = FakeChatAPI()
    res_2x = oe.run_strategy(api_2x, "m", task, "self_moa_2x_low")
    assert len(api_2x.calls) == 3
    assert [c["reasoning_effort"] for c in api_2x.calls] == ["low", "low", "low"]

    api_combo = FakeChatAPI()
    res_combo = oe.run_strategy(api_combo, "m", task, "self_moa_combo")
    assert len(api_combo.calls) == 4
    assert [c["temperature"] for c in api_combo.calls[:3]] == [0.4, 0.7, 1.0]
    assert api_combo.calls[3]["reasoning_effort"] == "high"
    assert "adversarial premortem" in api_combo.calls[3]["messages"][-1]["content"].lower()

    api_gs = FakeChatAPI()
    res_gs = oe.run_strategy(api_gs, "m", task, "genselect", n_samples=4)
    assert res_gs["response"].startswith("DRAFT_")
    assert res_gs["meta"]["winner"] == 2
    assert len(api_gs.calls) == 5
