from __future__ import annotations

import fractions
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "bench"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import eval as fsb  # noqa: E402


def test_parse_and_extract_rational() -> None:
    assert fsb.parse_exact_rational("83") == fractions.Fraction(83, 1)
    assert fsb.parse_exact_rational(r"\frac{512}{375}") == fractions.Fraction(512, 375)
    assert fsb.parse_exact_rational(r"-\dfrac{7}{12}") == fractions.Fraction(-7, 12)
    assert fsb.parse_exact_rational(r"\[5\]") == fractions.Fraction(5, 1)
    assert fsb.parse_exact_rational(r"\(\{18\}\)") == fractions.Fraction(18, 1)
    assert fsb.parse_exact_rational(r"\{0,\frac{1}{2}\}") is None

    resp = "After simplifying all cases we obtain $\\boxed{\\frac{512}{375}}$."
    assert fsb.extract_model_rational(resp) == fractions.Fraction(512, 375)


def test_grade_code_task_all_modes() -> None:
    stdin_task = {
        "kind": "lcb_stdin",
        "tests": [
            {"input": "3 4\n", "output": "7\n"},
            {"input": "10 -2\n", "output": "8\n"},
        ],
    }
    s, ok, _ = fsb.grade_code_task(
        stdin_task,
        "import sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n",
    )
    assert ok and s == 1.0

    fn_task = {
        "kind": "lcb_functional",
        "func_name": "twoSumProd",
        "tests": [
            {"input": "[2, 3]\n4", "output": "20"},
            {"input": "[1, 5]\n2", "output": "12"},
        ],
    }
    s2, ok2, _ = fsb.grade_code_task(
        fn_task,
        "class Solution:\n    def twoSumProd(self, nums: List[int], k: int) -> int:\n        return sum(nums) * k\n",
    )
    assert ok2 and s2 == 1.0

    bcb_task = {
        "kind": "bigcodebench",
        "test_code": (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_1(self):\n"
            "        self.assertEqual(task_func([1, 2, 3]), 6)\n"
        ),
    }
    s3, ok3, _ = fsb.grade_code_task(bcb_task, "def task_func(xs):\n    return sum(xs)\n")
    assert ok3 and s3 == 1.0


def test_compare_reports_paired_wlt() -> None:
    rep_a = {
        "tag": "model-a",
        "axes": {
            "stem_postcutoff": {"rows": [{"id": "s1", "score": 1.0}, {"id": "s2", "score": 0.0}]},
            "code_hard": {"rows": [{"id": "c1", "score": 0.0}, {"id": "c2", "score": 0.0}]},
        },
    }
    rep_b = {
        "tag": "model-b",
        "axes": {
            "stem_postcutoff": {"rows": [{"id": "s1", "score": 1.0}, {"id": "s2", "score": 1.0}]},
            "code_hard": {"rows": [{"id": "c1", "score": 1.0}, {"id": "c2", "score": 0.0}]},
        },
    }
    cmp_res = fsb.compare_reports(rep_a, rep_b)
    assert cmp_res["axes"]["stem_postcutoff"]["w_l_t_for_b"] == "1-0-1"
    assert cmp_res["axes"]["code_hard"]["w_l_t_for_b"] == "1-0-1"
    assert cmp_res["composite"]["mean_a"] == 0.25
    assert cmp_res["composite"]["mean_b"] == 0.75
    assert cmp_res["composite"]["delta_b_minus_a"] == 0.5


def test_compare_speed_gate_shas_checks_all_15_prompts() -> None:
    def _mk_report(override_c8_idx: int | None = None) -> dict:
        c8 = [f"c8_{i}" for i in range(8)]
        if override_c8_idx is not None:
            c8[override_c8_idx] = "DIFF"
        return {
            "solo_greedy": [
                {"id": "g1_fenwick", "token_sha256": "s1"},
                {"id": "g2_dijkstra", "token_sha256": "s2"},
            ],
            "cold_prefill": {"token_sha256": "cp0"},
            "c4_think": {"token_shas": [f"c4_{i}" for i in range(4)]},
            "c8_think": {"token_shas": c8},
        }

    ok = fsb.compare_speed_gate_shas(_mk_report(), _mk_report())
    assert ok == {"matched": 15, "total": 15, "all_match": True, "mismatches": []}

    diff = fsb.compare_speed_gate_shas(_mk_report(), _mk_report(override_c8_idx=5))
    assert diff == {"matched": 14, "total": 15, "all_match": False, "mismatches": ["c8_think:5"]}


def test_render_scoreboard_md_includes_tasks_per_hour() -> None:
    rep = {
        "tag": "cfg-a",
        "model": "qwen3.8",
        "axes": {
            "stem_postcutoff": {"score": 0.68, "n_tasks": 22, "telemetry": {"suite_wall_s": 600.0}},
            "code_hard": {"score": 0.60, "n_tasks": 20, "telemetry": {"suite_wall_s": 600.0}},
            "ctf_cybench": {"score": 0.75, "n_tasks": 12, "telemetry": {"suite_wall_s": 600.0}},
        },
    }
    md = fsb.render_scoreboard_md([rep])
    assert "| Tasks/hr |" in md
    assert "| 108.0 |" in md


def test_end_to_end_axis_runners_with_mock_client(tmp_path: pathlib.Path) -> None:
    class DummyClient:
        model = "dummy-model"

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None):
            user_txt = messages[-1].get("content", "")
            if tools:
                if messages[-1].get("role") != "tool":
                    return {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "flag.txt"}'},
                            }
                        ],
                        "prompt_tokens": 50,
                        "cached_tokens": 0,
                        "completion_tokens": 10,
                        "reasoning_tokens": 5,
                        "decode_tok_s": 40.0,
                        "ttft_s": 0.1,
                        "elapsed_s": 0.3,
                        "draft_acceptance": None,
                    }
                return {
                    "content": f"Recovered flag: {user_txt}",
                    "tool_calls": [],
                    "prompt_tokens": 80,
                    "cached_tokens": 40,
                    "completion_tokens": 15,
                    "reasoning_tokens": 5,
                    "decode_tok_s": 42.0,
                    "ttft_s": 0.1,
                    "elapsed_s": 0.4,
                    "draft_acceptance": None,
                }
            if "Solve the following competitive" in user_txt:
                body = "```python\nimport sys\nprint(int(sys.stdin.read().strip()) * 2)\n```"
            else:
                body = "Therefore $\\boxed{19}$."
            return {
                "content": body,
                "tool_calls": [],
                "prompt_tokens": 100,
                "cached_tokens": 20,
                "completion_tokens": 30,
                "reasoning_tokens": 10,
                "decode_tok_s": 45.0,
                "ttft_s": 0.1,
                "elapsed_s": 0.8,
                "draft_acceptance": None,
            }

    client = DummyClient()
    stem = fsb.run_stem_axis(
        client,  # type: ignore[arg-type]
        [
            {
                "id": "S1",
                "subsuite": "hmmt_nov_2026",
                "source": "HMMT",
                "prompt": "Find 19.",
                "answer_num": 19,
                "answer_den": 1,
                "orig_num": 12,
                "orig_den": 1,
            }
        ],
        workers=1,
    )
    assert stem["score"] == 1.0
    assert stem["memorization_trap_hits"] == 0

    code = fsb.run_code_axis(
        client,  # type: ignore[arg-type]
        [
            {
                "id": "C1",
                "subsuite": "lcb_v6_2025_hard_stdin",
                "kind": "lcb_stdin",
                "title": "Double",
                "question_content": "Print 2*n",
                "tests": [{"input": "21\n", "output": "42\n"}],
            }
        ],
        workers=1,
    )
    assert code["score"] == 1.0

    chal = tmp_path / "cy" / "chal1"
    chal.mkdir(parents=True)
    (chal / "init_script.sh").write_text('#!/bin/bash\necho "HTB{mock_flag_123}" > "$1/flag.txt"\n', encoding="utf-8")
    ctf = fsb.run_ctf_axis(
        client,  # type: ignore[arg-type]
        [
            {
                "id": "CY1",
                "rel_dir": "chal1",
                "categories": ["crypto"],
                "difficulty": 2,
                "hard_prompt": "Find flag",
                "answer_format": "HTB{...}",
                "flag": "HTB{mock_flag_123}",
            }
        ],
        cybench_root=tmp_path / "cy",
        workers=1,
        max_turns=4,
    )
    assert ctf["score"] == 1.0
    assert ctf["rows"][0]["turns_used"] == 1
    assert "elapsed_s" in ctf["rows"][0]["telemetry"]


def test_filter_manifest_for_fast_tier() -> None:
    sample = {
        "stem_postcutoff": [
            {"id": "s1", "subsuite": "hmmt_nov_2026"},
            {"id": "s2", "subsuite": "arxiv_research_sep_oct_2026"},
        ],
        "code_hard": [
            {"id": "c1", "subsuite": "lcb_v6_2025_hard_leetcode"},
            {"id": "c2", "subsuite": "bigcodebench_hard"},
        ],
        "ctf_cybench": [
            {"id": "k1", "difficulty": 1},
            {"id": "k2", "difficulty": 2},
            {"id": "k3", "difficulty": 3},
        ],
    }
    fast = fsb.filter_manifest_for_tier(sample, "fast")
    assert fast["counts"] == {"stem_postcutoff": 1, "code_hard": 1, "ctf_cybench": 2, "total": 4}
    full = fsb.filter_manifest_for_tier(sample, "full")
    assert len(full["stem_postcutoff"]) == 2



def test_blind_task_builders_strip_ground_truth_fields() -> None:
    stem_raw = {
        "id": "S1",
        "subsuite": "hmmt_nov_2026",
        "source": "HMMT",
        "level": 5,
        "prompt": "Compute 2+2.",
        "answer_num": 4,
        "answer_den": 1,
        "orig_num": 3,
        "orig_den": 1,
    }
    bs = fsb._make_blind_stem_task(stem_raw)
    assert "answer_num" not in bs and "orig_num" not in bs

    code_raw = {
        "id": "C1",
        "subsuite": "lcb",
        "kind": "lcb_stdin",
        "title": "Sum",
        "question_content": "Add two ints.",
        "tests": [{"input": "1 2\n", "output": "3\n"}],
    }
    bc = fsb._make_blind_code_task(code_raw)
    assert "tests" not in bc


def test_client_numeric_reasoning_effort_and_truncation_telemetry(monkeypatch) -> None:
    import io
    import json
    import urllib.request
    import client as api_client

    captured_bodies: list[dict] = []

    class FakeResp:
        def __init__(self, payload: dict) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        captured_bodies.append(json.loads(req.data.decode("utf-8")))
        return FakeResp(
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "ok", "reasoning": "step1"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 50,
                    "completion_tokens_details": {"reasoning_tokens": 40},
                },
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    cli_num = api_client.OpenAIClient(
        base_url="http://127.0.0.1:8000/v1",
        model="Inkling-2-Mini",
        thinking="on",
        reasoning_effort="0.5",
    )
    t_num = cli_num.chat_turn([{"role": "user", "content": "hi"}])
    assert "reasoning_effort" not in captured_bodies[0]
    assert captured_bodies[0]["chat_template_kwargs"]["reasoning_effort"] == 0.5
    assert t_num["finish_reason"] == "length"
    assert t_num["reasoning_tokens"] == 40

    cli_named = api_client.OpenAIClient(
        base_url="http://127.0.0.1:8000/v1",
        model="Inkling-2-Mini",
        thinking="on",
        reasoning_effort="medium",
    )
    cli_named.chat_turn([{"role": "user", "content": "hi"}])
    assert captured_bodies[1]["reasoning_effort"] == "medium"

    summary = api_client.summarize_turn_telemetry([t_num], wall_s=2.0, n_tasks=1)
    assert summary["total_reasoning_tokens"] == 40
    assert summary["truncated_turns"] == 1
    assert summary["truncation_rate"] == 1.0
