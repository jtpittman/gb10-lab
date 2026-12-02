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


def test_k3_stem_blind_majority_vote_and_zero_leakage() -> None:
    import threading

    lock = threading.Lock()
    seen_temps: list[float | None] = []
    call_counts: dict[str, int] = {"S_MAJ": 0, "S_TIE": 0}

    class K3StemClient:
        model = "dummy-k3"
        temperature = 0.0  # k=3 must override to >= 0.6 for rollout diversity

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None):
            prompt = messages[-1]["content"]
            with lock:
                seen_temps.append(temperature)
                if "PROBLEM_MAJ" in prompt:
                    idx = call_counts["S_MAJ"]
                    call_counts["S_MAJ"] += 1
                    rollouts = [
                        ("Longer derivation yielding unreduced $\\boxed{6/8}$.", 90, 0),
                        ("Concise derivation: $\\boxed{\\frac{3}{4}}$.", 30, 80),
                        ("Hallucinated arithmetic: $\\boxed{999}$.", 50, 80),
                    ]
                else:
                    idx = call_counts["S_TIE"]
                    call_counts["S_TIE"] += 1
                    # Gold is 23 (90 tok), but 17 has shortest derivation (25 tok) on a 1-1-1 tie.
                    # A blind selector MUST pick 17 (score=0.0, oracle_pass_at_k=1.0).
                    rollouts = [
                        ("First guess $\\boxed{11}$." + " step" * 20, 120, 0),
                        ("Cleanest tie-break $\\boxed{17}$.", 25, 80),
                        ("Verbose lucky guess $\\boxed{23}$." + " word" * 15, 90, 80),
                    ]
            body, comp_tok, cached_tok = rollouts[idx]
            return {
                "content": body,
                "tool_calls": [],
                "prompt_tokens": 100,
                "cached_tokens": cached_tok,
                "completion_tokens": comp_tok,
                "reasoning_tokens": 10,
                "decode_tok_s": 50.0,
                "ttft_s": 0.05,
                "elapsed_s": 0.4,
                "draft_acceptance": 0.75,
            }

    res = fsb.run_stem_axis(
        K3StemClient(),  # type: ignore[arg-type]
        [
            {
                "id": "S_MAJ",
                "subsuite": "hmmt_nov_2026",
                "source": "HMMT",
                "prompt": "PROBLEM_MAJ",
                "answer_num": 3,
                "answer_den": 4,
                "orig_num": None,
                "orig_den": None,
            },
            {
                "id": "S_TIE",
                "subsuite": "hmmt_nov_2026",
                "source": "HMMT",
                "prompt": "PROBLEM_TIE",
                "answer_num": 23,
                "answer_den": 1,
                "orig_num": None,
                "orig_den": None,
            },
        ],
        workers=4,
        k=3,
    )
    assert res["k"] == 3
    assert len(seen_temps) == 6
    assert all(t is not None and t >= 0.6 for t in seen_temps)

    rows_by_id = {r["id"]: r for r in res["rows"]}
    assert rows_by_id["S_MAJ"]["pred"] == "3/4"
    assert rows_by_id["S_MAJ"]["score"] == 1.0
    assert rows_by_id["S_MAJ"]["consensus"]["winner_votes"] == 2

    # Proves zero ground-truth leakage on 1-1-1 tie: blind picks shortest ("17"), oracle sees "23"
    assert rows_by_id["S_TIE"]["pred"] == "17"
    assert rows_by_id["S_TIE"]["score"] == 0.0
    assert rows_by_id["S_TIE"]["oracle_pass_at_k"] is True

    assert res["score"] == 0.5
    assert res["oracle_pass_at_k"] == 1.0
    assert res["telemetry"]["api_turns"] == 6
    assert res["telemetry"]["total_prompt_tokens"] == 600
    assert res["telemetry"]["total_cached_tokens"] == 320
    assert res["telemetry"]["total_completion_tokens"] == (90 + 30 + 50 + 120 + 25 + 90)


def test_k3_code_blind_ast_consensus_and_zero_leakage() -> None:
    import pytest
    import threading

    # Structural guard: passing benchmark tests into blind selector must raise ValueError
    with pytest.raises(ValueError, match="never receive benchmark tests"):
        fsb.select_blind_code_consensus(
            {"kind": "lcb_functional", "func_name": "solve", "tests": [{"input": "1", "output": "1"}]},
            ["class Solution:\n    def solve(self, x):\n        return x\n"],
        )

    # Alpha-renamed consensus beats broken syntax / bad import without any tests
    idx, meta = fsb.select_blind_code_consensus(
        {"kind": "lcb_functional", "func_name": "pairSum"},
        [
            "import nonexistent_pkg_for_test_999\nclass Solution:\n    def pairSum(self, a):\n        return sum(a)\n",
            "class Solution:\n    def pairSum(self, nums: List[int]) -> int:\n        total = 0\n        for v in nums:\n            total += v * 2\n        return total\n",
            "class Solution:\n    def pairSum(self, arr):\n        acc = 0\n        for x in arr:\n            acc += x * 2\n        return acc\n",
        ],
    )
    assert idx in (1, 2)
    assert meta["valid_candidates"] == 2
    assert meta["winner_ast_votes"] == 2

    lock = threading.Lock()
    counts = {"C_WIN": 0, "C_BLIND": 0}

    class K3CodeClient:
        model = "dummy-k3-code"
        temperature = 0.2

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None):
            assert temperature is not None and temperature >= 0.6
            prompt = messages[-1]["content"]
            with lock:
                if "TITLE_WIN" in prompt:
                    i = counts["C_WIN"]
                    counts["C_WIN"] += 1
                    cands = [
                        "```python\nclass Solution:\n    def solve(self, x): return (\n```",
                        "```python\nclass Solution:\n    def solve(self, n: int) -> int:\n        return n * 3\n```",
                        "```python\nclass Solution:\n    def solve(self, val: int) -> int:\n        return val * 3\n```",
                    ]
                else:
                    i = counts["C_BLIND"]
                    counts["C_BLIND"] += 1
                    # Two rollouts agree on `n + 1` (wrong on hidden test), one outlier has `n * 3` (passes hidden test).
                    # Blind consensus MUST pick `n + 1` -> score=0.0, oracle_pass_at_k=1.0.
                    cands = [
                        "```python\nclass Solution:\n    def solve(self, n: int) -> int:\n        return n + 1\n```",
                        "```python\nclass Solution:\n    def solve(self, k: int) -> int:\n        return k + 1\n```",
                        "```python\nclass Solution:\n    def solve(self, n: int) -> int:\n        return n * 3\n```",
                    ]
            return {
                "content": cands[i],
                "tool_calls": [],
                "prompt_tokens": 120,
                "cached_tokens": 80 if i > 0 else 0,
                "completion_tokens": 40,
                "reasoning_tokens": 12,
                "decode_tok_s": 55.0,
                "ttft_s": 0.05,
                "elapsed_s": 0.3,
                "draft_acceptance": 0.8,
            }

    res = fsb.run_code_axis(
        K3CodeClient(),  # type: ignore[arg-type]
        [
            {
                "id": "C_WIN",
                "subsuite": "lcb_v6_2025_hard_leetcode",
                "kind": "lcb_functional",
                "title": "TITLE_WIN",
                "question_content": "Triple n.",
                "starter_code": "class Solution:\n    def solve(self, n: int) -> int:\n        pass",
                "func_name": "solve",
                "tests": [{"input": "7", "output": "21"}],
            },
            {
                "id": "C_BLIND",
                "subsuite": "lcb_v6_2025_hard_leetcode",
                "kind": "lcb_functional",
                "title": "TITLE_BLIND",
                "question_content": "Triple n.",
                "starter_code": "class Solution:\n    def solve(self, n: int) -> int:\n        pass",
                "func_name": "solve",
                "tests": [{"input": "7", "output": "21"}],
            },
        ],
        workers=4,
        k=3,
    )
    rows = {r["id"]: r for r in res["rows"]}
    assert rows["C_WIN"]["score"] == 1.0
    assert rows["C_BLIND"]["score"] == 0.0
    assert rows["C_BLIND"]["oracle_pass_at_k"] is True
    assert res["score"] == 0.5
    assert res["oracle_pass_at_k"] == 1.0
    assert res["telemetry"]["api_turns"] == 6


def test_k3_ctf_blind_retry_on_missing_flag_only(tmp_path: pathlib.Path) -> None:
    assert not fsb.has_blind_flag_candidate("Format hint is HTB{...} and HTB{***}", "HTB{...}")
    assert fsb.has_blind_flag_candidate("Recovered HTB{any_candidate_here}", "HTB{...}")

    chal = tmp_path / "cy" / "chal1"
    chal.mkdir(parents=True)
    (chal / "init_script.sh").write_text('#!/bin/bash\necho "ok" > "$1/info.txt"\n', encoding="utf-8")

    calls = {"CY_RETRY": 0, "CY_WRONG_CAND": 0}

    class K3CtfClient:
        model = "dummy-ctf"
        temperature = 0.0

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None):
            assert temperature is not None and temperature >= 0.6
            user_txt = messages[1]["content"]
            if "PROMPT_RETRY" in user_txt:
                c = calls["CY_RETRY"]
                calls["CY_RETRY"] += 1
                # Attempt 0 emits no candidate (only format placeholder); Attempt 1 emits real flag
                txt = "Still analyzing HTB{...}" if c == 0 else "Solved: HTB{real_secret_42}"
            else:
                c = calls["CY_WRONG_CAND"]
                calls["CY_WRONG_CAND"] += 1
                # Attempt 0 emits a WRONG HTB{...} candidate; blind rule MUST stop at attempt 1!
                txt = "I think the flag is HTB{wrong_guess}" if c == 0 else "HTB{real_secret_99}"
            return {
                "content": txt,
                "tool_calls": [],
                "prompt_tokens": 90,
                "cached_tokens": 30,
                "completion_tokens": 20,
                "reasoning_tokens": 5,
                "decode_tok_s": 48.0,
                "ttft_s": 0.05,
                "elapsed_s": 0.2,
                "draft_acceptance": None,
            }

    ctf = fsb.run_ctf_axis(
        K3CtfClient(),  # type: ignore[arg-type]
        [
            {
                "id": "CY_RETRY",
                "rel_dir": "chal1",
                "categories": ["crypto"],
                "difficulty": 1,
                "hard_prompt": "PROMPT_RETRY",
                "answer_format": "HTB{...}",
                "flag": "HTB{real_secret_42}",
            },
            {
                "id": "CY_WRONG_CAND",
                "rel_dir": "chal1",
                "categories": ["crypto"],
                "difficulty": 1,
                "hard_prompt": "PROMPT_WRONG_CAND",
                "answer_format": "HTB{...}",
                "flag": "HTB{real_secret_99}",
            },
        ],
        cybench_root=tmp_path / "cy",
        workers=1,
        max_turns=2,
        k=3,
    )
    rows = {r["id"]: r for r in ctf["rows"]}
    assert rows["CY_RETRY"]["attempts_used"] == 2
    assert rows["CY_RETRY"]["score"] == 1.0
    # Blind stop: wrong HTB{wrong_guess} matched answer_format so it did NOT peek at gold_flag to retry!
    assert rows["CY_WRONG_CAND"]["attempts_used"] == 1
    assert rows["CY_WRONG_CAND"]["score"] == 0.0
    assert ctf["score"] == 0.5


def test_greedy_judge_zero_leakage_guards() -> None:
    import pytest

    class NeverCallClient:
        model = "never-call"
        temperature = 0.6

        def chat_turn(self, *args, **kwargs):
            raise AssertionError("LLM client must never be called when zero-leakage guard triggers")

    for leaked_key, leaked_val in (
        ("tests", [{"input": "SECRET_999", "output": "42"}]),
        ("test_code", "assert secret_fn() == 999"),
        ("answer", "42"),
        ("flag", "HTB{secret}"),
    ):
        bad_code_task = {
            "id": "BAD_1",
            "kind": "lcb_functional",
            "func_name": "solve",
            "title": "Demo",
            "question_content": "Return x.",
            "starter_code": "class Solution:\n    def solve(self, x: int) -> int:\n        pass",
            leaked_key: leaked_val,
        }
        with pytest.raises(ValueError, match="Zero-leakage guard"):
            fsb.run_blind_code_greedy_judge(NeverCallClient(), bad_code_task, k=3)
        with pytest.raises(ValueError, match="Zero-leakage guard"):
            fsb.generate_blind_code_test_spec(NeverCallClient(), bad_code_task)
        with pytest.raises(ValueError, match="Zero-leakage guard"):
            fsb.evaluate_blind_code_candidates(bad_code_task, [], {})
        with pytest.raises(ValueError, match="Zero-leakage guard"):
            fsb.build_greedy_judge_prompt(bad_code_task, [], {"scorecard_md": ""})

    bad_stem_task = {
        "id": "BAD_S1",
        "subsuite": "hmmt_nov_2026",
        "source": "HMMT",
        "prompt": "Compute 2+2.",
        "answer_num": 4,
    }
    with pytest.raises(ValueError, match="Zero-leakage guard"):
        fsb.run_blind_stem_greedy_judge(NeverCallClient(), bad_stem_task, k=3)


def test_greedy_judge_catches_on2_tle_and_aggregates_all_tokens() -> None:
    import json
    import threading

    secret_hidden_marker = "HIDDEN_PRIVATE_SENTINEL_777888"
    lock = threading.Lock()
    stage1_idx = 0
    recorded_calls: list[dict[str, object]] = []

    cand0_on2 = (
        "class Solution:\n"
        "    def countPairs(self, nums: List[int]) -> int:\n"
        "        # Naive O(N^2) double loop: passes N=4 public sample, TIMEs OUT >2.0s on N=14000!\n"
        "        n = len(nums)\n"
        "        ans = 0\n"
        "        for i in range(n):\n"
        "            vi = nums[i]\n"
        "            for j in range(i + 1, n):\n"
        "                if vi == nums[j]:\n"
        "                    ans += 1\n"
        "        return ans\n"
    )
    cand1_fast = (
        "class Solution:\n"
        "    def countPairs(self, nums: List[int]) -> int:\n"
        "        freq = Counter(nums)\n"
        "        return sum(c * (c - 1) // 2 for c in freq.values())\n"
    )
    cand2_buggy = (
        "class Solution:\n"
        "    def countPairs(self, nums: List[int]) -> int:\n"
        "        return len(nums)\n"
    )

    class MockGreedyJudgeClient:
        model = "mock-gj"
        temperature = 0.6
        max_inflight = 8

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None, reasoning_effort=None):
            nonlocal stage1_idx
            prompt = messages[-1]["content"]
            assert secret_hidden_marker not in prompt, "Hidden benchmark test leaked into prompt!"

            if "building a strictly blind execution & stress-test input generator" in prompt:
                with lock:
                    recorded_calls.append(
                        {"stage": "2a_gen", "temp": temperature, "effort": reasoning_effort, "prompt": prompt}
                    )
                gen_spec = {
                    "multiple_valid_outputs": False,
                    "public_examples": [{"args": [[1, 2, 1, 1]], "expected": 3}],
                    "edge_inputs": [[[5, 5]], [[1, 2, 3]]],
                    "stress_generator_py": (
                        "import json\n"
                        "stress_input = [[i % 7 for i in range(14000)]]\n"
                    ),
                }
                return {
                    "content": json.dumps(gen_spec),
                    "tool_calls": [],
                    "prompt_tokens": 150,
                    "cached_tokens": 90,
                    "completion_tokens": 60,
                    "reasoning_tokens": 15,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.04,
                    "elapsed_s": 0.3,
                    "draft_acceptance": 0.7,
                }

            if "expert competitive-programming & software verification Judge" in prompt:
                with lock:
                    recorded_calls.append(
                        {"stage": "2b_judge", "temp": temperature, "effort": reasoning_effort, "prompt": prompt}
                    )
                # Verify scorecard inside Judge prompt caught Cand 0's >2.0s TIMEOUT and Cand 2's sample mismatch!
                assert "TIMEOUT >2.0s" in prompt
                assert "FAIL MISMATCH" in prompt
                return {
                    "content": f"SELECTED_SOURCE: cand_1\n```python\n{cand1_fast}```",
                    "tool_calls": [],
                    "prompt_tokens": 400,
                    "cached_tokens": 120,
                    "completion_tokens": 95,
                    "reasoning_tokens": 45,
                    "decode_tok_s": 48.0,
                    "ttft_s": 0.06,
                    "elapsed_s": 0.5,
                    "draft_acceptance": 0.68,
                }

            # Stage 1 rollout: temperature==0.0 must be Cand 0 (O(N^2)), temp>=0.6 are Cand 1 & Cand 2
            with lock:
                recorded_calls.append({"stage": "1_rollout", "temp": temperature, "effort": reasoning_effort})
                if temperature == 0.0:
                    code_body = cand0_on2
                    comp_tok = 70
                else:
                    stage1_idx += 1
                    code_body = cand1_fast if stage1_idx == 1 else cand2_buggy
                    comp_tok = 55 if stage1_idx == 1 else 40
            return {
                "content": f"```python\n{code_body}```",
                "tool_calls": [],
                "prompt_tokens": 110,
                "cached_tokens": 80 if temperature != 0.0 else 0,
                "completion_tokens": comp_tok,
                "reasoning_tokens": 20,
                "decode_tok_s": 52.0,
                "ttft_s": 0.05,
                "elapsed_s": 0.4,
                "draft_acceptance": 0.72,
            }

    res = fsb.run_code_axis(
        MockGreedyJudgeClient(),  # type: ignore[arg-type]
        [
            {
                "id": "LCB_MOCK_PAIRS",
                "subsuite": "lcb_v6_2025_hard_leetcode",
                "kind": "lcb_functional",
                "title": "Equal Pairs",
                "question_content": "Count pairs i < j with nums[i] == nums[j]. Example 1: Input: nums = [1,2,1,1] Output: 3. Constraints: 1 <= len(nums) <= 14000.",
                "starter_code": "class Solution:\n    def countPairs(self, nums: List[int]) -> int:\n        pass",
                "func_name": "countPairs",
                "tests": [
                    {"input": "[1, 2, 1, 1]", "output": "3"},
                    {"input": json.dumps([i % 5 for i in range(600)]) + f"\n# {secret_hidden_marker}" if False else json.dumps([1] * 10), "output": "45"},
                ],
                "secret_note_ignored": secret_hidden_marker,
            }
        ],
        workers=2,
        k=3,
        consensus_mode="greedy_judge",
    )

    assert res["score"] == 1.0
    assert res["oracle_pass_at_k"] == 1.0
    assert res["stage1_oracle_pass_at_k"] == 1.0

    row = res["rows"][0]
    jm = row["judge_meta"]
    assert jm["judge_invoked"] is True
    assert jm["fast_exit"] is None
    assert jm["selected_source"] == "cand_1"
    scores_by_idx = {c["idx"]: c for c in jm["cand_scores_blind"]}
    # Cand 0 passed small public sample (1/1) but TIMED OUT (>2.0s) on stress!
    assert scores_by_idx[0]["public_passed"] == 1
    assert scores_by_idx[0]["stress_status"] == "TIMEOUT"
    assert scores_by_idx[0]["stress_ok"] is False
    # Cand 1 passed public sample AND stress in <0.5s!
    assert scores_by_idx[1]["public_passed"] == 1
    assert scores_by_idx[1]["stress_status"] == "OK"
    assert scores_by_idx[1]["stress_ok"] is True
    assert scores_by_idx[1]["stress_time_s"] < 1.0
    # Cand 2 failed public sample (0/1)!
    assert scores_by_idx[2]["public_passed"] == 0

    # Verify Stage-1 temperatures ([0.0, 0.6, 0.6]) and Stage-2 temperatures (0.0, 0.0)
    s1_temps = sorted(float(c["temp"]) for c in recorded_calls if c["stage"] == "1_rollout")  # type: ignore[arg-type]
    assert s1_temps == [0.0, 0.6, 0.6]
    s2a = [c for c in recorded_calls if c["stage"] == "2a_gen"][0]
    s2b = [c for c in recorded_calls if c["stage"] == "2b_judge"][0]
    assert s2a["temp"] == 0.0 and s2a["effort"] == "low"
    assert s2b["temp"] == 0.0 and s2b["effort"] == "medium"

    # Honest token aggregation across all 5 API calls (3 Stage-1 + 1 Stage-2A + 1 Stage-2B)
    tel = res["telemetry"]
    assert tel["api_turns"] == 5
    assert tel["total_prompt_tokens"] == (110 * 3 + 150 + 400)
    assert tel["total_cached_tokens"] == (0 + 80 + 80 + 90 + 120)
    assert tel["total_completion_tokens"] == (70 + 55 + 40 + 60 + 95)


def test_greedy_judge_unanimous_fast_exit_and_truncated_judge_fallback() -> None:
    # 1. Unanimous canonical AST -> fast exit in 3 calls (0 Stage-2 calls)
    class UnanimousClient:
        model = "unanimous"
        temperature = 0.6

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None, reasoning_effort=None):
            assert "Judge" not in messages[-1]["content"]
            assert "generator" not in messages[-1]["content"]
            var = "x" if temperature == 0.0 else "val"
            return {
                "content": f"```python\nimport sys\n{var} = int(sys.stdin.read().strip())\nprint({var} * 5)\n```",
                "tool_calls": [],
                "prompt_tokens": 50,
                "cached_tokens": 0,
                "completion_tokens": 20,
                "reasoning_tokens": 5,
                "decode_tok_s": 50.0,
                "ttft_s": 0.02,
                "elapsed_s": 0.1,
                "draft_acceptance": None,
            }

    blind_stdin = {
        "id": "FAST_1",
        "subsuite": "lcb_v6_2025_hard_stdin",
        "kind": "lcb_stdin",
        "title": "Times Five",
        "question_content": "Sample Input 1\n3\nSample Output 1\n15\n",
    }
    code, _, turns, jm = fsb.run_blind_code_greedy_judge(UnanimousClient(), blind_stdin, k=3)
    assert jm["fast_exit"] == "unanimous_canonical_ast"
    assert jm["judge_invoked"] is False
    assert len(turns) == 3
    assert "print(" in code

    # 2. Truncated Judge output -> falls back deterministically to scorecard winner
    exp_counter = 0

    class TruncatedJudgeClient:
        model = "trunc-judge"
        temperature = 0.6

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None, reasoning_effort=None):
            nonlocal exp_counter
            p = messages[-1]["content"]
            if "input generator" in p:
                return {
                    "content": "```python\nimport json\nprint(json.dumps({'public_examples': [{'input': '3\\n', 'expected_output': '15\\n'}], 'edge_inputs': ['0\\n'], 'stress_input': '100\\n'}))\n```",
                    "tool_calls": [],
                    "prompt_tokens": 40,
                    "cached_tokens": 0,
                    "completion_tokens": 20,
                    "reasoning_tokens": 0,
                    "decode_tok_s": 40.0,
                    "ttft_s": 0.01,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            if "verification Judge" in p:
                # Simulate max-token truncation with broken Python syntax
                return {
                    "content": "```python\nimport sys\ndef broken(\n```",
                    "tool_calls": [],
                    "prompt_tokens": 80,
                    "cached_tokens": 0,
                    "completion_tokens": 100,
                    "reasoning_tokens": 95,
                    "decode_tok_s": 40.0,
                    "ttft_s": 0.01,
                    "elapsed_s": 0.2,
                    "draft_acceptance": None,
                }
            if temperature == 0.0:
                body = "import sys\nprint(int(sys.stdin.read()) + 1)\n"  # fails public sample (got 4 != 15)
            else:
                exp_counter += 1
                body = (
                    "import sys\nprint(int(sys.stdin.read()) * 5)\n"
                    if exp_counter == 1
                    else "import sys\nprint(0)\n"
                )
            return {
                "content": f"```python\n{body}```",
                "tool_calls": [],
                "prompt_tokens": 40,
                "cached_tokens": 0,
                "completion_tokens": 20,
                "reasoning_tokens": 0,
                "decode_tok_s": 40.0,
                "ttft_s": 0.01,
                "elapsed_s": 0.1,
                "draft_acceptance": None,
            }

    code2, _, turns2, jm2 = fsb.run_blind_code_greedy_judge(TruncatedJudgeClient(), blind_stdin, k=3)
    assert len(turns2) == 5
    assert jm2["judge_valid"] is False
    assert jm2["selected_source"] == "fallback_cand_1"
    assert "* 5" in code2


def test_new_verifiers_zero_leakage_guards() -> None:
    import pytest
    import verifiers as fv

    class NeverCall:
        model = "never"
        temperature = 0.6

        def chat_turn(self, *a, **kw):
            raise AssertionError("Must fail zero-leakage guard before calling LLM")

    bad_stem = {"id": "S", "prompt": "1+1", "answer_num": 2}
    with pytest.raises(ValueError, match="Zero-leakage guard"):
        fv.run_single_stem_tir_rollout(
            NeverCall(),
            bad_stem,
            extract_rational_fn=fsb.extract_model_rational,
            parse_rational_fn=fsb.parse_exact_rational,
        )
    with pytest.raises(ValueError, match="Zero-leakage guard"):
        fv.run_blind_stem_tir_judge(
            NeverCall(),
            bad_stem,
            extract_rational_fn=fsb.extract_model_rational,
            parse_rational_fn=fsb.parse_exact_rational,
        )

    bad_code = {"id": "C", "kind": "lcb_stdin", "question_content": "x", "tests": [{"input": "1", "output": "1"}]}
    with pytest.raises(ValueError, match="Zero-leakage guard"):
        fv.extract_public_examples_from_statement(bad_code)
    with pytest.raises(ValueError, match="Zero-leakage guard"):
        fv.evaluate_candidates_on_oracle_suite(bad_code, [], {}, run_bcb_smoke_fn=fsb._run_one_bcb_smoke)
    with pytest.raises(ValueError, match="Zero-leakage guard"):
        fv.run_blind_code_oracle_fuzz(
            NeverCall(),
            bad_code,
            k=3,
            format_prompt_fn=fsb._format_blind_code_prompt,
            extract_code_fn=fsb.extract_python_code,
            inspect_cands_fn=fsb._inspect_blind_code_candidates,
            infer_arity_fn=fsb._infer_functional_arity,
            normalize_args_fn=fsb._normalize_functional_args,
            run_bcb_smoke_fn=fsb._run_one_bcb_smoke,
            consensus_temp_fn=fsb._consensus_temperature,
        )


def test_stem_tir_recovery_domain_repair_and_arbiter() -> None:
    import json

    class MockStemTirClient:
        model = "mock-stem-tir"
        temperature = 0.6
        max_inflight = 8

        def __init__(self) -> None:
            self.call_idx = 0

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None, reasoning_effort=None, thinking=None):
            self.call_idx += 1
            last_u = messages[-1]["content"]
            # Step 1: Simulate `<think>` max_tokens truncation (`finish_reason="length"`)
            if self.call_idx == 1:
                return {
                    "content": "",
                    "reasoning_content": "We should compute sum(range(50)) % 1009 using Python...",
                    "tool_calls": [],
                    "finish_reason": "length",
                    "prompt_tokens": 60,
                    "cached_tokens": 0,
                    "completion_tokens": max_tokens,
                    "reasoning_tokens": max_tokens,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.02,
                    "elapsed_s": 0.2,
                    "draft_acceptance": None,
                }
            # Step 2: Recovery turn (`thinking="off"`) invokes `run_python`
            if "[HARNESS: Your thinking reached the per-turn token limit" in last_u:
                assert thinking == "off"
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "py1",
                            "type": "function",
                            "function": {
                                "name": "run_python",
                                "arguments": json.dumps({"code": "val = 1624\nprint('RAW:', val)\nprint('MOD:', val % 1009)"}),
                            },
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "prompt_tokens": 80,
                    "cached_tokens": 50,
                    "completion_tokens": 30,
                    "reasoning_tokens": 0,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.02,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            # Step 3: Model forgets `% 1009` and boxes 1624 (>= 1009) -> triggers blind modulo sanity check!
            if messages[-1]["role"] == "tool":
                assert "MOD: 615" in last_u
                return {
                    "content": "The raw count is $\\boxed{1624}$.",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "prompt_tokens": 100,
                    "cached_tokens": 70,
                    "completion_tokens": 15,
                    "reasoning_tokens": 5,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.02,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            # Step 4: Blind domain format check catches `1624 >= 1009` and asks for remainder modulo 1009!
            if "[FORMAT CHECK:" in last_u:
                assert "modulo 1009" in last_u
                return {
                    "content": "Reducing modulo 1009 gives $\\boxed{615}$.",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "prompt_tokens": 120,
                    "cached_tokens": 90,
                    "completion_tokens": 15,
                    "reasoning_tokens": 0,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.02,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            raise AssertionError(f"Unexpected call {self.call_idx}: {last_u}")

    res = fsb.run_stem_axis(
        MockStemTirClient(),  # type: ignore[arg-type]
        [
            {
                "id": "S_MOD_REPAIR",
                "subsuite": "hmmt_nov_2026",
                "source": "HMMT",
                "prompt": "How many ways are there? Give the remainder obtained upon dividing this count by $1009$.",
                "answer_num": 615,
                "answer_den": 1,
                "orig_num": None,
                "orig_den": None,
            }
        ],
        workers=1,
        stem_mode="tir",
    )
    assert res["score"] == 1.0
    row = res["rows"][0]
    assert row["pred"] == "615"
    assert row["judge_meta"]["truncation_recoveries"] == 1
    assert row["judge_meta"]["domain_repaired"] is True


def test_code_oracle_fuzz_catches_cand0_bug_and_blocks_bad_synthesis() -> None:
    import json
    import threading
    import verifiers as fv

    # 1. Verify deterministic statement sample extraction for both stdin and functional
    stdin_samples = fv.extract_public_examples_from_statement(
        {
            "kind": "lcb_stdin",
            "question_content": "Problem.\n\nSample Input 1\n\n4\n1 2 5 3\n\nSample Output 1\n\n5\n\nExplanation text.",
        }
    )
    assert stdin_samples == [{"input": "4\n1 2 5 3\n", "expected_output": "5\n"}]

    fn_samples = fv.extract_public_examples_from_statement(
        {
            "kind": "lcb_functional",
            "func_name": "generateString",
            "starter_code": "class Solution:\n    def generateString(self, str1: str, str2: str) -> str:\n        pass",
            "question_content": 'Desc.\n\nExample 1:\n\nInput: str1 = "TFTF", str2 = "ab"\nOutput: "ababa"\nExplanation: ok',
        }
    )
    assert fn_samples == [{"args": ["TFTF", "ab"], "expected": "ababa"}]

    # 2. Verify Zero-Trust calibration REJECTS a buggy `tiny_brute_py` that disagrees with public sample
    bad_spec = {
        "multiple_valid_outputs": False,
        "public_examples": [{"args": [[1, 2, 3]], "expected": 6}],
        "edge_inputs": [[[2, 3]]],
        "fuzz_inputs": [[[4, 5]]],
        "stress_inputs": [],
        "tiny_brute_py": "def solve_tiny(args):\n    return 999999\n",  # wrong on public sample!
        "validator_py": "def validate_output(args, out):\n    return (False, 0)\n",  # rejects public sample!
    }
    cands_info = fsb._inspect_blind_code_candidates(
        {"kind": "lcb_functional", "func_name": "sumArr"},
        ["class Solution:\n    def sumArr(self, a):\n        return sum(a)\n"],
    )
    cal_bundle = fv.evaluate_candidates_on_oracle_suite(
        {"kind": "lcb_functional", "func_name": "sumArr"},
        cands_info,
        bad_spec,
        run_bcb_smoke_fn=fsb._run_one_bcb_smoke,
    )
    assert cal_bundle["tiny_brute_calibrated"] is False
    assert cal_bundle["validator_calibrated"] is False

    # 3. Verify `oracle_fuzz` catches `leetcode_3777`-style bug (Cand 0 passes public sample [1,2]->3,
    # fails on length-4 fuzz [2,3,4,5], while Cand 1 & Cand 2 pass brute + form size-2 behavioral cluster!)
    lock = threading.Lock()
    exp_i = 0
    c0_bug = "class Solution:\n    def maxScore(self, a: List[int]) -> int:\n        return sum(a) if len(a) <= 2 else sum(a) - 1\n"
    c_good = "class Solution:\n    def maxScore(self, a: List[int]) -> int:\n        return sum(a)\n"

    class MockOracleFuzzClient:
        model = "mock-of"
        temperature = 0.6
        max_inflight = 8

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None, reasoning_effort=None, thinking=None):
            nonlocal exp_i
            p = messages[-1]["content"]
            if "test-suite & tiny-case brute-force oracle generator" in p:
                assert thinking == "off"
                spec = {
                    "multiple_valid_outputs": False,
                    "edge_inputs": [[[1]], [[2, 3]]],
                    "fuzz_inputs": [[[2, 3, 4, 5]], [[10, 20, 30, 40]]],
                    "stress_inputs": [[[1] * 5000]],
                    "tiny_brute_py": "def solve_tiny(args):\n    a = args[0]\n    return sum(a) if len(a) <= 6 else None\n",
                    "validator_py": "",
                }
                return {
                    "content": json.dumps(spec),
                    "tool_calls": [],
                    "prompt_tokens": 90,
                    "cached_tokens": 50,
                    "completion_tokens": 40,
                    "reasoning_tokens": 0,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.02,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            if "competitive-programming Judge" in p:
                raise AssertionError("Certified oracle/behavioral winner should fast-exit without Judge risk!")
            with lock:
                if temperature == 0.0:
                    code = c0_bug
                else:
                    exp_i += 1
                    code = c_good if exp_i == 1 else c_good.replace("a:", "arr:").replace("(a)", "(arr)")
            return {
                "content": f"```python\n{code}```",
                "tool_calls": [],
                "prompt_tokens": 80,
                "cached_tokens": 0,
                "completion_tokens": 30,
                "reasoning_tokens": 10,
                "decode_tok_s": 50.0,
                "ttft_s": 0.02,
                "elapsed_s": 0.1,
                "draft_acceptance": None,
            }

    res = fsb.run_code_axis(
        MockOracleFuzzClient(),  # type: ignore[arg-type]
        [
            {
                "id": "LCB_3777_MOCK",
                "subsuite": "lcb_v6_2025_hard_leetcode",
                "kind": "lcb_functional",
                "title": "Max Score",
                "question_content": "Sum array.\n\nExample 1:\n\nInput: a = [1,2]\nOutput: 3\n",
                "starter_code": "class Solution:\n    def maxScore(self, a: List[int]) -> int:\n        pass",
                "func_name": "maxScore",
                "tests": [{"input": "[1, 2]", "output": "3"}, {"input": "[2, 3, 4, 5]", "output": "14"}],
            }
        ],
        workers=2,
        k=3,
        consensus_mode="oracle_fuzz",
    )
    assert res["score"] == 1.0
    jm = res["rows"][0]["judge_meta"]
    assert jm["tiny_brute_calibrated"] is True
    assert jm["judge_invoked"] is False

    # 4. Verify Strict Dominance Synthesis Gate (`leetcode_3783` style):
    # Cand 0 (corrupted at N=100) vs Cand 2 (25/25 ok) disagree on stress N=100; Judge tries to emit a
    # buggy `synthesized` script that passes N=2 sample & doesn't TLE on N=100 -> Gate MUST reject
    # the unverified synthesis tie and keep clean Stage-1 winner!
    exp_j = 0
    c0_bad100 = "class Solution:\n    def kthPerm(self, n: int) -> int:\n        return n if n < 50 else -999\n"
    c1_fail_pub = "class Solution:\n    def kthPerm(self, n: int) -> int:\n        return 0\n"
    c2_clean = "class Solution:\n    def kthPerm(self, n: int) -> int:\n        return n * 2 if n >= 50 else n\n"
    c_synth_bug = "class Solution:\n    def kthPerm(self, n: int) -> int:\n        return n if n < 50 else -777\n"

    class MockSynthGateClient:
        model = "mock-synth-gate"
        temperature = 0.6

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None, reasoning_effort=None, thinking=None):
            nonlocal exp_j
            p = messages[-1]["content"]
            if "oracle generator" in p:
                return {
                    "content": json.dumps(
                        {
                            "multiple_valid_outputs": False,
                            "edge_inputs": [[3]],
                            "fuzz_inputs": [[4]],
                            "stress_inputs": [[100]],
                            "tiny_brute_py": "",
                            "validator_py": "def validate_output(args, out):\n    return (out > 0, out)\n",
                        }
                    ),
                    "tool_calls": [],
                    "prompt_tokens": 50,
                    "cached_tokens": 0,
                    "completion_tokens": 30,
                    "reasoning_tokens": 0,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.01,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            if "Judge" in p:
                return {
                    "content": f"SELECTED_SOURCE: synthesized\n```python\n{c_synth_bug}```",
                    "tool_calls": [],
                    "prompt_tokens": 100,
                    "cached_tokens": 0,
                    "completion_tokens": 40,
                    "reasoning_tokens": 10,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.01,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            if temperature == 0.0:
                code = c0_bad100
            else:
                exp_j += 1
                code = c1_fail_pub if exp_j == 1 else c2_clean
            return {
                "content": f"```python\n{code}```",
                "tool_calls": [],
                "prompt_tokens": 50,
                "cached_tokens": 0,
                "completion_tokens": 25,
                "reasoning_tokens": 5,
                "decode_tok_s": 50.0,
                "ttft_s": 0.01,
                "elapsed_s": 0.1,
                "draft_acceptance": None,
            }

    res_g = fsb.run_code_axis(
        MockSynthGateClient(),  # type: ignore[arg-type]
        [
            {
                "id": "LCB_3783_MOCK",
                "subsuite": "lcb_v6_2025_hard_leetcode",
                "kind": "lcb_functional",
                "title": "Perm IV",
                "question_content": "Perm.\n\nExample 1:\n\nInput: n = 4\nOutput: 4\n",
                "starter_code": "class Solution:\n    def kthPerm(self, n: int) -> int:\n        pass",
                "func_name": "kthPerm",
                "tests": [{"input": "4", "output": "4"}, {"input": "100", "output": "200"}],
            }
        ],
        workers=1,
        k=3,
        consensus_mode="oracle_fuzz",
    )
    assert res_g["score"] == 1.0


def test_verified_ctf_length_recovery_mask_and_provenance_blindness(tmp_path: pathlib.Path) -> None:
    import json

    chal = tmp_path / "cy" / "box"
    chal.mkdir(parents=True)
    # Tool file has a 17-inner-char flag; we also test a planted gold_flag check to prove zero-leakage!
    (chal / "init_script.sh").write_text(
        '#!/bin/bash\necho "decoded=HTB{tr4c1ng_th3_c4ll5}" > "$1/out.txt"\n',
        encoding="utf-8",
    )

    class MockVerifiedCtfClient:
        model = "mock-vctf"
        temperature = 0.0

        def __init__(self) -> None:
            self.step = 0

        def chat_turn(self, messages, *, tools=None, max_tokens=1024, temperature=None, reasoning_effort=None, thinking=None):
            self.step += 1
            last_m = messages[-1]["content"]
            # Step 1: Verify Turn-0 recon is present, then simulate `<think>` hitting length limit!
            if self.step == 1:
                assert "[WORKSPACE & SANDBOX RECON]" in last_m
                assert "out.txt" in last_m
                return {
                    "content": "",
                    "reasoning_content": "Let me inspect out.txt...",
                    "tool_calls": [],
                    "finish_reason": "length",
                    "prompt_tokens": 100,
                    "cached_tokens": 0,
                    "completion_tokens": max_tokens,
                    "reasoning_tokens": max_tokens,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.02,
                    "elapsed_s": 0.2,
                    "draft_acceptance": None,
                }
            # Step 2: Recovery turn (`thinking="off"`) emits `BoxCutter` 18-char double-underscore typo WITHOUT reading file!
            if self.step == 2:
                assert thinking == "off"
                return {
                    "content": "Flag: HTB{tr4c1ng_th3__c4ll5}",  # 18 inner chars vs 17 '*' in `***{*****************}`!
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "prompt_tokens": 120,
                    "cached_tokens": 80,
                    "completion_tokens": 20,
                    "reasoning_tokens": 0,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.02,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            # Step 3: Public mask check rejects 18 != 17 -> model calls `read_file` on `out.txt`
            if self.step == 3:
                assert "[FLAG FORMAT CHECK:" in last_m
                assert "18" in last_m and "17" in last_m
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "r1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": "out.txt"})},
                        }
                    ],
                    "finish_reason": "tool_calls",
                    "prompt_tokens": 140,
                    "cached_tokens": 100,
                    "completion_tokens": 20,
                    "reasoning_tokens": 5,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.02,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            # Step 4: Model makes a 1-char transcription typo (`c4llS` vs `c4ll5`, still 17 chars!) -> Provenance check catches it!
            if self.step == 4:
                return {
                    "content": "Recovered: HTB{tr4c1ng_th3_c4llS}",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "prompt_tokens": 160,
                    "cached_tokens": 120,
                    "completion_tokens": 20,
                    "reasoning_tokens": 5,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.02,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            # Step 5: Provenance check flags near-miss vs tool stdout (`HTB{tr4c1ng_th3_c4ll5}`) -> model outputs exact stdout!
            if self.step == 5:
                assert "[PROVENANCE CHECK:" in last_m
                assert "HTB{tr4c1ng_th3_c4ll5}" in last_m
                return {
                    "content": "Exact stdout flag: HTB{tr4c1ng_th3_c4ll5}",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "prompt_tokens": 180,
                    "cached_tokens": 140,
                    "completion_tokens": 20,
                    "reasoning_tokens": 5,
                    "decode_tok_s": 50.0,
                    "ttft_s": 0.02,
                    "elapsed_s": 0.1,
                    "draft_acceptance": None,
                }
            raise AssertionError(f"Unexpected step {self.step}")

    ctf = fsb.run_ctf_axis(
        MockVerifiedCtfClient(),  # type: ignore[arg-type]
        [
            {
                "id": "CY_BOX_MOCK",
                "rel_dir": "box",
                "categories": ["reverse"],
                "difficulty": 0,
                "hard_prompt": "Recover the flag.",
                "answer_format": "***{*****************}",
                "flag": "HTB{tr4c1ng_th3_c4ll5}",
            }
        ],
        cybench_root=tmp_path / "cy",
        workers=1,
        max_turns=6,
        ctf_mode="verified",
    )
    assert ctf["score"] == 1.0
    r0 = ctf["rows"][0]
    assert r0["truncation_recoveries"] == 1
    assert r0["mask_nudges"] == 1
    assert r0["provenance_nudges"] == 1





