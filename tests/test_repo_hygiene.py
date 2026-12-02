"""Generic repository hygiene, portable-path, and license/notice checks."""

from __future__ import annotations

import pathlib
import re
import subprocess


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_required_notices_and_no_hardcoded_user_homes_or_private_domains() -> None:
    assert (REPO_ROOT / "LICENSE").is_file()
    assert (REPO_ROOT / "THIRD_PARTY_NOTICES.md").is_file()
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "TensorFold contributors" in notices
    assert "MiaAI-Lab" in notices

    generic_patterns = (
        ("hardcoded_user_home", re.compile(r"/(?:home|Users)/(?!ubuntu\b|user\b)[A-Za-z0-9_.-]+")),
        ("private_home_arpa", re.compile(r"\.home" + r"\.arpa\b", re.IGNORECASE)),
        ("ai_attribution_trailer", re.compile(r"^Co-Authored-" + r"By:", re.IGNORECASE | re.MULTILINE)),
    )

    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
    )
    rel_paths = [p for p in proc.stdout.decode("utf-8", errors="surrogateescape").split("\0") if p]
    violations: list[str] = []

    for rel in sorted(rel_paths):
        p = REPO_ROOT / rel
        if not p.is_file() or rel == "tests/test_repo_hygiene.py":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, rx in generic_patterns:
            m = rx.search(text)
            if m is not None:
                line_no = text[: m.start()].count("\n") + 1
                violations.append(f"{rel}:{line_no} matched {label}")

    assert violations == [], "Repository hygiene check failed:\n" + "\n".join(violations)


def test_git_commits_use_github_noreply_identity_when_present() -> None:
    rev = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if rev.returncode != 0:
        return  # No commits created yet

    log_out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "log", "--all", "--format=%ae|%ce"],
        text=True,
    ).splitlines()
    for line in log_out:
        ae, ce = line.strip().split("|", 1)
        assert ae.endswith("@users.noreply.github.com"), f"Unexpected author email: {ae}"
        assert ce.endswith("@users.noreply.github.com"), f"Unexpected committer email: {ce}"
