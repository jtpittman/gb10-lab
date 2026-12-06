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


def test_docs_charts_and_readme_stay_in_sync() -> None:
    import xml.etree.ElementTree as ET

    svg_text = (REPO_ROOT / "docs" / "pareto-frontier.svg").read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    ns = {"svg": "http://www.w3.org/2000/svg"}
    circles = [
        (float(c.attrib["cx"]), float(c.attrib["cy"]))
        for c in root.findall("./svg:circle", ns)
    ]

    html_text = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    # Parse (tph, comp) pairs from RUNS in docs/index.html and verify SVG coordinates + README table presence
    tph_vals = [float(m) for m in re.findall(r"\btph:\s*([0-9.]+)", html_text)]
    comp_vals = [float(m) for m in re.findall(r"\bcomp:\s*([0-9.]+)", html_text)]
    assert len(tph_vals) == len(comp_vals) == len(circles) and len(circles) >= 20

    for tph, comp in zip(tph_vals, comp_vals):
        exp_x = 64.0 + ((tph - 36.0) / 78.0) * 764.0
        exp_y = 66.0 + ((72.0 - comp) / 42.0) * 354.0
        assert any(abs(cx - exp_x) < 0.25 and abs(cy - exp_y) < 0.25 for cx, cy in circles), (
            f"Missing SVG circle for (tph={tph}, comp={comp}) expected near ({exp_x:.1f}, {exp_y:.1f})"
        )
        assert f"| {comp:.1f}% |" in readme_text, f"Missing {comp:.1f}% in README table"
        assert f"| {tph:.1f} |" in readme_text, f"Missing {tph:.1f} tasks/hr in README table"


def test_1x_and_2x_docs_share_common_assets_and_nav() -> None:
    docs = REPO_ROOT / "docs"
    assert (docs / "pareto-common.css").is_file()
    assert (docs / "pareto-chart.js").is_file()
    for page in ("index.html", "2x-gb10.html", "ttc-harness.html"):
        text = (docs / page).read_text(encoding="utf-8")
        assert 'href="pareto-common.css"' in text
        assert 'href="index.html"' in text
        assert 'href="2x-gb10.html"' in text
        assert 'href="ttc-harness.html"' in text
        if page != "ttc-harness.html":
            assert 'src="pareto-chart.js"' in text
            assert "window.initParetoPage(" in text
