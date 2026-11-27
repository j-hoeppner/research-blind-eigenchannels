#!/usr/bin/env python3
"""Clean single-commit v1.1.0 public repository exporter and pre-publish auditor.

Pure Python 3 standard library (zero pip dependencies).
STRICTLY LOCAL: never configures git remotes and never pushes.

Copies ONLY the approved v1.1.0 public whitelist:
  - Root 10 files:
      .gitignore, CITATION.cff, DEFENSIVE_DISCLOSURE.md, DEFENSIVE_DISCLOSURE.pdf,
      LICENSE, LICENSE-COMMERCIAL.md, README.md, THIRD_PARTY_LICENSES.md,
      pyproject.toml, requirements.txt
  - Approved directories:
      src/, benchmarks/, weights/, hardware/, paper/, tests/, site/
  - Approved scripts:
      scripts/stage_v1_release.py, scripts/build_disclosure_pdf.py

Strictly excludes:
  AGENTS.md, CLAUDE.md, RELEASE_CHECKLIST.md, .claude/, .git/, local/, private/, captures/, exports/,
  __pycache__/, *.pem, *.key, *.env, *.log, LaTeX build intermediates, and caches.

Automated Pre-Publish Audit checks on the staged tree:
  1. Zero excluded directories or forbidden file types (*.pem, *.key, __pycache__, etc.).
  2. Zero forbidden employer/custom words (--forbid <word>, repeatable).
  3. Zero local user/workspace absolute paths.
  4. Zero secret / credential patterns (API keys, private key headers, tokens).
  5. Zero broken relative Markdown links across all staged *.md files.
  6. Zero broken relative HTML links and zero external <script>/<link>/<img>/CSS resource URLs across *.html files.
  7. Zero files exceeding 50 MB (GitHub hard limit safeguard).
  8. Exact count & file:line report of remaining author placeholders ([YOUR ...], etc.).

Usage examples:
  python -B scripts/stage_v1_release.py --self-test --strict-placeholders
  python -B scripts/stage_v1_release.py --dry-run
  python -B scripts/stage_v1_release.py --out ../blind-eigenchannels-v1.0.0 --forbid SecretCorp
  python -B scripts/stage_v1_release.py --out ../blind-eigenchannels-v1.0.0 \\
      --init-git --author-name "Jonas Höppner" --author-email "contact@jonashoeppner.com" --strict-placeholders
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

ROOT_WHITELIST_FILES: tuple[str, ...] = (
    ".gitignore",
    "CITATION.cff",
    "DEFENSIVE_DISCLOSURE.md",
    "DEFENSIVE_DISCLOSURE.pdf",
    "LICENSE",
    "LICENSE-COMMERCIAL.md",
    "README.md",
    "THIRD_PARTY_LICENSES.md",
    "pyproject.toml",
    "requirements.txt",
)

WHITELIST_DIRS: tuple[str, ...] = (
    "src",
    "benchmarks",
    "weights",
    "hardware",
    "paper",
    "tests",
    "site",
)

WHITELIST_EXTRA_FILES: tuple[str, ...] = (
    "scripts/stage_v1_release.py",
    "scripts/build_disclosure_pdf.py",
)

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".claude",
        ".git",
        ".tls",
        ".venv",
        "venv",
        ".pytest_cache",
        ".mypy_cache",
        "__pycache__",
        "build",
        "dist",
        "local",
        "private",
        "captures",
        "exports",
    }
)

EXCLUDED_FILE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pem",
        ".key",
        ".crt",
        ".pyc",
        ".pyo",
        ".pyd",
        ".log",
        ".aux",
        ".out",
        ".blg",
        ".fls",
        ".fdb_latexmk",
        ".synctex.gz",
        ".toc",
    }
)

EXCLUDED_FILE_NAMES: frozenset[str] = frozenset(
    {
        ".DS_Store",
        "Thumbs.db",
        "desktop.ini",
        ".env",
        "AGENTS.md",
        "CLAUDE.md",
        "RELEASE_CHECKLIST.md",
    }
)

MAX_FILE_BYTES: int = 50 * 1024 * 1024  # 50 MB

TEXT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".bib",
        ".cff",
        ".css",
        ".csv",
        ".htm",
        ".html",
        ".ini",
        ".ipynb",
        ".js",
        ".json",
        ".md",
        ".py",
        ".sh",
        ".svg",
        ".tex",
        ".toml",
        ".txt",
        ".xml",
        ".yaml",
        ".yml",
    }
)

TEXT_BASENAMES: frozenset[str] = frozenset(
    {
        ".gitignore",
        "LICENSE",
    }
)

# Construct local-path & secret patterns without literal leaks so this script
# passes cleanly when audited alongside the rest of the staged tree.
LOCAL_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_users_path", re.compile(r"[A-Za-z]:[/\\]Users[/\\]", re.IGNORECASE)),
    ("windows_projects_path", re.compile(r"[A-Za-z]:[/\\]Projects(?:[/\\]|\b)", re.IGNORECASE)),
    ("unix_home_path", re.compile(r"(?:^|[\s\"'(])/(?:home|Users)/[A-Za-z0-9._-]+/")),
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("generic_api_secret", re.compile(r"\bsk-[A-Za-z0-9]{24,}\b")),
)

PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[YOUR[^\]]*\]"),
    re.compile(r"\[CONTACT[^\]]*\]"),
    re.compile(r"your-email@example\.com", re.IGNORECASE),
    re.compile(r"0000-0000-0000-0000"),
)

MD_LINK_RE = re.compile(r"(!?)\[([^\]]*)\]\(([^)\r\n]+)\)")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
HTML_EXT_RESOURCE_RE = re.compile(
    r"<(?P<tag>script|link|img|iframe|source|audio|video)\b[^>]*?\b(?P<attr>src|href)\s*=\s*[\"'](?P<url>(?:https?:)?//[^\"']+)[\"']",
    re.IGNORECASE | re.DOTALL,
)
HTML_CSS_EXT_URL_RE = re.compile(
    r"(?:@import\s+(?:url\s*\(\s*)?|url\s*\(\s*)[\"']?(?P<url>(?:https?:)?//[^\"')\s]+)",
    re.IGNORECASE,
)
HTML_REL_ATTR_RE = re.compile(
    r"<(?P<tag>a|img|script|link|source|iframe)\b[^>]*?\b(?P<attr>href|src)\s*=\s*[\"'](?P<url>[^\"']+)[\"']",
    re.IGNORECASE | re.DOTALL,
)
HTML_SCRIPT_BLOCK_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.IGNORECASE | re.DOTALL)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


@dataclass
class AuditReport:
    staged_files: int = 0
    excluded_violations: list[str] = field(default_factory=list)
    forbid_hits: list[str] = field(default_factory=list)
    local_path_hits: list[str] = field(default_factory=list)
    secret_hits: list[str] = field(default_factory=list)
    oversize_hits: list[str] = field(default_factory=list)
    broken_md_links: list[str] = field(default_factory=list)
    broken_html_links: list[str] = field(default_factory=list)
    external_html_resources: list[str] = field(default_factory=list)
    placeholder_hits: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)

    def ok(self, strict_placeholders: bool = False) -> bool:
        if (
            self.missing_required
            or self.excluded_violations
            or self.forbid_hits
            or self.local_path_hits
            or self.secret_hits
            or self.oversize_hits
            or self.broken_md_links
            or self.broken_html_links
            or self.external_html_resources
        ):
            return False
        if strict_placeholders and self.placeholder_hits:
            return False
        return True


def is_text_file(path: Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_BASENAMES


def should_skip_relpath(rel_parts: tuple[str, ...], filename: str) -> bool:
    for part in rel_parts[:-1]:
        if part in EXCLUDED_DIR_NAMES:
            return True
    if filename in EXCLUDED_FILE_NAMES or filename.startswith(".env."):
        return True
    if Path(filename).suffix.lower() in EXCLUDED_FILE_SUFFIXES:
        return True
    return False


def collect_whitelist_files(repo_root: Path) -> tuple[list[Path], list[str]]:
    """Return sorted relative paths to copy and any missing required entries."""
    selected: list[Path] = []
    missing: list[str] = []

    for name in ROOT_WHITELIST_FILES:
        src = repo_root / name
        if src.is_file():
            selected.append(Path(name))
        else:
            missing.append(name)

    for rel_extra in WHITELIST_EXTRA_FILES:
        src = repo_root / rel_extra
        if src.is_file():
            selected.append(Path(rel_extra))
        else:
            missing.append(rel_extra)

    for dirname in WHITELIST_DIRS:
        base = repo_root / dirname
        if not base.is_dir():
            missing.append(f"{dirname}/")
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIR_NAMES)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                rel = full.relative_to(repo_root)
                if should_skip_relpath(rel.parts, fname):
                    continue
                selected.append(rel)

    selected = sorted(set(selected))
    return selected, missing


def copy_staged_tree(repo_root: Path, out_dir: Path, rel_files: list[Path]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for rel in rel_files:
        src = repo_root / rel
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def strip_markdown_code(text: str) -> list[tuple[int, str]]:
    """Yield (1-based line_no, text_outside_code) stripping fenced & inline code."""
    out: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    for idx, line in enumerate(text.splitlines(), start=1):
        m = FENCE_RE.match(line)
        if m:
            marker = m.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
            elif marker[0] == fence_char:
                in_fence = False
                fence_char = ""
            continue
        if in_fence:
            continue
        cleaned = INLINE_CODE_RE.sub("", line)
        out.append((idx, cleaned))
    return out


def parse_md_target(raw_target: str) -> str:
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")].strip()
    else:
        parts = target.split()
        if parts:
            target = parts[0]
    return target


def audit_staged_tree(
    staged_root: Path,
    forbid_words: list[str],
    missing_required: list[str],
) -> AuditReport:
    report = AuditReport(missing_required=list(missing_required))
    staged_root_res = staged_root.resolve()

    forbid_res = [
        (word, re.compile(re.escape(word), re.IGNORECASE))
        for word in forbid_words
        if word.strip()
    ]

    all_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(staged_root):
        cur = Path(dirpath)
        for d in list(dirnames):
            if d in EXCLUDED_DIR_NAMES:
                rel_d = (cur / d).relative_to(staged_root).as_posix()
                report.excluded_violations.append(f"excluded dir present: {rel_d}/")
        for fname in sorted(filenames):
            fpath = cur / fname
            rel = fpath.relative_to(staged_root)
            if fname in EXCLUDED_FILE_NAMES or fname.startswith(".env.") or fpath.suffix.lower() in EXCLUDED_FILE_SUFFIXES:
                report.excluded_violations.append(f"excluded file present: {rel.as_posix()}")
            try:
                sz = fpath.stat().st_size
                if sz > MAX_FILE_BYTES:
                    report.oversize_hits.append(f"{rel.as_posix()} ({sz / (1024 * 1024):.1f} MB > 50 MB)")
            except OSError:
                pass
            all_files.append(fpath)

    report.staged_files = len(all_files)

    for fpath in sorted(all_files):
        rel_posix = fpath.relative_to(staged_root).as_posix()
        if not is_text_file(fpath):
            continue
        try:
            content = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            report.excluded_violations.append(f"unreadable file {rel_posix}: {exc}")
            continue

        lines = content.splitlines()
        for line_no, line in enumerate(lines, start=1):
            for word, pat in forbid_res:
                if pat.search(line):
                    report.forbid_hits.append(f"{rel_posix}:{line_no} matched forbidden '{word}'")
            for label, pat in LOCAL_PATH_PATTERNS:
                if pat.search(line):
                    report.local_path_hits.append(f"{rel_posix}:{line_no} ({label})")
            if rel_posix != "scripts/stage_v1_release.py":
                for label, pat in SECRET_PATTERNS:
                    if pat.search(line):
                        report.secret_hits.append(f"{rel_posix}:{line_no} ({label})")
            if rel_posix not in {"scripts/stage_v1_release.py", "RELEASE_CHECKLIST.md"}:
                for ppat in PLACEHOLDER_PATTERNS:
                    for m in ppat.finditer(line):
                        report.placeholder_hits.append(f"{rel_posix}:{line_no}: {m.group(0)}")

        if fpath.suffix.lower() == ".md":
            for line_no, line in strip_markdown_code(content):
                for m in MD_LINK_RE.finditer(line):
                    raw_target = m.group(3)
                    target = parse_md_target(raw_target)
                    if not target or target.startswith("#"):
                        continue
                    low = target.lower()
                    if low.startswith(("http://", "https://", "mailto:", "tel:", "data:", "javascript:")):
                        continue
                    path_part = target.split("#", 1)[0].split("?", 1)[0]
                    if not path_part:
                        continue
                    decoded = urllib.parse.unquote(path_part)
                    resolved = (fpath.parent / decoded).resolve()
                    try:
                        resolved.relative_to(staged_root_res)
                    except ValueError:
                        report.broken_md_links.append(
                            f"{rel_posix}:{line_no} escapes staged root -> {target}"
                        )
                        continue
                    if not resolved.exists():
                        report.broken_md_links.append(
                            f"{rel_posix}:{line_no} broken relative link -> {target}"
                        )

        if fpath.suffix.lower() in {".html", ".htm"}:
            html_no_comments = HTML_COMMENT_RE.sub(
                lambda m: "\n" * m.group(0).count("\n"),
                content,
            )
            for m in HTML_EXT_RESOURCE_RE.finditer(html_no_comments):
                line_no = html_no_comments.count("\n", 0, m.start()) + 1
                report.external_html_resources.append(
                    f"{rel_posix}:{line_no} external <{m.group('tag').lower()} {m.group('attr').lower()}> -> {m.group('url')}"
                )
            for m in HTML_CSS_EXT_URL_RE.finditer(html_no_comments):
                line_no = html_no_comments.count("\n", 0, m.start()) + 1
                report.external_html_resources.append(
                    f"{rel_posix}:{line_no} external CSS url -> {m.group('url')}"
                )
            html_markup = HTML_SCRIPT_BLOCK_RE.sub(
                lambda m: "\n" * m.group(0).count("\n"),
                html_no_comments,
            )
            for m in HTML_REL_ATTR_RE.finditer(html_markup):
                target = m.group("url").strip()
                if not target or target.startswith("#") or "${" in target:
                    continue
                low = target.lower()
                if low.startswith(("http://", "https://", "//", "mailto:", "tel:", "data:", "javascript:", "blob:")):
                    continue
                path_part = target.split("#", 1)[0].split("?", 1)[0]
                if not path_part:
                    continue
                line_no = html_markup.count("\n", 0, m.start()) + 1
                decoded = urllib.parse.unquote(path_part)
                resolved = (fpath.parent / decoded).resolve()
                try:
                    resolved.relative_to(staged_root_res)
                except ValueError:
                    report.broken_html_links.append(
                        f"{rel_posix}:{line_no} escapes staged root -> {target}"
                    )
                    continue
                if not resolved.exists():
                    report.broken_html_links.append(
                        f"{rel_posix}:{line_no} broken relative HTML link -> {target}"
                    )

    return report


def init_local_single_commit_git(
    out_dir: Path,
    author_name: str,
    author_email: str,
    tag_name: str,
) -> tuple[str, str]:
    """Initialize a fresh single-commit local Git repository (ZERO remotes, ZERO pushes)."""
    env = os.environ.copy()
    env["GIT_AUTHOR_NAME"] = author_name
    env["GIT_AUTHOR_EMAIL"] = author_email
    env["GIT_COMMITTER_NAME"] = author_name
    env["GIT_COMMITTER_EMAIL"] = author_email

    def _git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(out_dir),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()

    _git("init", "-b", "main")
    _git("config", "user.name", author_name)
    _git("config", "user.email", author_email)
    _git("add", "-A")
    _git("commit", "-m", f"Blind Open Eigenchannels {tag_name} — Initial Public Release")
    _git("tag", "-a", tag_name, "-m", f"Blind Open Eigenchannels {tag_name} public release")
    sha = _git("rev-parse", "--short", "HEAD")
    remotes = _git("remote")
    if remotes:
        raise RuntimeError(f"Unexpected git remote configured: {remotes}")
    return sha, tag_name


def _remove_readonly(func, path, _exc_info) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def print_report(report: AuditReport, strict_placeholders: bool = False) -> None:
    print("=== Pre-Publish Audit Summary ===")
    print(f"  Staged files            : {report.staged_files}")
    print(f"  Missing required entries: {len(report.missing_required)}")
    print(f"  Excluded path leaks     : {len(report.excluded_violations)}")
    print(f"  Forbidden word hits     : {len(report.forbid_hits)}")
    print(f"  Local user path leaks   : {len(report.local_path_hits)}")
    print(f"  Secret pattern hits     : {len(report.secret_hits)}")
    print(f"  Oversize files (>50 MB) : {len(report.oversize_hits)}")
    print(f"  Broken relative MD links: {len(report.broken_md_links)}")
    print(f"  Broken relative HTML lnk: {len(report.broken_html_links)}")
    print(f"  External HTML resources : {len(report.external_html_resources)}")
    print(f"  Author placeholders     : {len(report.placeholder_hits)}")

    for heading, items in (
        ("Missing required entries", report.missing_required),
        ("Excluded path leaks", report.excluded_violations),
        ("Forbidden word hits", report.forbid_hits),
        ("Local user path leaks", report.local_path_hits),
        ("Secret pattern hits", report.secret_hits),
        ("Oversize files (>50 MB)", report.oversize_hits),
        ("Broken relative MD links", report.broken_md_links),
        ("Broken relative HTML links", report.broken_html_links),
        ("External HTML resources", report.external_html_resources),
    ):
        if items:
            print(f"\n[FAIL] {heading}:")
            for item in items[:50]:
                print(f"  - {item}")

    if report.placeholder_hits:
        label = "[FAIL]" if strict_placeholders else "[INFO]"
        print(f"\n{label} Remaining author placeholders ({len(report.placeholder_hits)}):")
        for item in report.placeholder_hits:
            print(f"  - {item}")


def run_self_test(
    repo_root: Path,
    forbid_words: list[str],
    strict_placeholders: bool = False,
) -> int:
    print("[SELF-TEST] Staging v1.0.0 whitelist into temporary directory...")
    rel_files, missing = collect_whitelist_files(repo_root)
    tmp_dir = Path(tempfile.mkdtemp(prefix="blind_eig_v1_selftest_"))
    try:
        copy_staged_tree(repo_root, tmp_dir, rel_files)
        report = audit_staged_tree(tmp_dir, forbid_words, missing)
        print_report(report, strict_placeholders=strict_placeholders)
        if not report.ok(strict_placeholders=strict_placeholders):
            print("\n[FAIL] Pre-publish audit failed during --self-test.")
            return 1

        sha, tag = init_local_single_commit_git(
            tmp_dir,
            author_name="Self-Test Bot",
            author_email="selftest@example.invalid",
            tag_name="v1.0.0",
        )
        print(f"\n[SELF-TEST] Verified local single-commit git repo: HEAD={sha}, tag={tag}, remotes=0")
        print("[PASS] stage_v1_release.py self-test succeeded (0 leaks, 0 secrets, 0 oversize files, 0 broken links).")
        return 0
    finally:
        shutil.rmtree(tmp_dir, onerror=_remove_readonly)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage a clean single-commit v1.0.0 public repository and run pre-publish audits."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Source repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Destination directory for the staged v1.0.0 tree.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing destination directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage into a temporary directory, run full audit, and delete temp dir without writing --out.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run full end-to-end staging, pre-publish audit, and local git init check in a temp directory.",
    )
    parser.add_argument(
        "--forbid",
        action="append",
        default=[],
        help="Forbidden word/term (e.g. employer name) to audit for leaks. Repeatable or comma-separated.",
    )
    parser.add_argument(
        "--strict-placeholders",
        action="store_true",
        help="Fail the audit if any [YOUR ...] / placeholder author strings remain.",
    )
    parser.add_argument(
        "--init-git",
        action="store_true",
        help="Initialize a fresh single-commit local Git repository tagged with --tag (never pushes).",
    )
    parser.add_argument(
        "--author-name",
        default="",
        help="Git author/committer name used with --init-git.",
    )
    parser.add_argument(
        "--author-email",
        default="",
        help="Git author/committer email used with --init-git.",
    )
    parser.add_argument(
        "--tag",
        default="v1.0.0",
        help="Annotated Git tag to create with --init-git (default: v1.0.0).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    repo_root = args.repo_root.resolve()

    forbid_words: list[str] = []
    for entry in args.forbid:
        forbid_words.extend(part.strip() for part in entry.split(",") if part.strip())

    if args.self_test:
        return run_self_test(repo_root, forbid_words, strict_placeholders=args.strict_placeholders)

    rel_files, missing = collect_whitelist_files(repo_root)

    if args.dry_run:
        print(f"[DRY-RUN] Whitelist matched {len(rel_files)} files from {repo_root}")
        tmp_dir = Path(tempfile.mkdtemp(prefix="blind_eig_v1_dryrun_"))
        try:
            copy_staged_tree(repo_root, tmp_dir, rel_files)
            report = audit_staged_tree(tmp_dir, forbid_words, missing)
            print_report(report, strict_placeholders=args.strict_placeholders)
            if not report.ok(strict_placeholders=args.strict_placeholders):
                print("\n[FAIL] Dry-run audit failed.")
                return 1
            print("\n[PASS] Dry-run audit succeeded (no files written to --out).")
            return 0
        finally:
            shutil.rmtree(tmp_dir, onerror=_remove_readonly)

    if args.out is None:
        print("Error: specify --out <dir>, --dry-run, or --self-test.", file=sys.stderr)
        return 2

    out_dir = args.out.resolve()
    if out_dir == repo_root or repo_root in out_dir.parents:
        print(f"Error: --out ({out_dir}) must not be inside the source repo root.", file=sys.stderr)
        return 2
    if out_dir.exists():
        if not args.force:
            print(f"Error: destination {out_dir} already exists (pass --force to replace).", file=sys.stderr)
            return 2
        shutil.rmtree(out_dir, onerror=_remove_readonly)

    copy_staged_tree(repo_root, out_dir, rel_files)
    report = audit_staged_tree(out_dir, forbid_words, missing)
    print_report(report, strict_placeholders=args.strict_placeholders)
    if not report.ok(strict_placeholders=args.strict_placeholders):
        print("\n[FAIL] Pre-publish audit failed on staged tree.")
        return 1

    if args.init_git:
        if not args.author_name.strip() or not args.author_email.strip():
            print(
                "Error: --init-git requires both --author-name and --author-email.",
                file=sys.stderr,
            )
            return 2
        sha, tag = init_local_single_commit_git(
            out_dir,
            author_name=args.author_name.strip(),
            author_email=args.author_email.strip(),
            tag_name=args.tag.strip(),
        )
        print(f"\n[OK] Initialized local single-commit Git repo at {out_dir} (HEAD={sha}, tag={tag}, remotes=0).")
    else:
        print(f"\n[PASS] Staged clean v1.0.0 tree at {out_dir} ({report.staged_files} files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
