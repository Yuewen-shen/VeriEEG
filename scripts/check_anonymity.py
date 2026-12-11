from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

LOCAL_NAMES: tuple[str, ...] = ()

PATTERNS = {
    "absolute path": re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][A-Za-z0-9_.]"),
    "home or system dir": re.compile(r"(?<![:\w/])/(?:home|Users|mnt|media|srv|opt)/\w"),
    "unc share": re.compile(r"(?<!\\)\\\\[A-Za-z0-9]"),
    "e-mail": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "api key": re.compile(r"\bsk-[A-Za-z0-9]{16}|\bghp_[A-Za-z0-9]{16}|\bAKIA[A-Z0-9]{12}"),
    "private host": re.compile(
        r"\b(?:localhost:\d|127\.0\.0\.1|192\.168\.\d|10\.\d+\.\d+\.\d)"),
}

ALLOWED_CONTEXT = re.compile(
    r"someone|/path/to/|example\.org|<path>|<home>|<work>|<repo>|<cwd>|<data:"
    r"|Some Folder|Some Share|My Project|server[\\/]share")

CACHE_DIRS = ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache")
SKIP_SUFFIX = {".pyc", ".pyo", ".edf", ".npy", ".pt", ".pdf", ".png"}


def clean(root: Path) -> int:
    n = 0
    for name in CACHE_DIRS:
        for d in root.rglob(name):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
                n += 1
    return n


def _readable(text: str, path: Path) -> str:
    if path.suffix != ".json":
        return text
    try:
        return json.dumps(json.loads(text)).encode().decode("unicode_escape")
    except Exception:
        return text.replace("\\\\", "\\")


def audit(root: Path) -> list[tuple[str, Path, str]]:
    patterns = dict(PATTERNS)
    for name in LOCAL_NAMES:
        patterns[f"local name {name!r}"] = re.compile(rf"\b{re.escape(name)}\b")

    findings = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix in SKIP_SUFFIX:
            continue
        if any(part in CACHE_DIRS for part in p.parts):
            continue
        try:
            text = _readable(p.read_text(encoding="utf-8", errors="replace"), p)
        except Exception:
            continue
        for label, rx in patterns.items():
            for m in rx.finditer(text):
                ctx = text[max(0, m.start() - 70):m.end() + 70].replace("\n", " ").strip()
                if ALLOWED_CONTEXT.search(ctx):
                    continue
                findings.append((label, p.relative_to(root), ctx))
                break
    return findings


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Audit a tree for content that identifies its authors.")
    ap.add_argument("--path", default=str(ROOT), help="tree to audit; default the repository")
    ap.add_argument("--clean", action="store_true",
                    help="delete build caches before auditing")
    args = ap.parse_args()
    root = Path(args.path).resolve()

    if args.clean:
        print(f"removed {clean(root)} build cache director(ies)")

    stale = [d for name in CACHE_DIRS for d in root.rglob(name) if d.is_dir()]
    if stale:
        print(f"WARNING: {len(stale)} build cache director(ies) present. Compiled bytecode "
              f"records the absolute path of the source it came from, so these must not be "
              f"packaged. Re-run with --clean.")

    findings = audit(root)
    print(f"\naudited {root.name}/")
    if not findings:
        print("clean: no absolute path, home directory, e-mail, key or private host found.")
    for label, rel, ctx in findings:
        print(f"\n  [{label}] {rel}\n      ...{ctx}...")

    if findings or stale:
        print(f"\n{len(findings)} finding(s), {len(stale)} cache director(ies). "
              f"Resolve before packaging.")
        sys.exit(1)
    print("\nsafe to package.")


if __name__ == "__main__":
    main()
