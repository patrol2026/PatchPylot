#!/usr/bin/env python3
"""Unified HumanEvalPack runner with language selection."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--language", choices=("python", "java", "javascript", "js"), default="python")
    args, remaining = parser.parse_known_args()
    runner_name = {
        "java": "run_humaneval_java.py",
        "javascript": "run_humaneval_javascript.py",
        "js": "run_humaneval_javascript.py",
    }.get(args.language, "run_humaneval_py.py")
    runner = ROOT / "scripts" / runner_name
    completed = subprocess.run([sys.executable, str(runner), *remaining])
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
