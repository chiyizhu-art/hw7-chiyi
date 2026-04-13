#!/usr/bin/env python3
"""
Verify the environment can import the official Google Gen AI SDK.

Run from repo root (with venv activated):
  python scripts/verify_genai_import.py

Diagnoses the common ImportError: cannot import name 'genai' from 'google'
(caused by the wrong PyPI package named `google`, or a broken PYTHONPATH).
"""

from __future__ import annotations

import importlib.util
import sys


def main() -> int:
    print("Python:", sys.executable)
    print()

    # Wrong PyPI package `google` installs google/__init__.py and blocks the namespace layout.
    spec_google = importlib.util.find_spec("google")
    if spec_google is None:
        print("ERROR: No 'google' package found on sys.path.", file=sys.stderr)
        return 1
    print("'google' loader:", spec_google.loader)
    print("'google' origin:", getattr(spec_google, "origin", None))
    print("'google' submodule_search_locations:", getattr(spec_google, "submodule_search_locations", None))

    spec_genai = importlib.util.find_spec("google.genai")
    if spec_genai is None:
        print()
        print(
            "ERROR: google.genai is not importable. Usually this means:",
            file=sys.stderr,
        )
        print(
            "  - PyPI package 'google' is installed (pip uninstall google)",
            file=sys.stderr,
        )
        print(
            "  - Or PYTHONPATH points at a folder named 'google' that shadows site-packages",
            file=sys.stderr,
        )
        return 1
    print("'google.genai' origin:", spec_genai.origin)

    try:
        from google import genai  # noqa: PLC0415 — test the exact import users need
    except ImportError as e:
        print()
        print("ERROR: from google import genai failed:", e, file=sys.stderr)
        return 1

    print()
    print("GenAI import OK")
    print("google.genai module:", genai.__name__, "from", getattr(genai, "__file__", "?"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
