#!/usr/bin/env bash
# Remove common packages that break `from google import genai`, then reinstall project deps.
# Run from repo root: bash scripts/fix_genai_environment.sh

set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -d .venv ]]; then
  echo "No .venv found. Create one first: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

PY=.venv/bin/python
PIP=.venv/bin/pip

echo "Removing conflicting / legacy Google packages (safe if not installed)..."
"$PIP" uninstall -y google google-generativeai google-ai-generativelanguage 2>/dev/null || true

echo "Reinstalling requirements..."
"$PIP" install -r requirements.txt

echo "Verifying import..."
"$PY" scripts/verify_genai_import.py
