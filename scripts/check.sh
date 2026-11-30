#!/bin/bash
# Run all quality checks: formatting (no changes) and tests
set -e
cd "$(dirname "$0")/.."
echo "==> black --check"
uv run black --check backend main.py
echo "==> pytest"
uv run pytest
echo "All checks passed."
