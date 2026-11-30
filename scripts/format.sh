#!/bin/bash
# Auto-format Python code with black
set -e
cd "$(dirname "$0")/.."
uv run black backend main.py
