#!/usr/bin/env bash
# One-time setup: creates .venv and installs the dependencies.
# The model weights (~80 MB) and text encoder (~250 MB) download automatically on first run.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python detect_movement.py --help > /dev/null && echo "Setup OK. Next: source .venv/bin/activate && python detect_movement.py --source samples/bradley_aerial.webm"
