#!/bin/sh
# Sets up the Python environment the first time, then starts the app.
set -e
cd "$(dirname "$0")"

if ! command -v ffmpeg >/dev/null; then
  echo "ffmpeg is not installed. On a Mac: brew install ffmpeg. Elsewhere: https://ffmpeg.org"
  exit 1
fi

if [ ! -f .venv/.installed ]; then
  echo "First run: installing the Python packages. This takes a few minutes."
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt
  touch .venv/.installed
fi

exec .venv/bin/python app.py
