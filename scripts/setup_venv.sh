#!/usr/bin/env bash
# Python environment for macOS / Linux: .venv, PyTorch, packages, environment check.
# The Windows version is scripts/setup_venv.ps1. Run from anywhere:  bash scripts/setup_venv.sh
# macOS first needs:  brew install python@3.12 libomp   (libomp is required by LightGBM)
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3.12}"
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "Python 3.12 not found ($PY). macOS: brew install python@3.12" >&2
    exit 1
fi
if [ "$(uname)" = "Darwin" ] && command -v brew >/dev/null 2>&1 \
        && [ ! -e "$(brew --prefix)/opt/libomp/lib/libomp.dylib" ]; then
    echo "LightGBM needs OpenMP on macOS: brew install libomp" >&2
    exit 1
fi

[ -x .venv/bin/python ] || "$PY" -m venv .venv
V=.venv/bin/python

echo ">> pip"
"$V" -m pip install --upgrade pip
if [ "$(uname)" = "Darwin" ]; then
    echo ">> PyTorch (macOS wheel, Apple GPU through MPS)"
    "$V" -m pip install torch
else
    echo ">> PyTorch (CUDA 12.8 build)"
    "$V" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
fi
echo ">> project packages"
"$V" -m pip install -r requirements.txt
"$V" -m pip install -e .

echo ">> environment check"
"$V" scripts/check_env.py
