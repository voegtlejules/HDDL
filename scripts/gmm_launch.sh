#!/usr/bin/env bash
# Launch a training run in the background on a GMM server.
# Survives SSH disconnection (nohup). Logs go to outputs/logs/<date>_<device>.log
#
# Usage (from the repo root, on the server):
#   bash scripts/gmm_launch.sh <gpu_id|cpu> [train_classifier.py args...]
#   bash scripts/gmm_launch.sh cpu --threads 32            # ResNet-18, 100% CIFAR-10, seed 0, CPU
#   bash scripts/gmm_launch.sh 0 --fraction 0.2 --seed 1   # on GPU 0 (servers that have one)
#
# Python interpreter: $PYTHON if set, else .venv/bin/python, else ~/venv/bin/python.
set -euo pipefail
cd "$(dirname "$0")/.."

DEV="${1:?usage: gmm_launch.sh <gpu_id|cpu> [args...]}"; shift
mkdir -p outputs/logs
LOG="outputs/logs/$(date +%Y%m%d_%H%M%S)_${DEV}.log"

if [ -z "${PYTHON:-}" ]; then
    if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON="$HOME/venv/bin/python"; fi
fi

if [ "$DEV" = "cpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
else
    export CUDA_VISIBLE_DEVICES="$DEV"
fi

nohup "$PYTHON" -u scripts/train_classifier.py "$@" > "$LOG" 2>&1 &
echo "PID $! on $DEV -> $LOG"
echo "follow with: tail -f $LOG"
