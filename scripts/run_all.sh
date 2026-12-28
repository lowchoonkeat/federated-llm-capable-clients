#!/bin/sh
# Main experiment, sequential and resumable.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
$PY run.py --datasets d1 --seeds 0-9 --llm qwen3 >> results/logs/d1_qwen3.log 2>&1 || exit 1
echo D1_DONE
$PY run.py --datasets d2 --seeds 0-9 --llm qwen3 >> results/logs/d2_qwen3.log 2>&1 || exit 2
echo D2_DONE
$PY run.py --datasets d1 --seeds 0-9 --llm qwen25 --methods LLM0,ZSD-FedAvg,A-Fed,B-Auto,AB,SUP >> results/logs/d1_qwen25.log 2>&1 || exit 3
echo ALL_DONE
