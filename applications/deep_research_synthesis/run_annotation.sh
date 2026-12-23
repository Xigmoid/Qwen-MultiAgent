#!/usr/bin/env bash
# Run the resumable DeepResearch annotation pipeline.
#
#   bash applications/deep_research_synthesis/run_annotation.sh
#   bash applications/deep_research_synthesis/run_annotation.sh --source fractal_questions --limit 5
#   ANNOTATION_WORKERS=8 ANNOTATION_TIMEOUT=1800 bash applications/deep_research_synthesis/run_annotation.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# Activate your own environment before running if needed, e.g.:
#   source /opt/anaconda3/etc/profile.d/conda.sh && conda activate qwen_agent
# export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
# unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

exec python applications/deep_research_synthesis/annotate_questions.py \
  --source "${ANNOTATION_SOURCE:-deep_research_9k_train_questions}" \
  --workers "${ANNOTATION_WORKERS:-3}" \
  --timeout-seconds "${ANNOTATION_TIMEOUT:-900}" \
  --save-trace \
  --max-llm-calls "${ANNOTATION_MAX_LLM_CALLS:-30}" \
  "$@"
