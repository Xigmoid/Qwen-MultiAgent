#!/usr/bin/env bash
# Run the resumable VisualCoding trajectory-synthesis pipeline.
#
#   bash applications/visual_coding_synthesis/run_annotation.sh
#   bash applications/visual_coding_synthesis/run_annotation.sh --source example_tasks --limit 1
#   ANNOTATION_WORKERS=4 ANNOTATION_TIMEOUT=1800 bash applications/visual_coding_synthesis/run_annotation.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# Activate your own environment before running if needed, e.g.:
#   source /opt/anaconda3/etc/profile.d/conda.sh && conda activate qwen_agent
# export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
# unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

exec python applications/visual_coding_synthesis/annotate_tasks.py \
  --workers "${ANNOTATION_WORKERS:-1}" \
  --timeout-seconds "${ANNOTATION_TIMEOUT:-1200}" \
  "$@"
