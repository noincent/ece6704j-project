#!/usr/bin/env bash
set -euo pipefail

python -m distributed_rag.cli serve-retriever \
  --host 0.0.0.0 \
  --port 8001 \
  --corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
  --index-dir artifacts/index &
RETR_PID=$!

python -m distributed_rag.cli serve-generator \
  --host 0.0.0.0 \
  --port 8002 &
GEN_PID=$!

trap "kill $RETR_PID $GEN_PID" EXIT
wait
