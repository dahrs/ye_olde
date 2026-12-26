#!/usr/bin/env bash
# Aligns every data/raw/*Perseus_Digital_Library folder in alphabetical order, skipping those whose
# .bitext.jsonl pairs are all in data/processed already. Safe to stop and restart: align_corpus.py
# resumes a half-done folder from its own saved progress. The model is set here rather than left to
# .env's LITELLM_MODEL, which may point at a pay-per-token API instead of the Claude subscription.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p logs
MODEL="claude_code_cli/claude-opus-5-5"
DRIVER_LOG="logs/perseus_batch.log"

log() { echo "$(date '+%F %T') $*" >> "$DRIVER_LOG"; }

log "BATCH START"

# A run of failures means something shared is broken (CLI version, login, network), not the texts.
MAX_CONSECUTIVE_FAILURES=3
failures=0

while IFS= read -r folder; do
    name=$(basename "$folder")
    out_dir="data/processed/$name"
    n_files=$(find "$folder" -maxdepth 1 -type f | wc -l)
    if [ "$n_files" -lt 2 ]; then
        log "SKIP $name (only $n_files file, nothing to align)"
        continue
    fi
    expected_pairs=$(( n_files * (n_files - 1) / 2 ))
    existing_jsonl=0
    if [ -d "$out_dir" ]; then
        existing_jsonl=$(find "$out_dir" -maxdepth 1 -iname "*.bitext.jsonl" | wc -l)
    fi
    if [ "$existing_jsonl" -ge "$expected_pairs" ]; then
        continue
    fi
    log "START $name ($existing_jsonl/$expected_pairs pairs done)"
    .venv/bin/python scripts/align_corpus.py "$folder" --mode llm_judge --model "$MODEL" >> "$DRIVER_LOG" 2>&1
    status=$?
    log "END $name status=$status"
    if [ "$status" -eq 0 ]; then
        failures=0
        continue
    fi
    failures=$((failures + 1))
    if [ "$failures" -ge "$MAX_CONSECUTIVE_FAILURES" ]; then
        log "BATCH STOPPED after $failures consecutive failures: $(grep -E '^[A-Za-z_.]+(Error|Exception)' logs/ye_olde.log | tail -n 1 | cut -c1-300)"
        exit 1
    fi
done < <(find data/raw -maxdepth 1 -type d -iname "*Perseus_Digital_Library" | sort)

log "BATCH COMPLETE"
