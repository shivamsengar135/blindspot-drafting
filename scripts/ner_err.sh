#!/usr/bin/env bash
# Show why HippoRAG NER failed on some chunks.
cd "$(dirname "$0")/.."
grep -iE "ner.*(error|fail|exception)|maximum context|max_tokens|BadRequest|JSONDecode|Timeout" runs/hipporag_ours_musique.log | sort | uniq -c | sort -rn | head -n 15
grep -iE "error|maximum context" runs/hipporag_server_ours_musique.log | sort | uniq -c | sort -rn | head -n 8
grep -nE "max_model_len|max-model-len|max_new_tokens|max_tokens" scripts/run_hipporag*.sh jobs/38_hipporag.sh 2>/dev/null | head
ls ~/.cache/huggingface/hub | grep -iE "qwen2.5-14|olmo"
