#!/usr/bin/env bash
# Cached candidate readers, their size and quantization config.
cd ~/.cache/huggingface/hub
for d in models--*; do
  case "$d" in *[Oo]lmo*|*granite*|*Falcon*|*14B*|*phi*|*Mistral*) ;; *) continue;; esac
  s=$(du -sh "$d" | cut -f1)
  q=$(grep -ho '"quant_method": *"[a-z0-9_]*"' "$d"/snapshots/*/config.json 2>/dev/null | head -1)
  echo "$d  $s  $q"
done
