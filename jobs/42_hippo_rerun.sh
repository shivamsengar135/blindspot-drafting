#!/usr/bin/env bash
# Rerun HippoRAG 2 now that main.py saves predictions (ours_2wiki's QA calls are cached) and the
# half-built indexes from the crashed runs are rebuilt with --force_index_from_scratch (OpenIE reused).
cd "$(dirname "$0")/.."
rm -f runs/hipporag_ours_2wiki.done
HDS="ours_2wiki ours_musique ours_hotpotqa" bash jobs/38_hipporag.sh
