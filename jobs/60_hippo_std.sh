#!/usr/bin/env bash
# HippoRAG 2 on its standard sets (reproduction sanity check only; these overlap our training splits).
cd "$(dirname "$0")/.."
HDS="2wikimultihopqa musique hotpotqa" bash jobs/38_hipporag.sh
