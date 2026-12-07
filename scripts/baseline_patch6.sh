#!/usr/bin/env bash
# PropRAG: the 7B extractor sometimes emits a JSON number as an entity (e.g. a year); compute_mdhash_id then
# fails on str + int. Cast to str.
set -e
M=~/baselines/PropRAG/src/proprag/utils/misc_utils.py
[ -f $M.orig6 ] || cp $M $M.orig6
grep -q "prefix + str(content)" $M || sed -i 's/^    return prefix + content$/    return prefix + str(content)  # PATCHED_STR/' $M
grep -n "PATCHED_STR" $M
