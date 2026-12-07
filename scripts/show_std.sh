#!/usr/bin/env bash
cd "$(dirname "$0")/.."
for DS in std_2wiki std_musique std_hotpotqa; do
  echo "== $DS"; grep -E 'answer recall' runs/std_${DS}.log; grep -A4 '^method ' runs/std_${DS}.log
done
echo "== proprag log (2wiki)"; tr '\r' '\n' < runs/proprag_2wikimultihopqa.log | grep -v '^\s*$' | tail -25
echo "== server"; tail -5 runs/proprag_server_2wikimultihopqa.log
