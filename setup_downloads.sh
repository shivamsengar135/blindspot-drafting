#!/usr/bin/env bash
# One-time download of everything later phases need. Idempotent: finished items are skipped and
# partial Hugging Face files (*.incomplete) resume, so it can be paused (killed) and re-run anytime.
# Run inside WSL:  bash setup_downloads.sh [minutes_budget]     (default: no limit)
set -uo pipefail
if [ -n "${1:-}" ] && [ -z "${_BUDGETED:-}" ]; then   # re-exec self under a hard time budget
  echo "budget: $1 min (pauses at $(date -d "+$1 min" +%T))"
  _BUDGETED=1 exec timeout --kill-after=15 "$(( $1 * 60 ))" bash "$0"
fi
UV=~/.local/bin/uv
PY=~/venvs/specpath/bin/python
HFBIN=~/venvs/specpath/bin/hf
B=~/baselines
mkdir -p "$B"
ok()  { echo "[OK]   $*  ($(date +%T))"; }
bad() { echo "[FAIL] $*  ($(date +%T))"; }
# The Xet transfer backend stalled on this network; plain HTTPS with timeouts + retries instead.
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ETAG_TIMEOUT=30
hfdl() { for _ in 1 2 3 4 5; do "$HFBIN" download "$@" >/dev/null 2>&1 && return 0; sleep 10; done; return 1; }
clone() {  # flaky network: retry git, then fall back to a tarball
  local r=$1 d="$B/${1#*/}"
  [ -d "$d/.git" ] || [ -f "$d/README.md" ] && return 0
  for _ in 1 2 3; do rm -rf "$d"; git clone -q --depth 1 "https://github.com/$r" "$d" 2>/dev/null && return 0; sleep 5; done
  rm -rf "$d" && mkdir -p "$d" && curl -fsSL --retry 5 "https://codeload.github.com/$r/tar.gz/HEAD" | tar xz -C "$d" --strip-components=1
}
# Big shared packages pinned to versions already in the uv cache, so they are not re-downloaded.
printf 'torch==2.14.0\nvllm==0.33.0\ntransformers==5.20.2\n' > /tmp/overrides.txt
UVI="$UV pip install --override /tmp/overrides.txt"

echo "== 1. specpath extras =="
$PY -c "import peft,trl,bitsandbytes,matplotlib,openai" 2>/dev/null \
  || $UVI --python $PY peft trl bitsandbytes matplotlib openai >/dev/null 2>&1
$PY -c "import peft,trl,bitsandbytes,matplotlib,openai" 2>/dev/null && ok "specpath extras" || bad "specpath extras"

echo "== 2. baseline repos =="
for r in HKUDS/LightRAG BUPT-GAMMA/PathRAG OSU-NLP-Group/HippoRAG parthsarthi03/raptor; do
  clone "$r" && ok "repo $r" || bad "repo $r"
done

echo "== 3. dataset train splits =="
hfdl dgslibisey/MuSiQue --repo-type dataset && ok "musique train+dev" || bad "musique"
hfdl hotpotqa/hotpot_qa --repo-type dataset --include "distractor/*" && ok "hotpotqa distractor" || bad "hotpotqa"
hfdl xanhho/2WikiMultihopQA --repo-type dataset && ok "2wiki" || bad "2wiki"

echo "== 4. baselines venv: LightRAG + PathRAG + RAPTOR =="
[ -x ~/venvs/baselines/bin/python ] || $UV venv -q ~/venvs/baselines --python 3.12
grep -viE '^\s*(#|$|torch|transformers|sentence-transformers)' "$B/raptor/requirements.txt" | sed 's/[=<>~!].*//' > /tmp/raptor_req.txt
grep -viE '^\s*(#|$|torch|transformers)' "$B/PathRAG/requirements.txt" 2>/dev/null | sed 's/[=<>~!].*//' > /tmp/pathrag_req.txt
$UVI --python ~/venvs/baselines/bin/python lightrag-hku openai sentence-transformers torch transformers \
     -r /tmp/pathrag_req.txt -r /tmp/raptor_req.txt > /tmp/baselines_install.log 2>&1 \
  && ok "baselines venv" || { bad "baselines venv"; tail -3 /tmp/baselines_install.log; }

echo "== 5. HippoRAG 2 venv (served by our vLLM; old vllm/torch pins overridden) =="
[ -x ~/venvs/hipporag/bin/python ] || $UV venv -q ~/venvs/hipporag --python 3.12
$UVI --python ~/venvs/hipporag/bin/python hipporag > /tmp/hipporag_install.log 2>&1 \
  && ok "hipporag" || { bad "hipporag"; tail -3 /tmp/hipporag_install.log; }

echo "== 6. models (weights + tokenizer files only; largest last) =="
hfdl facebook/contriever --include "*.json" "*.txt" "*.bin" && ok "contriever" || bad "contriever"
hfdl sentence-transformers/multi-qa-mpnet-base-cos-v1 --include "*.json" "*.txt" "model.safetensors" "1_Pooling/*" && ok "mpnet" || bad "mpnet"
hfdl Qwen/Qwen2.5-0.5B-Instruct --include "*.json" "*.txt" "*.safetensors" && ok "Qwen2.5-0.5B" || bad "Qwen2.5-0.5B"
hfdl Qwen/Qwen2.5-3B-Instruct --include "*.json" "*.txt" "*.safetensors" && ok "Qwen2.5-3B" || bad "Qwen2.5-3B"

echo "== inventory =="
du -sh ~/venvs/* "$B"/* 2>/dev/null
echo DONE
