#!/usr/bin/env bash
# 1) PropRAG: _get_embedding_model_class returned the Contriever/GritLM *class*, not an instance.
# 2) HippoRAG: a handful of NER/triple failures (out of ~11k chunks) aborted the whole run; the
#    original HippoRAG release logged them and continued with empty entities. Restore that behaviour.
set -e
P=~/baselines/PropRAG/src/proprag/embedding_model/__init__.py
[ -f $P.orig ] || cp $P $P.orig
~/venvs/specpath/bin/python - "$P" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace("return GritLMEmbeddingModel\n", "return GritLMEmbeddingModel(global_config=config, embedding_model_name=embedding_model_name)  # PATCHED_INSTANCE\n")
s = s.replace("return ContrieverModel\n", "return ContrieverModel(global_config=config, embedding_model_name=embedding_model_name)  # PATCHED_INSTANCE\n")
open(p, "w").write(s); print("proprag patched:", s.count("PATCHED_INSTANCE"))
EOF
H=~/baselines/HippoRAG/src/hipporag/information_extraction/openie_openai.py
[ -f $H.orig ] || cp $H $H.orig
~/venvs/specpath/bin/python - "$H" <<'EOF'
import sys
p = sys.argv[1]; s = open(p).read()
for kind, var, lst in [("NER", "failed_ner_chunk_ids", "ner_results_list"), ("Triple extraction", "failed_triple_chunk_ids", "triple_results_list")]:
    old = f'            raise RuntimeError(f"{kind} failed for {{len({var})}} chunk(s): {{{var}}}")\n'
    new = (f'            logger.warning(f"{kind} failed for {{len({var})}} chunk(s), continuing with empty output: "\n'
           f'                           f"{{[(r.chunk_id, r.metadata.get(\'error\')) for r in {lst} if r.metadata.get(\'error\')][:5]}}")  # PATCHED_CONTINUE\n')
    assert old in s, kind
    s = s.replace(old, new)
open(p, "w").write(s); print("hipporag patched:", s.count("PATCHED_CONTINUE"))
EOF
~/venvs/specpath/bin/python -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]; print('syntax ok')" $P $H
