#!/usr/bin/env bash
# PropRAG with a 7B extractor never finishes: its retry loops are unbounded and a degenerate
# temperature-0 output is regenerated identically forever (2 min timeout x infinity).
# Bound them: max 2048 new tokens, 2 API attempts, 2 JSON-fix attempts, 1 regeneration; a passage
# that still fails yields no propositions (logged as PROPRAG_GIVEUP). Successful cached calls are reused.
set -e
E=~/baselines/PropRAG/src/proprag/information_extraction/proposition_extraction.py
G=~/baselines/PropRAG/src/proprag/llm/openai_gpt.py
for f in $E $G; do [ -f $f.orig5 ] || cp $f $f.orig5; done
~/venvs/specpath/bin/python - "$E" "$G" <<'EOF'
import sys
E, G = sys.argv[1], sys.argv[2]
s = open(E).read()
if "PATCHED_BOUNDED" not in s:
    rep = [
        ("named_entities: Optional[List[str]] = None, temperature=0.0, use_cache=True) -> PropositionRawOutput:",
         "named_entities: Optional[List[str]] = None, temperature=0.0, use_cache=True, _depth=0) -> PropositionRawOutput:  # PATCHED_BOUNDED"),
        ("            use_cache = True\n            while fix_json:\n"
         "                json_fix_message = self.prompt_template_manager.render(name='fix_json', json=raw_response)\n"
         "                raw_response, _, _ = self.llm_model.infer(\n"
         "                    messages=json_fix_message,\n"
         "                    temperature=temperature,\n"
         "                    use_cache=use_cache\n"
         "                )\n",
         "            use_cache = True\n            _fix_tries = 0\n            while fix_json:\n"
         "                _fix_tries += 1\n"
         "                if _fix_tries > 2:\n"
         "                    return PropositionRawOutput(chunk_id=chunk_key, response=raw_response, propositions=[], metadata={**metadata, 'error': 'PROPRAG_GIVEUP json'})\n"
         "                json_fix_message = self.prompt_template_manager.render(name='fix_json', json=raw_response)\n"
         "                try:\n"
         "                    raw_response, _, _ = self.llm_model.infer(\n"
         "                        messages=json_fix_message,\n"
         "                        temperature=temperature,\n"
         "                        use_cache=use_cache\n"
         "                    )\n"
         "                except RuntimeError:\n"
         "                    return PropositionRawOutput(chunk_id=chunk_key, response=raw_response, propositions=[], metadata={**metadata, 'error': 'PROPRAG_GIVEUP json-llm'})\n"),
        ("            return self.extract_propositions(chunk_key, passage, named_entities, temperature=temperature, use_cache=False)\n        except AssertionError",
         "            if _depth >= 1: return PropositionRawOutput(chunk_id=chunk_key, response=raw_response, propositions=[], metadata={**metadata, 'error': 'PROPRAG_GIVEUP attr'})\n"
         "            return self.extract_propositions(chunk_key, passage, named_entities, temperature=temperature, use_cache=False, _depth=_depth + 1)\n        except AssertionError"),
        ("            return self.extract_propositions(chunk_key, passage, named_entities, temperature=temperature, use_cache=False)\n        except Exception",
         "            if _depth >= 1: return PropositionRawOutput(chunk_id=chunk_key, response=raw_response, propositions=[], metadata={**metadata, 'error': 'PROPRAG_GIVEUP assert'})\n"
         "            return self.extract_propositions(chunk_key, passage, named_entities, temperature=temperature, use_cache=False, _depth=_depth + 1)\n        except Exception"),
    ]
    for a, b in rep:
        assert s.count(a) == 1, a[:60]
        s = s.replace(a, b)
    open(E, "w").write(s); print("patched", E)
g = open(G).read()
if "PATCHED_BOUNDED" not in g:
    rep = [
        ("        response_checker = params.pop('response_checker', None)\n        while True:\n",
         "        response_checker = params.pop('response_checker', None)\n"
         "        if 'max_tokens' in params: params['max_tokens'] = min(params['max_tokens'], 2048)  # PATCHED_BOUNDED\n"
         "        _tries = 0\n        while True:\n            _tries += 1\n"
         "            if _tries > 2:\n                raise RuntimeError('PROPRAG_GIVEUP llm call failed twice')\n"),
    ]
    for a, b in rep:
        assert g.count(a) == 1, a[:60]
        g = g.replace(a, b)
    open(G, "w").write(g); print("patched", G)
EOF
~/venvs/specpath/bin/python -c "import ast,sys; [ast.parse(open(f).read()) for f in sys.argv[1:]]; print('syntax ok')" $E $G
