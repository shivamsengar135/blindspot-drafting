"""Print the installed LightRAG version and the signatures needed by scripts/lightrag_run.py."""
import importlib.metadata as m
import inspect

import lightrag
from lightrag import LightRAG, QueryParam

print("lightrag-hku", m.version("lightrag-hku"))
print("LightRAG init params:", list(inspect.signature(LightRAG).parameters)[:40])
print("QueryParam fields:", list(inspect.signature(QueryParam).parameters))
try:
    import lightrag.llm.openai as o
    print("openai helpers:", [n for n in dir(o) if "complete" in n or "embed" in n])
except Exception as e:
    print("no lightrag.llm.openai:", e)
print("has initialize_storages:", hasattr(LightRAG, "initialize_storages"))
