import transformers
import vllm
from vllm.model_executor.models.registry import ModelRegistry as R

print(vllm.__version__, transformers.__version__)
print([x for x in R.get_supported_archs() if any(k in x for k in ("SmolLM", "Granite", "Phi3", "Llama", "Gemma3"))])
