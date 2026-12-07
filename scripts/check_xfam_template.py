"""Download SmolLM3-3B and show how a drafter prompt + target is tokenized (no <think> block expected)."""
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

B = "HuggingFaceTB/SmolLM3-3B"
print(snapshot_download(B, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "tokenizer*"]))
tok = AutoTokenizer.from_pretrained(B)
conv = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "Q?"}]
s = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=False)
print(repr(s[-400:]))
print("im_end in vocab:", "<|im_end|>" in tok.get_vocab(), "eos:", tok.eos_token, "pad:", tok.pad_token)
