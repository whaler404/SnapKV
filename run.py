import os

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import transformers

from snapkv.monkeypatch.monkeypatch import replace_llama, replace_mistral, replace_mixtral

import logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

logger.debug("run.py started")

replace_llama()

from transformers import BitsAndBytesConfig
quantization_config = BitsAndBytesConfig(load_in_8bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
# quantization_config = BitsAndBytesConfig(load_in_4bit=True)

model = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    # "HuggingFaceTB/SmolLM2-360M-Instruct",
    # "Qwen/Qwen2.5-0.5B-Instruct",
    # torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    device_map="auto",
    use_flash_attention_2=True,
    # attn_implementation="flash_attention_2",
    quantization_config=quantization_config,
)#.to("cuda") 

tokenizer = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    # "HuggingFaceTB/SmolLM2-360M-Instruct",
    # "Qwen/Qwen2.5-0.5B-Instruct",
)

with open('./notebooks/snapkv_8k.txt', 'r') as f:
    content = f.read().strip()

question = "\n What is the repository of SnapKV?"
messages = [
    {"role": "user", "content": content},
    {"role": "user", "content": question}
]

prompt=tokenizer.apply_chat_template(messages, tokenize=False)

input_ids = tokenizer.encode(prompt, return_tensors='pt').to("cuda")

input_ids_len = input_ids.size(1)
logger.debug(f"Input ids length: {input_ids_len}")

outputs = model.generate(input_ids, max_new_tokens=200, do_sample=False)

print(tokenizer.decode(outputs[0][input_ids_len:], skip_special_tokens=True))
