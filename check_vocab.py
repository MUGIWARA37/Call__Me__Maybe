import json
import sys
sys.path.insert(0, "/home/rhlou/goinfre/torch-packages")
sys.path.insert(0, "/home/rhlou/Desktop/1337/Call_Me_Maybe/llm_sdk")
from llm_sdk import Small_LLM_Model
from src.vocabulary import Vocabulary

model = Small_LLM_Model("Qwen/Qwen2.5-Coder-0.5B")
vocab = Vocabulary.from_model(model)

print("ID for '[':", vocab.token_to_id.get('['))
for k, v in vocab.token_to_id.items():
    if '[' in k:
        print(f"Token with [: {repr(k)} -> {v}")
