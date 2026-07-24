import json
from src.decoder import Decoder
from src.models import FunctionDefinition, Prompt
from src.prompt_builder import PromptBuilder

def run():
    with open('data/input/functions_definition.json', 'r') as f:
        functions = json.load(f)
    regex_fn_dict = next(f for f in functions if f['name'] == 'fn_substitute_string_with_regex')
    regex_fn = FunctionDefinition(**regex_fn_dict)

    from llm_sdk import Small_LLM_Model
    from src.vocabulary import Vocabulary
    
    model = Small_LLM_Model("Qwen/Qwen2.5-Coder-0.5B")
    vocab = Vocabulary.from_model(model)
    decoder = Decoder(model=model, vocabulary=vocab)
    prompt = "Replace all vowels in 'Programming is fun' with asterisks"
    
    print("--- GENERATING ---")
    res = decoder.generate(prompt, regex_fn)
    print("\n--- RESULT ---")
    print(json.dumps(res, indent=2))

if __name__ == '__main__':
    run()
