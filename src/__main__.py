import argparse
import json
import os
import sys

os.environ["HF_HOME"] = "/home/rhlou/goinfre/huggingface"
sys.path.insert(0, "/home/rhlou/goinfre/torch-packages")
sys.path.insert(0, "/home/rhlou/Desktop/1337/Call_Me_Maybe/llm_sdk")


try:
    from llm_sdk import Small_LLM_Model
    from .vocabulary import Vocabulary
    from .decoder import Decoder
    from .pipeline import select_function
    from .jsonparser import JsonParser
    from .animator import ChatDisplay
except ImportError as e:
    print(f"Import error: {e}", file=sys.stderr)
    print(
        "Please run 'make install' to install required dependencies.",
        file=sys.stderr
    )
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Function-calling pipeline"
    )
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json"
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json"
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calling_results.json"
    )
    args = parser.parse_args()

    # Load input files.
    try:
        functions = JsonParser(
            filepath=args.functions_definition
        ).load_functions()
        prompts = JsonParser(filepath=args.input).load_prompts()
    except (FileNotFoundError, PermissionError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Load models.
    model_selector = Small_LLM_Model()
    model_decoder = Small_LLM_Model("Qwen/Qwen2.5-Coder-0.5B")
    vocabulary = Vocabulary.from_model(model_decoder)
    decoder = Decoder(model=model_decoder, vocabulary=vocabulary)
    display = ChatDisplay()

    # Run the pipeline on every prompt.
    results = []
    display.print_banner()
    total = len(prompts)
    try:
        for i, prompt in enumerate(prompts, start=1):
            display.show_separator(i, total)
            display.show_user_bubble(prompt.prompt)

            # ── Step 1: pick the right function (spinner) ─────────────────
            display.start_spinner("Selecting function")
            try:
                function = select_function(
                    prompt.prompt, functions, model_selector
                )
                display.stop_spinner(
                    success=True, label=function.name
                )
            except Exception:
                display.stop_spinner(success=False)
                raise

            # ── Step 2: decode parameters (token-by-token stream) ─────────
            decoder.set_token_callback(display.on_token)
            display.start_llm_bubble(function.name)
            try:
                parameters = decoder.generate(prompt.prompt, function)
            finally:
                display.finish_llm_bubble()
                decoder.set_token_callback(None)

            results.append({
                "prompt": prompt.prompt,
                "name": function.name,
                "parameters": parameters
            })
    except KeyboardInterrupt:
        print(
            f"\nInterrupted — saving {len(results)} partial result(s)..."
        )

    # Write whatever results were collected (full run or partial).
    try:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Done — {len(results)} result(s) written to '{args.output}'.")
    except (FileNotFoundError, PermissionError) as e:
        print(f"Error writing output file: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
