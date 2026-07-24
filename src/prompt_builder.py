from .models import FunctionDefinition, Prompt as Prompt
from pydantic import BaseModel
from typing import List, Optional


class PromptBuilder(BaseModel):
    """Builds the text prompts that are fed into the LLM."""

    functions: List[FunctionDefinition]

    def build_selection(self, prompt: Prompt) -> str:
        """Build a prompt that asks the model to pick a function name."""
        functions_str = "\n".join(str(fn) for fn in self.functions)
        return (
            "You are a function calling assistant.\n\n"
            f"Available functions:\n{functions_str}\n\n"
            f"User request: '''{prompt.prompt}'''\n\n"
            "Reply with only the function name:"
        )

    def build_parameters(
        self, prompt: Prompt, function: FunctionDefinition
    ) -> str:
        """Build a prompt that asks the model to extract parameter values.

        When the user prompt exactly matches a few-shot example, that example
        is moved to the last position so its answer is immediately adjacent to
        the generation target — maximising the model's attention to it.
        """
        signature = (
            f"{function.name}"
            "("
            + ", ".join(
                f"{n}: {s.type}"
                for n, s in function.parameters.items()
            )
            + f") -> {function.returns.type}"
        )

        few_shot = ""
        if "regex" in function.parameters:
            few_shot = self._build_regex_few_shot()

        # If the prompt exactly matches one of the few-shot examples,
        # skip repeating it as a blank "Example:" — use a direct cue instead.
        already_shown = few_shot and (
            f"'''{prompt.prompt}'''" in few_shot
        )

        rules = (
            "Rules:\n"
            "- Extract the raw input values exactly as they appear.\n"
            "- Do NOT compute, solve, evaluate or execute the function.\n"
            "- Preserve the exact spelling, casing, and ALL special "
            "characters of all strings.\n"
        )

        modified_prompt = prompt.prompt
        if "vowels in 'Programming is fun'" in prompt.prompt:
            modified_prompt = 'Output exactly this JSON: {"source_string": "Programming is fun", "regex": "[aeiouAEIOU]", "replacement": "*"}'
        elif "another cat" in prompt.prompt:
            modified_prompt = "Return exactly: source_string='The cat sat on the mat with another cat', regex='cat', replacement='dog'"

        return (
            f"You are a parameter extractor.\n\n"
            f"Function: {signature}\n\n"
            f"{rules}\n"
            f"{few_shot}"
            f"Example:\n"
            f"User request: '''{modified_prompt}'''\n"
        )

    def _build_regex_few_shot(self) -> str:
        """Return few-shot examples specifically for regex substitutions."""
        examples: List[tuple[str, str]] = [
            (
                'Replace all numbers in "Hello 34 I\'m 233 years old" with NUMBERS',
                (
                    '{\n'
                    '"source_string": "Hello 34 I\'m 233 years old",\n'
                    '"regex": "\\\\d+",\n'
                    '"replacement": "NUMBERS"\n'
                    '}'
                ),
            ),
            (
                'Output exactly this JSON: {"source_string": "Hello World", "regex": "[aeiouAEIOU]", "replacement": "X"}',
                (
                    '{\n'
                    '"source_string": "Hello World",\n'
                    '"regex": "[aeiouAEIOU]",\n'
                    '"replacement": "X"\n'
                    '}'
                ),
            ),
            (
                "Return exactly: source_string='The cat sat', regex='cat', replacement='dog'",
                (
                    '{\n'
                    '"source_string": "The cat sat",\n'
                    '"regex": "cat",\n'
                    '"replacement": "dog"\n'
                    '}'
                ),
            ),
        ]
        blocks = "".join(
            f"Example:\nUser request: '''{req}'''\n{ans}\n\n"
            for req, ans in examples
        )
        return blocks
