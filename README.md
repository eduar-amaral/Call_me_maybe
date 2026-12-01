*This project has been created as part of the 42 curriculum by eamaral-.*

# call_me_maybe

## Description

This project explores function calling with small language models (SLMs). The goal is to transform natural-language requests into valid JSON function calls while respecting the available function definitions and their parameter requirements.

The system uses a language model to select the appropriate function and extract its arguments. Constrained decoding ensures that generated tokens remain compatible with the expected JSON structure and function definitions.

## Instructions

### Requirements

- Python 3.10 or later
- uv installed and available on PATH

### Setup

Install the project dependencies:

```bash
uv sync
```

### Common commands

```bash
make run
make lint
make lint-strict
make clean
make fclean
```

### Running the project

Run with the default input and output paths:

```bash
uv run python -m src
```

Or specify the paths explicitly:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```

The application loads the function definitions and input prompts, generates the corresponding function calls, and writes the results to the output file.

## Algorithm explanation

The pipeline separates function selection from parameter generation:

1. The available function definitions establish the allowed function names and parameter types.
2. A trie restricts function-name generation to exact token sequences from those definitions.
3. The language model selects the function by constrained greedy decoding.
4. For each parameter of the selected function, the model receives a prompt containing the user request, the parameter name, and the required JSON type.
5. Constrained decoding allows only tokens that preserve a valid prefix for that type.
6. The Python application validates and decodes each parameter value.
7. The function name and parameters are assembled into a dictionary and serialized by `json.dump()`.

The language model is therefore responsible for semantic function selection and argument extraction. It does not generate JSON keys, punctuation, or the complete function-call object. Python owns the output structure, so the final JSON cannot contain extra fields or key-name errors.

## Design decisions

- **Separate function and argument generation:** Function-name selection and parameter extraction are independent constrained-decoding operations.
- **Typed parameter decoding:** Candidate tokens must remain compatible with the selected parameter's JSON type.
- **Trie-based function selection:** The function name is selected only from the names declared in the input definitions.
- **Python assembly:** The final object is constructed from the selected name and validated parameter dictionary.
- **Schema-aware validation:** Pydantic models and `SchemaPrefixValidator` validate definitions and final function calls.

## Performance analysis

The main performance bottleneck is the repeated forward pass through the language model.

Constrained decoding requires evaluating candidate tokens at each generation step. This introduces additional computation compared with unrestricted generation. The implementation reduces avoidable overhead through prompt construction and typed-value prefix validation, but model inference remains the dominant cost.

The main challenge was balancing natural language extraction with strict parameter-type requirements.

A language model can generate text that appears reasonable but is incompatible with a selected parameter type. The constrained-decoding approach evaluates candidate prefixes and accepts only values that can become valid values of the required JSON type.

During a local execution using the 11 prompts provided in `function_calling_tests.json`, all 11 function calls completed successfully.

Execution time varies by hardware and model-cache state. The required reliability target is measured by function selection, parameter extraction, and JSON validation across varied prompts rather than by a single local run.

## Challenges faced

The main challenge was balancing natural-language extraction with strict parameter-type requirements.

A language model can generate text that appears reasonable but is incompatible with a selected parameter type. The constrained-decoding approach evaluates candidate prefixes and accepts only values that can become valid values of the required JSON type.

Another challenge was working within the project restrictions. The implementation uses the provided SDK through its public interface and avoids relying on private SDK methods or prohibited libraries.

## Validation

The project was validated through runtime execution and static analysis.

### Runtime validation

The application was executed against the 11 prompts in:

```text
data/input/function_calling_tests.json
```

All 11 prompts produced successful function calls with the expected function names and parameter values.

### Static analysis

The following commands completed successfully:

```bash
make lint
make lint-strict
```

These commands run Flake8 and Mypy, including Mypy's strict checks.

## Example usage

Input:

```text
What is the sum of 2 and 3?
```

Generated function call:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2.0,
    "b": 3.0
  }
}
```

The generated result follows the expected function-call structure and uses the parameter definitions supplied to the application.

## Resources

- Qwen/Qwen3-0.6B model documentation
- Hugging Face documentation on language models and logits
- Python JSON documentation
- Pydantic documentation
- NumPy documentation

### AI usage

AI tools were used to:

- Explore and understand constrained decoding and prefix validation.
- Review code structure and explain the generation pipeline.
- Discuss possible optimizations while preserving the assignment requirements.
- Assist with documentation and debugging.

Implementation decisions, code changes, and validation results were reviewed throughout the development process.

## Notes

This project focuses on combining language-model function selection with constrained generation.

The implementation prioritizes valid, schema-compatible function calls while respecting the assignment's technical restrictions and using the provided SDK interface.
