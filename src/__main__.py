"""Application entrypoint: wires the objects together and runs them."""

import json
import sys
from argparse import Namespace
from pathlib import Path
from time import perf_counter

from src.cli import parse_args
from src.generation import ConstrainedGenerator
from src.llm import LanguageModel
from src.models import FunctionDefinition, Prompt
from src.parser import load_function_definitions, load_prompts
from src.visualization import visualize_generation_result
from src.vocabulary import Vocabulary
from src.prompts import PromptBuilder


def build_generator(
    model: LanguageModel,
    functions: list[FunctionDefinition],
) -> ConstrainedGenerator:
    """Create the generator and its vocabulary from a model.

    Args:
        model: Language model wrapper.
        functions: Validated function definitions.

    Returns:
        A ready-to-use constrained generator.
    """
    vocabulary = Vocabulary(
        vocab_path=Path(model.get_path_to_vocab_file()),
    )

    return ConstrainedGenerator(
        model=model,
        vocabulary=vocabulary,
        prompt_builder=PromptBuilder(functions=functions),
        functions=functions,
    )


def run_prompts(
    generator: ConstrainedGenerator,
    prompts: list[Prompt],
) -> list[dict[str, object]]:
    """Generate a function call for every prompt.

    Args:
        generator: Constrained generator.
        prompts: Validated prompts.

    Returns:
        One output record per prompt.
    """
    results: list[dict[str, object]] = []

    for index, prompt in enumerate(prompts, start=1):
        print(f"\n[{index}/{len(prompts)}] Generating...")

        start_time = perf_counter()
        result = generator.generate(prompt.prompt)
        elapsed_time = perf_counter() - start_time

        visualize_generation_result(prompt.prompt, result, elapsed_time)

        results.append(
            {
                "prompt": prompt.prompt,
                "name": result["name"],
                "parameters": result["parameters"],
            }
        )

    return results


def write_results(results: list[dict[str, object]], output: Path) -> None:
    """Write the results as a JSON file.

    Args:
        results: Output records.
        output: Destination file path.

    Raises:
        OSError: If the file cannot be written.
    """
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")


def print_summary(
    results: list[dict[str, object]],
    total_time: float,
    output: Path,
) -> None:
    """Print timing information.

    Args:
        results: Output records.
        total_time: Total execution time in seconds.
        output: Path where the results were saved.
    """
    average_time = total_time / len(results) if results else 0
    minutes, seconds = divmod(int(total_time), 60)

    print()
    print(f"Generated {len(results)} function calls")
    print(f"Total execution time: {minutes}m {seconds:02d}s")
    print(f"Average time per call: {average_time:.2f}s")
    print(f"Saved results to {output}")


def run(args: Namespace) -> None:
    """Load inputs, generate all calls and save them.

    Args:
        args: Parsed command-line arguments.
    """
    prompts = load_prompts(args.input)
    functions = load_function_definitions(args.functions_definition)
    generator = build_generator(LanguageModel(), functions)

    start_time = perf_counter()
    results = run_prompts(generator, prompts)

    output = Path(args.output)
    write_results(results, output)
    print_summary(results, perf_counter() - start_time, output)


def main() -> None:
    """Parse arguments and run, turning handled errors into exit codes.

    Raises:
        SystemExit: Status 1 on handled errors, 130 on interruption.
    """
    args = parse_args()

    try:
        run(args)

    except KeyboardInterrupt:
        print("\nGeneration interrupted by user.")
        raise SystemExit(130)

    except (
        FileNotFoundError, PermissionError, ValueError, RuntimeError, OSError
    ) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
