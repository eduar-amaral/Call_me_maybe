"""Terminal visualization for generated function calls and timing.

The module formats generated call information for human-readable terminal
output without changing the generated data.
"""

import json


def visualize_generation_result(
    prompt: str,
    result: dict[str, object],
    elapsed_time: float,
) -> None:
    """Display a generated function call and generation statistics.

    Args:
        prompt: Original natural-language prompt.
        result: Generated function name and parameter dictionary.
        elapsed_time: Generation time for the prompt in seconds.

    Returns:
        None.
    """
    parameters = json.dumps(
        result["parameters"],
        ensure_ascii=False,
    )

    print(f"\nPrompt:     {prompt}")
    print(f"Function:   {result['name']}")
    print(f"Parameters: {parameters}")
    print(f"Time:       {elapsed_time:.2f}s")
    print("Status:     Function call generated")
