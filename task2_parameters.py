import time

from openai_models import OpenAIModels

PROMPTS = [
    "Name the capital of Japan.",
    "Give one synonym for rapid.",
    "What is 7 multiplied by 8?",
    "Name a primary color.",
    "Complete: The sun rises in the ___.",
    "What is the opposite of hot?",
    "Name the largest ocean on Earth.",
    "Write a two-word greeting.",
    "How many sides does a triangle have?",
    "Name one programming language.",
]


def measure_parameters(client: OpenAIModels) -> list[dict[str, object]]:
    cases = [
        ("baseline", 0.2, 1.0, 64),
        ("temperature", 1.0, 1.0, 64),
        ("top_p", 0.2, 0.5, 64),
        ("max_tokens", 0.2, 1.0, 16),
    ]
    rows = []
    for index, prompt in enumerate(PROMPTS, start=1):
        for label, temperature, top_p, max_tokens in cases:
            started = time.monotonic()
            result = client.complete(
                [{"role": "user", "content": prompt}],
                temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                task="task2_parameters",
            )
            rows.append({
                "prompt": index, "setting": label,
                "output_tokens": result.completion_tokens,
                "characters": len(result.text),
                "latency_seconds": round(time.monotonic() - started, 3),
                "cost_usd": result.cost_usd,
            })
    return rows


def main() -> None:
    rows = measure_parameters(OpenAIModels(max_api_hops=50))
    print("prompt setting output_tokens characters latency_s cost_usd")
    for row in rows:
        print("{prompt:>2} {setting:<12} {output_tokens:>5} {characters:>10} "
              "{latency_seconds:>9.3f} {cost_usd:.8f}".format(**row))
    print(f"Measured {len(rows)} calls across {len(PROMPTS)} prompts.")


if __name__ == "__main__":
    main()
