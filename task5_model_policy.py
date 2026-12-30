import time

from openai_models import FRONTIER_MODEL, OpenAIModels, route_model

BENCHMARKS = [
    ("cheap", "Name the capital of Italy.", ("rome",)),
    ("cheap", "How many days are in a week?", ("7", "seven")),
    ("cheap", "What is 3 plus 4?", ("7", "seven")),
    ("hard", "In one sentence, distinguish precision from recall.", ("precision", "recall")),
    ("hard", "Give one trade-off of database normalization.", ("trade",)),
    ("hard", "Why can exponential backoff reduce service overload?", ("backoff",)),
]


def benchmark(client: OpenAIModels) -> list[dict[str, object]]:
    records = []
    for difficulty, prompt, expected in BENCHMARKS:
        for model in dict.fromkeys((route_model("cheap"), FRONTIER_MODEL)):
            started = time.monotonic()
            result = client.complete(
                [{"role": "user", "content": prompt}], model=model,
                task="task5_model_policy",
            )
            passed = all(term in result.text.casefold() for term in expected)
            records.append({
                "difficulty": difficulty, "model": model, "passed": passed,
                "latency_seconds": round(time.monotonic() - started, 3),
                "cost_usd": result.cost_usd,
            })
    return records


def main() -> None:
    client = OpenAIModels(max_api_hops=30)
    records = benchmark(client)
    print("difficulty model passed latency_s cost_usd")
    for row in records:
        print("{difficulty:<10} {model:<14} {passed!s:<6} "
              "{latency_seconds:>9.3f} {cost_usd:.8f}".format(**row))
    print("\nRouting: cheap -> mini; hard -> frontier.")
    for difficulty in ("cheap", "hard"):
        selected = [r for r in records if r["difficulty"] == difficulty
                    and r["model"] == route_model(difficulty)]
        if selected:
            success = sum(bool(r["passed"]) for r in selected) / len(selected)
            avg_cost = sum(float(r["cost_usd"]) for r in selected) / len(selected)
            avg_latency = sum(float(r["latency_seconds"]) for r in selected) / len(selected)
            print(f"{difficulty}: selected pass_rate={success:.0%}, "
                  f"mean_latency={avg_latency:.3f}s, mean_cost=${avg_cost:.8f}")


if __name__ == "__main__":
    main()
