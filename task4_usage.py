from openai_models import OpenAIModels


def main() -> None:
    client = OpenAIModels(max_api_hops=10)
    for prompt in (
        "Return the number 13.",
        "Name one benefit of unit tests.",
        "Name one reason to set request timeouts.",
    ):
        result = client.complete(
            [{"role": "user", "content": prompt}], task="task4_usage"
        )
        print(f"{result.text} | in={result.prompt_tokens} out={result.completion_tokens} "
              f"cost=${result.cost_usd:.8f}")
    print("Usage appended to usage.jsonl")


if __name__ == "__main__":
    main()
