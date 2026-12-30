import argparse

from openai_models import OpenAIModels


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 1: retry-safe OpenAI client")
    parser.add_argument("--prompt", default="Explain exponential backoff in one sentence.")
    args = parser.parse_args()
    result = OpenAIModels().complete(
        [{"role": "user", "content": args.prompt}], task="task1_client"
    )
    print(result.text)
    print(f"model={result.model} latency={result.latency_seconds:.2f}s")


if __name__ == "__main__":
    main()
