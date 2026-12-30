import argparse
import threading

from openai_models import OpenAIModels


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 3: cancellable streaming")
    parser.add_argument("--prompt", default="Explain a Python generator in three short points.")
    parser.add_argument("--cancel-after", type=int, default=0,
                        help="Stop after this many chunks; 0 streams to completion.")
    args = parser.parse_args()
    cancel = threading.Event()
    client = OpenAIModels(max_api_hops=5)
    stream = client.stream(
        [{"role": "user", "content": args.prompt}],
        cancel=cancel, max_steps=200, task="task3_streaming",
    )
    try:
        for count, chunk in enumerate(stream, start=1):
            print(chunk, end="", flush=True)
            if args.cancel_after and count >= args.cancel_after:
                cancel.set()
                stream.close()
                print("\n[stream cancelled]")
                break
    except KeyboardInterrupt:
        cancel.set()
        stream.close()
        print("\n[stream cancelled by user]")


if __name__ == "__main__":
    main()
