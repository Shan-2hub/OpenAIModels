# Topic 13 — Implement OpenAI Models in Code

Small Python implementation of the five assessment tasks. It makes real OpenAI API calls; tests use local fakes and never need a key.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Add your key to `.env` (`OPENAI_API_KEY=...`). The provided `.env` is intentionally blank and ignored by Git. Never paste a real key into source, traces, or a public repository.

## Run tasks

```powershell
python task1_client.py
python task2_parameters.py
python task3_streaming.py
python task3_streaming.py --cancel-after 3
python task4_usage.py
python task5_model_policy.py
python -m pytest -q
```

Task 2 measures four settings (baseline and one variable change at a time) against ten prompts, producing 40 calls. Task 5 runs six short benchmarks against both models and reports pass rate, latency, and estimated cost. Cost rates in `openai_models.py` are transparent reference rates; update them if provider pricing changes. API usage is provider-reported when available; streaming estimates usage when it is not.

All calls have a 30-second timeout, at most three retries (five hard maximum), exponential backoff, a token budget, and a per-run hop/stream-step limit. `usage.jsonl` records token counts and estimated USD cost. `traces/` contains structured JSONL status traces without prompt or response contents. Invalid outputs are quarantined and raise an error. Structured JSON output with JSON Schema validation is available through `OpenAIModels.complete_json`.

## Evidence

Run `python -m pytest -q`; tests cover success and failure paths for all five tasks, including retries/timeouts, validation, cancellation, budget rejection, usage accounting, and routing. Latest test output:

```text
...............                                                          [100%]
15 passed in 2.00s
```

Tests are offline and do not claim to be live-model execution evidence. Real task outputs and traces are produced when you run the commands with a valid API key. A source scan found no API-key patterns in the Python files.

## Reflection

This implementation treats a model call as an external dependency rather than a plain function. The shared client sets an explicit timeout, disables SDK-managed retries so that retry limits remain visible, and retries only transient failures with capped exponential backoff. Requests are bounded both by a token budget and by an API-hop limit. Generated text is checked before a normal completion is returned; schema-constrained JSON also receives local JSON Schema validation. Failed output is recorded as quarantined without storing its contents.

The parameter exercise changes one sampling control at a time across ten fixed prompts. This makes the resulting latency, output length, and cost table easier to compare, though stochastic outputs mean it is not a controlled quality benchmark. Streaming emits validated text chunks and closes its response on cancellation; a final validator checks the assembled response. The JSONL usage ledger records provider token counts and transparent reference-price cost estimates. When streaming usage is unavailable, token counts are explicitly marked as estimates.

The model policy routes labeled cheap tasks to the mini model and harder tasks to the frontier model. Its benchmark reports pass rate, latency, and cost for each model on the same small task set, so the trade-off can be inspected rather than asserted. Limitations include reliance on hand-authored prompts and expected-answer checks, model-dependent pricing, and the fact that this small benchmark does not establish general quality. Improvement would include repeated runs, broader task sets, confidence intervals, current price configuration, and a richer human-reviewed quality rubric. A useful design decision was to keep API credentials out of all Python code and redact prompt/response bodies from traces; tests verify behavior using injected clients rather than network calls. This makes regression checks cheap and repeatable but cannot measure real provider latency or verify account/model availability. The repository cannot provide live results until the user supplies an API key; unit tests remain reproducible offline.

## Submission items still requiring your action

Record the requested Loom/YouTube walkthrough, create and push a public GitHub repository, and submit those links and the actual keyed execution evidence through the LMS. This project does not publish repositories or create video accounts.
