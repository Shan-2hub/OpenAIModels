"""OpenAI client shared by the five assessment tasks."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import tiktoken
from dotenv import load_dotenv
from jsonschema import ValidationError as JSONSchemaValidationError
from jsonschema import validate as validate_json
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

load_dotenv()

TRANSIENT_ERRORS = (APIConnectionError, APITimeoutError, RateLimitError)
PRICE_PER_MILLION = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
FRONTIER_MODEL = os.getenv("OPENAI_FRONTIER_MODEL", "gpt-4o")


class ClientLimitError(RuntimeError):
    """Raised when an explicit client safety limit is reached."""


class InvalidModelOutput(ValueError):
    """Raised when generated content does not pass its validator."""


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_seconds: float


def estimate_tokens(messages: list[dict[str, str]], model: str) -> int:
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    serialized = "\n".join(
        f"{message.get('role', '')}: {message.get('content', '')}"
        for message in messages
    )
    return len(encoding.encode(serialized)) + 4 * len(messages)


def cost_for(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    if model not in PRICE_PER_MILLION:
        raise ValueError(f"No cost rate configured for model {model!r}.")
    input_rate, output_rate = PRICE_PER_MILLION[model]
    return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000


def _text_is_valid(text: str) -> bool:
    return isinstance(text, str) and bool(text.strip())


class OpenAIModels:
    def __init__(
        self,
        *,
        client: Any | None = None,
        timeout: float = 30.0,
        attempts: int = 3,
        max_api_hops: int = 50,
        token_budget: int = 8192,
        usage_path: str | Path = "usage.jsonl",
        trace_dir: str | Path = "traces",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if timeout <= 0 or attempts < 1 or max_api_hops < 1 or token_budget < 1:
            raise ValueError("timeout, attempts, API-hop limit, and token budget must be positive")
        api_key = os.getenv("OPENAI_API_KEY")
        if client is None and not api_key:
            raise RuntimeError("OPENAI_API_KEY is missing; add it to .env or the environment.")
        self.client = client or OpenAI(
            api_key=api_key, timeout=timeout, max_retries=0
        )
        self.timeout = timeout
        self.attempts = min(attempts, 5)
        self.max_api_hops = max_api_hops
        self.token_budget = token_budget
        self.usage_path = Path(usage_path)
        self.trace_dir = Path(trace_dir)
        self.sleep = sleep
        self.api_hops = 0

    def _check_budget(self, messages: list[dict[str, str]], max_tokens: int, model: str) -> int:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        prompt_tokens = estimate_tokens(messages, model)
        if prompt_tokens + max_tokens > self.token_budget:
            self._trace(
                {"task": "client", "model": model, "status": "budget_rejected",
                 "prompt_tokens_estimated": prompt_tokens, "max_tokens": max_tokens,
                 "budget": self.token_budget}
            )
            raise ClientLimitError(
                f"Token budget exceeded: estimated {prompt_tokens + max_tokens}, "
                f"limit {self.token_budget}."
            )
        return prompt_tokens

    def _start_hop(self, task: str, model: str) -> None:
        if self.api_hops >= self.max_api_hops:
            self._trace(
                {"task": task, "model": model, "status": "step_limit_reached",
                 "limit": self.max_api_hops}
            )
            raise ClientLimitError(f"API hop limit reached ({self.max_api_hops}).")
        self.api_hops += 1

    def _trace(self, record: dict[str, Any]) -> None:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        trace_file = self.trace_dir / f"{record.get('task', 'client')}.jsonl"
        with trace_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def _record_usage(self, completion: Completion, task: str, estimated: bool = False) -> None:
        self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"task": task, **asdict(completion), "estimated": estimated}
        with self.usage_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        self._trace({"task": task, "status": "success", **asdict(completion),
                     "estimated_usage": estimated})

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 256,
        temperature: float | None = None,
        top_p: float | None = None,
        validator: Callable[[str], bool] = _text_is_valid,
        task: str = "client",
        **kwargs: Any,
    ) -> Completion:
        if not messages or any(not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("messages must contain at least one text message")
        if temperature is not None and not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if top_p is not None and not 0 < top_p <= 1:
            raise ValueError("top_p must be greater than 0 and at most 1")
        estimated_prompt_tokens = self._check_budget(messages, max_tokens, model)
        request: dict[str, Any] = {
            "model": model, "messages": messages, "max_tokens": max_tokens
        }
        if temperature is not None:
            request["temperature"] = temperature
        if top_p is not None:
            request["top_p"] = top_p
        request.update(kwargs)

        started = time.monotonic()
        for attempt in range(self.attempts):
            try:
                self._start_hop(task, model)
                response = self.client.chat.completions.create(**request)
                text = response.choices[0].message.content
                if not isinstance(text, str) or not validator(text):
                    self._trace({"task": task, "model": model, "status": "quarantined"})
                    raise InvalidModelOutput("Model output failed validation; output quarantined.")
                usage = response.usage
                prompt_tokens = getattr(usage, "prompt_tokens", estimated_prompt_tokens)
                completion_tokens = getattr(
                    usage, "completion_tokens", len(tiktoken.get_encoding("cl100k_base").encode(text))
                )
                result = Completion(
                    text=text,
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost_for(model, prompt_tokens, completion_tokens),
                    latency_seconds=time.monotonic() - started,
                )
                self._record_usage(result, task)
                return result
            except (InvalidModelOutput, ValueError):
                raise
            except Exception as error:
                transient = isinstance(error, TRANSIENT_ERRORS) or (
                    isinstance(error, APIStatusError) and error.status_code >= 500
                )
                if isinstance(error, APITimeoutError):
                    self._trace({"task": task, "model": model, "status": "timeout"})
                if not transient or attempt == self.attempts - 1:
                    self._trace({"task": task, "model": model, "status": "error",
                                 "error_type": type(error).__name__})
                    raise
                delay = min(0.8 * 2**attempt, 5.0)
                self._trace({"task": task, "model": model, "status": "retry",
                             "attempt": attempt + 1, "delay_seconds": delay})
                self.sleep(delay)
        raise AssertionError("unreachable")

    def complete_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any], **kwargs: Any
    ) -> Completion:
        def validate_output(text: str) -> bool:
            try:
                validate_json(instance=json.loads(text), schema=schema)
                return True
            except (json.JSONDecodeError, JSONSchemaValidationError, TypeError, ValueError):
                return False

        kwargs["validator"] = validate_output
        kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "assessment_output", "strict": True, "schema": schema},
        }
        return self.complete(messages, **kwargs)

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 256,
        cancel: Any | None = None,
        max_steps: int = 200,
        validator: Callable[[str], bool] = _text_is_valid,
        task: str = "streaming",
    ) -> Iterable[str]:
        self._check_budget(messages, max_tokens, model)
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        started = time.monotonic()
        response = None
        for attempt in range(self.attempts):
            try:
                self._start_hop(task, model)
                response = self.client.chat.completions.create(
                    model=model, messages=messages, max_tokens=max_tokens, stream=True,
                    stream_options={"include_usage": True},
                )
                break
            except Exception as error:
                transient = isinstance(error, TRANSIENT_ERRORS) or (
                    isinstance(error, APIStatusError) and error.status_code >= 500
                )
                if isinstance(error, APITimeoutError):
                    self._trace({"task": task, "model": model, "status": "timeout"})
                if not transient or attempt == self.attempts - 1:
                    self._trace({"task": task, "model": model, "status": "error",
                                 "error_type": type(error).__name__})
                    raise
                delay = min(0.8 * 2**attempt, 5.0)
                self._trace({"task": task, "model": model, "status": "retry",
                             "attempt": attempt + 1, "delay_seconds": delay})
                self.sleep(delay)
        parts: list[str] = []
        usage: Any = None
        stream = iter(response)
        try:
            for step, chunk in enumerate(stream, start=1):
                if cancel is not None and cancel.is_set():
                    self._trace({"task": task, "model": model, "status": "cancelled",
                                 "steps": step - 1})
                    break
                if step > max_steps:
                    self._trace({"task": task, "model": model, "status": "step_limit_reached",
                                 "limit": max_steps})
                    break
                usage = getattr(chunk, "usage", None) or usage
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    if not isinstance(delta, str) or not _text_is_valid(delta):
                        self._trace({"task": task, "model": model, "status": "quarantined"})
                        raise InvalidModelOutput("Stream chunk failed validation; output quarantined.")
                    parts.append(delta)
                    yield delta
        except GeneratorExit:
            self._trace({"task": task, "model": model, "status": "cancelled",
                         "reason": "consumer_closed"})
            raise
        finally:
            close = getattr(response, "close", None)
            if close:
                close()

        text = "".join(parts)
        if text and not validator(text):
            self._trace({"task": task, "model": model, "status": "quarantined"})
            raise InvalidModelOutput("Completed stream failed validation; output quarantined.")
        if text:
            prompt_tokens = getattr(usage, "prompt_tokens", estimate_tokens(messages, model))
            completion_tokens = getattr(
                usage, "completion_tokens", len(tiktoken.get_encoding("cl100k_base").encode(text))
            )
            result = Completion(
                text=text, model=model, prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_for(model, prompt_tokens, completion_tokens),
                latency_seconds=time.monotonic() - started,
            )
            self._record_usage(result, task, estimated=usage is None)
        elif not (cancel is not None and cancel.is_set()):
            self._trace({"task": task, "model": model, "status": "quarantined"})
            raise InvalidModelOutput("Stream returned no validated content.")


def route_model(task_type: str) -> str:
    if task_type not in {"cheap", "hard"}:
        raise ValueError("task_type must be 'cheap' or 'hard'")
    return DEFAULT_MODEL if task_type == "cheap" else FRONTIER_MODEL
