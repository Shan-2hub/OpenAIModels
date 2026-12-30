import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import httpx
from openai import APITimeoutError, RateLimitError

from openai_models import (
    ClientLimitError,
    InvalidModelOutput,
    OpenAIModels,
    route_model,
)
from task2_parameters import PROMPTS


def response(text="valid", prompt_tokens=5, completion_tokens=2):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


class FakeClient:
    def __init__(self, responses):
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def make_client(tmp_path: Path, fake, **kwargs):
    return OpenAIModels(
        client=fake, usage_path=tmp_path / "usage.jsonl",
        trace_dir=tmp_path / "traces", sleep=lambda _: None, **kwargs,
    )


def test_task1_success_and_retry(tmp_path):
    rate_limit = RateLimitError(
        "busy",
        response=httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com")),
        body=None,
    )
    fake = FakeClient([rate_limit, response()])
    result = make_client(tmp_path, fake).complete([{"role": "user", "content": "hi"}])
    assert result.text == "valid"
    assert len(fake.completions.requests) == 2
    assert json.loads((tmp_path / "traces" / "client.jsonl").read_text().splitlines()[0])["status"] == "retry"


def test_task1_timeout_is_logged_and_failure_surfaces(tmp_path):
    fake = FakeClient([APITimeoutError(request=None)])
    with pytest.raises(APITimeoutError):
        make_client(tmp_path, fake, attempts=1).complete(
            [{"role": "user", "content": "hi"}], task="task1_client"
        )
    lines = [json.loads(line) for line in (tmp_path / "traces" / "task1_client.jsonl").read_text().splitlines()]
    assert any(line["status"] == "timeout" for line in lines)


def test_task2_parameter_effects_are_configurable_and_ten_prompts_exist(tmp_path):
    fake = FakeClient([response()] * 4)
    client = make_client(tmp_path, fake)
    for params in (
        {"temperature": 0.2}, {"temperature": 1.0},
        {"top_p": 0.5}, {"max_tokens": 16},
    ):
        client.complete([{"role": "user", "content": PROMPTS[0]}], **params)
    assert len(PROMPTS) == 10
    assert fake.completions.requests[1]["temperature"] == 1.0
    assert fake.completions.requests[2]["top_p"] == 0.5
    assert fake.completions.requests[3]["max_tokens"] == 16


def test_task2_invalid_parameter_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_client(tmp_path, FakeClient([])).complete(
            [{"role": "user", "content": "hi"}], top_p=0
        )


def test_task3_streaming_and_cancellation_close_stream(tmp_path):
    class FakeStream:
        closed = False

        def __iter__(self):
            for content in ("one ", "two ", "three"):
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=content))],
                    usage=None,
                )

        def close(self):
            self.closed = True

    stream = FakeStream()
    fake = FakeClient([stream])
    import threading
    cancel = threading.Event()
    client = make_client(tmp_path, fake)
    chunks = []
    for chunk in client.stream([{"role": "user", "content": "hi"}], cancel=cancel):
        chunks.append(chunk)
        if len(chunks) == 1:
            cancel.set()
    assert chunks == ["one "]
    assert stream.closed


def test_task3_retries_transient_error_before_stream_starts(tmp_path):
    rate_limit = RateLimitError(
        "busy",
        response=httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com")),
        body=None,
    )
    stream = iter([SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content="ready"))], usage=None
    )])
    fake = FakeClient([rate_limit, stream])
    chunks = list(make_client(tmp_path, fake).stream(
        [{"role": "user", "content": "hi"}], task="task3_streaming"
    ))
    assert chunks == ["ready"]
    assert len(fake.completions.requests) == 2


def test_task3_invalid_stream_chunk_is_quarantined(tmp_path):
    fake = FakeClient([iter([SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=""))], usage=None
    )])])
    with pytest.raises(InvalidModelOutput):
        list(make_client(tmp_path, fake).stream([{"role": "user", "content": "hi"}]))


def test_task3_stream_can_be_closed_by_consumer(tmp_path):
    class FakeStream:
        closed = False

        def __iter__(self):
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="chunk"))],
                usage=None,
            )
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="next"))],
                usage=None,
            )

        def close(self):
            self.closed = True

    upstream = FakeStream()
    client = make_client(tmp_path, FakeClient([upstream]))
    iterator = client.stream([{"role": "user", "content": "hi"}])
    assert next(iterator) == "chunk"
    iterator.close()
    assert upstream.closed
    row = json.loads((tmp_path / "traces" / "streaming.jsonl").read_text())
    assert row["status"] == "cancelled"


def test_task4_usage_cost_and_jsonl_ledger(tmp_path):
    result = make_client(tmp_path, FakeClient([response()])).complete(
        [{"role": "user", "content": "hi"}], task="task4_usage"
    )
    row = json.loads((tmp_path / "usage.jsonl").read_text())
    assert row["prompt_tokens"] == 5 and row["completion_tokens"] == 2
    assert row["cost_usd"] == result.cost_usd
    assert row["cost_usd"] > 0


def test_task4_token_budget_rejects_and_logs(tmp_path):
    client = make_client(tmp_path, FakeClient([]), token_budget=4)
    with pytest.raises(ClientLimitError):
        client.complete([{"role": "user", "content": "A long prompt that exceeds the budget"}])
    row = json.loads((tmp_path / "traces" / "client.jsonl").read_text())
    assert row["status"] == "budget_rejected"


def test_step_limit_is_hard_cap(tmp_path):
    fake = FakeClient([response()])
    client = make_client(tmp_path, fake, max_api_hops=1)
    client.complete([{"role": "user", "content": "first"}])
    with pytest.raises(ClientLimitError, match="API hop limit"):
        client.complete([{"role": "user", "content": "second"}])
    assert len(fake.completions.requests) == 1


def test_structured_output_uses_json_schema_and_quarantines_invalid_json(tmp_path):
    fake = FakeClient([response('{"answer": 42}'), response('{"answer": "wrong"}')])
    client = make_client(tmp_path, fake)
    schema = {
        "type": "object", "properties": {"answer": {"type": "integer"}},
        "required": ["answer"], "additionalProperties": False,
    }
    result = client.complete_json(
        [{"role": "user", "content": "answer"}], schema, task="structured"
    )
    assert json.loads(result.text)["answer"] == 42
    assert fake.completions.requests[0]["response_format"]["type"] == "json_schema"
    with pytest.raises(InvalidModelOutput):
        client.complete_json(
            [{"role": "user", "content": "answer"}], schema, task="structured"
        )


def test_task5_policy_and_invalid_label(tmp_path):
    assert route_model("cheap") == "gpt-4o-mini"
    assert route_model("hard") == "gpt-4o"
    with pytest.raises(ValueError):
        route_model("unknown")


def test_task5_model_selection_is_used_for_actual_request(tmp_path):
    fake = FakeClient([response()])
    make_client(tmp_path, fake).complete(
        [{"role": "user", "content": "simple"}], model=route_model("cheap")
    )
    assert fake.completions.requests[0]["model"] == "gpt-4o-mini"


def test_invalid_completion_is_quarantined_not_returned(tmp_path):
    fake = FakeClient([response("   ")])
    with pytest.raises(InvalidModelOutput):
        make_client(tmp_path, fake).complete(
            [{"role": "user", "content": "hi"}], task="validation"
        )
    row = json.loads((tmp_path / "traces" / "validation.jsonl").read_text())
    assert row["status"] == "quarantined"
