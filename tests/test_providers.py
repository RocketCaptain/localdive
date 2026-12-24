import json
import threading
from typing import Any

import httpx
import pytest
from PIL import Image

from localdive.interfaces import ModelError
from localdive.providers import make_brain
from localdive.providers.detect import detect_runtimes
from localdive.providers.ollama import OllamaClient
from localdive.providers.openai_compat import (
    OpenAICompatBrain,
    ProviderError,
    parse_tool_call,
    vision_message,
)


class FakeServer:
    """An OpenAI-compatible server that can refuse request fields."""

    def __init__(self, *, refuse: tuple[str, ...] = (), message: dict[str, Any] | None = None):
        self.refuse = refuse
        self.message = message or {"content": "Hello"}
        self.chats: list[dict[str, Any]] = []
        self.timeouts: list[dict[str, float]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/chat/completions":
            return httpx.Response(404, json={"error": "Unexpected endpoint"})
        body = json.loads(request.content)
        self.chats.append(body)
        self.timeouts.append(request.extensions["timeout"])
        for name in self.refuse:
            if name in body:
                return httpx.Response(400, json={"error": f"Unrecognized key: {name}"})
        return httpx.Response(200, json={"choices": [{"message": self.message}]})

    def brain(self, **kwargs: Any) -> OpenAICompatBrain:
        transport = httpx.MockTransport(self)
        return OpenAICompatBrain(
            "http://127.0.0.1:1234", "test-model", transport=transport, **kwargs
        )


USER = [{"role": "user", "content": "Hi"}]
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}}


def test_openai_compat_sends_images_and_tools() -> None:
    call = {"id": "1", "function": {"name": "click", "arguments": '{"target":"OK"}'}}
    server = FakeServer(message={"content": None, "tool_calls": [call]})
    message = vision_message("Find OK", Image.new("RGB", (2, 2), "white"))
    reply = server.brain().step(
        [message], [{"type": "function", "function": {"name": "click"}}], max_tokens=64
    )

    seen = server.chats[-1]
    assert seen["model"] == "test-model"
    assert seen["tool_choice"] == "auto"
    assert seen["temperature"] == 0
    assert seen["max_tokens"] == 64
    image_url = seen["messages"][0]["content"][1]["image_url"]["url"]
    assert image_url.startswith("data:image/png;base64,")
    assert parse_tool_call(reply.tool_calls[0]) == ("click", {"target": "OK"})


def test_openai_compat_turns_reasoning_off_for_every_server() -> None:
    server = FakeServer(message={"content": "<think>\nhm\n</think>\nHello"})

    assert server.brain().step(USER, []).content == "Hello"
    assert server.chats[-1]["reasoning_effort"] == "none"
    assert server.chats[-1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert server.chats[-1]["enable_thinking"] is False


def test_openai_compat_remembers_a_refused_field() -> None:
    server = FakeServer(refuse=("chat_template_kwargs", "enable_thinking"))
    brain = server.brain()

    assert brain.step(USER, []).content == "Hello"
    before = len(server.chats)
    brain.step(USER, [])

    assert len(server.chats) == before + 1
    assert "chat_template_kwargs" not in server.chats[-1]
    assert server.chats[-1]["reasoning_effort"] == "none"


def test_openai_compat_accepts_provider_required_reasoning() -> None:
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(400, json={"error": {
                "message": "Adaptive thinking required; reasoning effort none is not allowed"
            }})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Ready"}}]})

    brain = OpenAICompatBrain(
        "https://example.test/v1", "model", transport=httpx.MockTransport(handler)
    )
    assert brain.step(USER, []).content == "Ready"
    assert "reasoning_effort" in requests[0]
    assert "reasoning_effort" not in requests[-1]
    before = len(requests)
    assert brain.step(USER, []).content == "Ready"
    assert len(requests) == before + 1
    assert "reasoning_effort" not in requests[-1]


def test_openai_compat_schema_and_its_fallback() -> None:
    answer = {"content": '```json\n{"a": "b"}\n```'}
    server = FakeServer(message=answer)
    assert server.brain().step(USER, [], schema=SCHEMA).content == '{"a": "b"}'
    assert server.chats[-1]["response_format"]["json_schema"]["schema"] == SCHEMA

    server = FakeServer(message=answer, refuse=("response_format",))
    assert server.brain().step(USER, [], schema=SCHEMA).content == '{"a": "b"}'
    assert "response_format" not in server.chats[-1]
    assert json.dumps(SCHEMA) in server.chats[-1]["messages"][0]["content"]

    with pytest.raises(ModelError) as error:
        FakeServer().brain().step(USER, [], schema=SCHEMA)
    assert error.value.kind == "invalid"


def test_openai_compat_loading_has_its_own_limit_and_is_reported() -> None:
    server = FakeServer()
    events: list[dict[str, Any]] = []
    brain = server.brain(role="eyes", timeout=20, load_timeout=300, on_event=events.append)

    brain.step(USER, [])
    brain.step(USER, [])

    assert [limit["read"] for limit in server.timeouts] == [300, 20, 20]
    assert all(limit["connect"] == 5 for limit in server.timeouts)
    assert [(e["role"], e["phase"]) for e in events] == [
        ("eyes", "loading"),
        ("eyes", "ready"),
        ("eyes", "call"),
        ("eyes", "call"),
    ]


def test_lmstudio_loads_the_model_with_the_needed_context_once() -> None:
    loads: list[dict[str, Any]] = []
    server = FakeServer()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/models":
            models = [
                {"key": "test-model", "loaded_instances": [{"id": "x"}] if loads else []},
                {"key": "other", "loaded_instances": []},
            ]
            return httpx.Response(200, json={"models": models})
        if request.url.path == "/api/v1/models/load":
            loads.append(json.loads(request.content))
            return httpx.Response(200, json={"status": "loaded"})
        return server(request)

    for _ in range(2):
        OpenAICompatBrain(
            "http://127.0.0.1:1234/v1",
            "test-model",
            context=4096,
            transport=httpx.MockTransport(handler),
        ).step(USER, [])

    assert loads == [{"model": "test-model", "context_length": 4096}]


def test_openai_compat_errors_have_a_kind_and_a_fix() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    def missing(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "served-model"}]})
        error = {"message": "The model `test-model` does not exist.", "code": 404}
        return httpx.Response(404, json={"error": error})

    def brain(handler: Any) -> OpenAICompatBrain:
        return OpenAICompatBrain(
            "http://127.0.0.1:9999/v1", "test-model", transport=httpx.MockTransport(handler)
        )

    with pytest.raises(ProviderError, match="Cannot connect") as error:
        brain(down).step([], [])
    assert error.value.kind == "unreachable"
    with pytest.raises(ProviderError, match="does not have test-model") as error:
        brain(missing).step([], [])
    assert error.value.kind == "missing"
    assert "served-model" in error.value.fix


def test_openai_compat_streams_text_deltas() -> None:
    seen: list[dict[str, Any]] = []
    server = FakeServer()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or "{}")
        if not body.get("stream"):
            return server(request)
        seen.append(body)
        lines = (
            'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" there"}}]}\n\n'
            'data: {"choices":[],"usage":{}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=lines)

    brain = OpenAICompatBrain(
        "http://127.0.0.1:1234/v1", "test-model", transport=httpx.MockTransport(handler)
    )

    assert list(brain.stream(USER, [])) == ["Hello", " there"]
    assert seen[0]["reasoning_effort"] == "none"


def test_detect_runtimes_and_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 11434:
            return httpx.Response(200, json={"models": [{"name": "eyes:latest"}]})
        if request.url.port == 1234:
            return httpx.Response(200, json={"data": [{"id": "brain"}]})
        raise httpx.ConnectError("down", request=request)

    found = detect_runtimes(transport=httpx.MockTransport(handler))

    assert [(item.runtime, item.models) for item in found] == [
        ("ollama", ["eyes:latest"]),
        ("lmstudio", ["brain"]),
    ]
    assert all(item.base_url.startswith("http://127.0.0.1:") for item in found)


def test_ollama_list_and_pull_progress() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "eyes:latest"}]})
        assert json.loads(request.content)["model"] == "eyes:latest"
        lines = b'{"status":"downloading","completed":5}\n{"status":"success"}\n'
        return httpx.Response(200, content=lines)

    client = OllamaClient(transport=httpx.MockTransport(handler))
    updates: list[dict[str, Any]] = []

    assert client.list_models() == ["eyes:latest"]
    client.pull("eyes:latest", updates.append)
    assert updates == [
        {"status": "downloading", "completed": 5},
        {"status": "success"},
    ]


def test_ollama_pull_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"error":"model unavailable"}\n')

    client = OllamaClient(transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderError, match="model unavailable"):
        client.pull("missing")


def test_detect_shared_port_once_and_continue_to_vllm() -> None:
    ports: list[int | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ports.append(request.url.port)
        if request.url.port == 8080:
            return httpx.Response(200, json={"data": [{"id": "local"}]})
        if request.url.port == 8000:
            return httpx.Response(200, json={"data": [{"id": "first"}, {"id": "second"}]})
        raise httpx.ConnectError("offline", request=request)

    found = detect_runtimes(transport=httpx.MockTransport(handler))

    assert ports.count(8080) == 1
    assert [(item.runtime, item.base_url, item.models) for item in found] == [
        ("llama.cpp", "http://127.0.0.1:8080/v1", ["local"]),
        ("vllm", "http://127.0.0.1:8000/v1", ["first", "second"]),
    ]


@pytest.mark.parametrize(
    ("status", "answer", "runtime", "models"),
    [
        (200, {"data": [{"id": "/m/a.gguf", "owned_by": "llamacpp"}]}, "llama.cpp", ["/m/a.gguf"]),
        (503, {"error": {"message": "Loading model", "code": 503}}, "llama.cpp", []),
        (200, {"data": [{"id": "org/a-4bit", "loaded": True}]}, "mlx-vlm", ["org/a-4bit"]),
        (200, {"data": []}, "mlx-vlm", []),
        (200, {"status": "some other program"}, None, []),
    ],
)
def test_the_two_servers_on_port_8080_are_told_apart(
    status: int, answer: dict[str, Any], runtime: str | None, models: list[str]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8080:
            return httpx.Response(status, json=answer)
        raise httpx.ConnectError("offline", request=request)

    found = detect_runtimes(transport=httpx.MockTransport(handler))

    assert [(item.runtime, item.models) for item in found] == (
        [(runtime, models)] if runtime else []
    )


def test_all_ports_are_asked_at_the_same_time() -> None:
    together = threading.Barrier(4, timeout=5)

    def handler(request: httpx.Request) -> httpx.Response:
        together.wait()
        raise httpx.ConnectError("offline", request=request)

    assert detect_runtimes(transport=httpx.MockTransport(handler)) == []
    assert not together.broken


@pytest.mark.parametrize("runtime", ["ollama", "lmstudio"])
def test_an_address_works_without_http_in_front(runtime: str) -> None:
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(f"{request.url.scheme}://{request.url.netloc.decode()}")
        raise httpx.ConnectError("down", request=request)

    settings = {"runtime": runtime, "model": "a", "base_url": "192.0.2.7:1234"}
    with pytest.raises(ProviderError) as caught:
        make_brain(settings, transport=httpx.MockTransport(handler)).step([], [])

    assert caught.value.kind == "unreachable"
    assert hosts == ["http://192.0.2.7:1234"]


def test_ollama_brain_forwards_optional_num_gpu() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(
                200, json={"models": [{"name": "m:latest", "context_length": 4096}]}
            )
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "ok"}})

    brain_default = make_brain(
        {"runtime": "ollama", "model": "m", "context": 4096},
        transport=httpx.MockTransport(handler),
    )
    brain_default.step([{"role": "user", "content": "hi"}], [])
    assert "num_gpu" not in seen[-1]["options"]

    brain_cpu = make_brain(
        {"runtime": "ollama", "model": "m", "context": 4096, "num_gpu": 0},
        transport=httpx.MockTransport(handler),
    )
    brain_cpu.step([{"role": "user", "content": "hi"}], [])
    assert seen[-1]["options"]["num_gpu"] == 0
