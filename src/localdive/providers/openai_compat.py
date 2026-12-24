import base64
import json
import math
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from io import BytesIO
from typing import Any

import httpx
from PIL import Image

from localdive.config import redact_text
from localdive.interfaces import BrainReply, ModelError

ModelEvent = Callable[[dict[str, Any]], None]
CONNECT_TIMEOUT = 5.0
# Servers may unload a model that is not used, so after this pause loading gets its own limit again.
IDLE_SECONDS = 300.0


class ProviderError(ModelError):
    pass


def strip_reasoning(text: str) -> str:
    """Drop a reasoning block that a server left in the answer."""
    return text.rpartition("</think>")[2].strip()


def json_text(text: str) -> str:
    """Return the JSON object in an answer, also when the model wrapped it in other text."""
    start = text.index("{")
    _, length = json.JSONDecoder().raw_decode(text[start:])
    return text[start : start + length]


def token_table(logprobs: Any) -> dict[str, float]:
    """The first token's alternatives from any server's logprobs, empty when there are none."""
    if isinstance(logprobs, dict):
        logprobs = logprobs.get("content") or logprobs.get("top_logprobs")
    first = logprobs[0] if isinstance(logprobs, list) and logprobs else {}
    if "top_logprobs" not in first:  # The older completions format maps token to value.
        return {token: value for token, value in first.items() if isinstance(value, float)}
    return {entry["token"]: entry["logprob"] for entry in first["top_logprobs"] or []}


def _ask_for_json(messages: list[dict], response_format: dict[str, Any]) -> list[dict]:
    """Replace a schema the server does not know with an instruction."""
    schema = json.dumps(response_format["json_schema"]["schema"])
    text = f"Answer only with one JSON object that matches this schema: {schema}"
    return [{"role": "system", "content": text}, *messages]


def error_text(response: httpx.Response) -> str:
    """The message of an error answer. Servers put it in different places."""
    try:
        data = response.json()
        error = data.get("error") or data.get("detail") or data.get("message")
        return str(error["message"] if isinstance(error, dict) else error)
    except (ValueError, KeyError, AttributeError):
        return response.text[:300].strip()


def model_error(detail: str, model: str, role: str, status: str) -> ProviderError:
    """Turn the text of a failed model call into what happened and what to do."""
    lowered = detail.lower()
    if "context" in lowered and any(w in lowered for w in ("exceed", "length", "size", "window")):
        return ProviderError(
            f"The request is too long for {model}: {detail}",
            "unsupported",
            f"Load the model with a larger context, or set a larger context for the {role}.",
        )
    if "memory" in lowered:
        return ProviderError(
            f"{model} does not fit in memory: {detail}",
            "error",
            "Close other programs, or choose a smaller profile with 'localdive setup'.",
        )
    if "not support" in lowered or "image input" in lowered:
        return ProviderError(
            f"{model} cannot do this: {detail}",
            "unsupported",
            f"Choose another model for the {role}.",
        )
    return ProviderError(
        f"The model server returned {status}: {detail}",
        "error",
        "Update the server and try again. Its log has the details.",
    )


@contextmanager
def request_errors(server: str, doing: str, limit: float) -> Iterator[None]:
    """Turn connection problems and unusable answers into a ProviderError."""
    try:
        yield
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise ProviderError(
            f"Cannot connect to {server}.",
            "unreachable",
            "Start it, or set base_url if it runs on another address.",
        ) from exc
    except httpx.TimeoutException as exc:
        raise ProviderError(
            f"Waited longer than {limit:g} seconds for {server} while {doing}.",
            "timeout",
            "Close other programs that use a lot of memory, or choose a smaller profile with "
            "'localdive setup'.",
        ) from exc
    except (httpx.RequestError, httpx.InvalidURL) as exc:
        raise ProviderError(
            f"The connection to {server} broke while {doing}: {exc}",
            "unreachable",
            "Check that it is still running and try again.",
        ) from exc
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ProviderError(
            f"Got an unusable answer from {server} while {doing}: {exc}",
            "invalid",
            "Try again. If it repeats, check base_url and update the server.",
        ) from exc


def image_data_url(image: Image.Image) -> str:
    buffer = BytesIO()
    # compress_level=1 stays 100% lossless while cutting PNG CPU encode time ~40% on local runs.
    image.save(buffer, format="PNG", compress_level=1)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def vision_message(
    text: str,
    image: Image.Image,
    *,
    image_first: bool = False,
) -> dict[str, Any]:
    text_part = {"type": "text", "text": text}
    image_part = {"type": "image_url", "image_url": {"url": image_data_url(image)}}
    content = [image_part, text_part] if image_first else [text_part, image_part]
    return {"role": "user", "content": content}


# How each server is told to answer without reasoning, from its own documentation:
# LM Studio and vLLM read reasoning_effort, llama.cpp and vLLM read chat_template_kwargs and
# MLX-VLM reads enable_thinking.
_NO_REASONING: dict[str, Any] = {
    "reasoning_effort": "none",
    "chat_template_kwargs": {"enable_thinking": False},
    "enable_thinking": False,
}
_OPTIONAL = (*_NO_REASONING, "response_format", "logprobs", "top_logprobs", "seed")


class OpenAICompatBrain:
    """One model on LM Studio, llama.cpp, vLLM, MLX-VLM or any server with the same API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        role: str = "brain",
        api_key: str | None = None,
        secrets: Iterable[str] = (),
        vision: bool = True,
        context: int = 8192,
        timeout: float = 60.0,
        load_timeout: float = 600.0,
        on_event: ModelEvent | None = None,
        transport: httpx.BaseTransport | None = None,
        prefer_ipv4: bool = False,
    ) -> None:
        url = httpx.URL(base_url.rstrip("/"))
        self.base_url = str(url) if url.path.strip("/") else f"{str(url).rstrip('/')}/v1"
        self.model = model
        self.role = role
        self.vision = vision
        self.context = context
        self.timeout = timeout
        self.load_timeout = load_timeout
        self._on_event = on_event
        self._rejected: set[str] = set()
        self._last_answer = -math.inf
        self._secrets: list[str] = sorted(
            {
                s.strip()
                for s in ([api_key, *secrets] if api_key else secrets)
                if isinstance(s, str) and s.strip()
            },
            key=len,
            reverse=True,
        )
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        effective_transport = (
            transport
            if transport is not None
            else (httpx.HTTPTransport(local_address="0.0.0.0") if prefer_ipv4 else None)
        )
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT),
            headers=headers,
            transport=effective_transport,
        )

    def load(self) -> float:
        """Make the server load the model. Returns the seconds it took, 0 when it was ready."""
        if time.monotonic() - self._last_answer < IDLE_SECONDS:
            return 0.0
        self._emit("loading")
        started = time.monotonic()
        limit = httpx.Timeout(self.load_timeout, connect=CONNECT_TIMEOUT)
        with self._errors(f"loading {self.model}", self.load_timeout):
            self._load_in_lmstudio(limit)
            # Every server loads on demand, so the shortest possible answer proves it is ready.
            self._post(self._payload([{"role": "user", "content": "Hi"}], 1), limit)
        seconds = time.monotonic() - started
        self._emit("ready", seconds)
        return seconds

    def _load_in_lmstudio(self, limit: httpx.Timeout) -> None:
        """LM Studio loads on demand with its own context, so ask for the context we need."""
        host = (httpx.URL(self.base_url).host or "").lower()
        if host not in {"127.0.0.1", "localhost", "::1"}:
            return
        root = self.base_url.removesuffix("/v1")
        response = self._client.get(f"{root}/api/v1/models")
        if response.is_error or "json" not in response.headers.get("content-type", ""):
            return
        for entry in response.json().get("models", []):
            if entry.get("key") == self.model and not entry.get("loaded_instances"):
                body = {"model": self.model, "context_length": self.context}
                self._client.post(
                    f"{root}/api/v1/models/load", json=body, timeout=limit
                ).raise_for_status()

    def step(
        self,
        messages: list[dict],
        tools: list[dict],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> BrainReply:
        self.load()
        payload = self._payload(messages, max_tokens)
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            }
        started = time.monotonic()
        with self._errors(f"waiting for {self.model} to answer", self.timeout):
            data = self._post(payload)
            message = data["choices"][0]["message"]
            content = strip_reasoning(message.get("content") or "")
            if schema is not None:
                content = json_text(content)
            tool_calls = message.get("tool_calls") or []
            if not isinstance(tool_calls, list):
                raise TypeError("tool_calls is not a list")
        self._emit("call", time.monotonic() - started)
        return BrainReply(content=content or None, tool_calls=tool_calls, raw=data)

    def first_token(self, prompt: list[dict] | str) -> dict[str, float]:
        """Log probabilities of the likeliest first tokens, empty when the server has none.

        A string is sent as it is, without the chat template of the model.
        """
        self.load()
        started = time.monotonic()
        with self._errors(f"waiting for {self.model} to answer", self.timeout):
            if isinstance(prompt, str):
                body = {"model": self.model, "prompt": prompt, "temperature": 0}
                data = self._post({**body, "max_tokens": 1, "logprobs": 20}, path="completions")
            else:
                body = {"logprobs": True, "top_logprobs": 20}
                data = self._post({**self._payload(prompt, 1), **body})
            table = token_table(data["choices"][0].get("logprobs"))
        self._emit("call", time.monotonic() - started)
        return table

    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[str]:
        """Yield the text of the answer while it is written."""
        self.load()
        payload = {**self._payload(messages, None), "stream": True}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        started = time.monotonic()
        with (
            self._errors(f"waiting for {self.model} to answer", self.timeout),
            self._client.stream(
                "POST", f"{self.base_url}/chat/completions", json=payload
            ) as response,
        ):
            if response.is_error:
                response.read()
            response.raise_for_status()
            for line in response.iter_lines():
                raw = line.removeprefix("data:").strip()
                if not line.startswith("data:") or raw == "[DONE]":
                    continue
                choices = json.loads(raw).get("choices")
                if choices and (content := choices[0]["delta"].get("content")):
                    yield content
        self._emit("call", time.monotonic() - started)

    def _payload(self, messages: list[dict], max_tokens: int | None) -> dict[str, Any]:
        optional = {k: v for k, v in _NO_REASONING.items() if k not in self._rejected}
        return {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens or 1024,
            **optional,
        }

    def _post(
        self,
        payload: dict[str, Any],
        timeout: httpx.Timeout | None = None,
        path: str = "chat/completions",
    ) -> Any:
        """Send a request. A field the server names as unknown is left out from then on."""
        while True:
            for name in self._rejected & payload.keys():
                if name == "response_format":
                    payload["messages"] = _ask_for_json(payload["messages"], payload[name])
                del payload[name]
            response = self._client.post(
                f"{self.base_url}/{path}", json=payload, timeout=timeout or self._client.timeout
            )
            if response.status_code in (400, 422):
                # Compatible servers may describe request fields in prose instead of
                # using their JSON keys (for example, "reasoning effort").
                detail = error_text(response).lower().replace("-", "_").replace(" ", "_")
                refused = [k for k in _OPTIONAL if k in payload and k in detail]
                if refused:
                    self._rejected.update(refused)
                    continue
            response.raise_for_status()
            self._last_answer = time.monotonic()
            return response.json()

    def _emit(self, phase: str, seconds: float = 0.0) -> None:
        if self._on_event is not None:
            self._on_event(
                {"role": self.role, "model": self.model, "phase": phase, "seconds": seconds}
            )

    def _scrub(self, text: str) -> str:
        return redact_text(text, self._secrets) if self._secrets else text

    @contextmanager
    def _errors(self, doing: str, limit: float) -> Iterator[None]:
        try:
            with request_errors(f"the model server at {self.base_url}", doing, limit):
                try:
                    yield
                except httpx.HTTPStatusError as exc:
                    raise self._status_error(exc.response) from exc
        except ProviderError as err:
            if self._secrets:
                scrubbed_msg = self._scrub(str(err))
                scrubbed_fix = self._scrub(err.fix)
                if scrubbed_msg != str(err) or scrubbed_fix != err.fix:
                    raise ProviderError(scrubbed_msg, err.kind, scrubbed_fix) from err.__cause__
            raise

    def _status_error(self, response: httpx.Response) -> ProviderError:
        detail = self._scrub(error_text(response))
        lowered = detail.lower()
        status = response.status_code
        if status in (401, 403):
            return ProviderError(
                f"The model server at {self.base_url} wants an API key.",
                "error",
                f"Set api_key_env or api_key for the {self.role} in the configuration.",
            )
        if "model" in lowered and (status == 404 or "not found" in lowered):
            served = ", ".join(self._served()) or "no model"
            return ProviderError(
                f"The server at {self.base_url} does not have {self.model}: {detail}",
                "missing",
                f"It has {served}. Download the model there, or set one of these for the "
                f"{self.role}.",
            )
        if status == 404:
            return ProviderError(
                f"The server at {self.base_url} has no chat API.",
                "unreachable",
                "Check base_url. It usually ends in /v1.",
            )
        return model_error(detail, self.model, self.role, f"HTTP {status}")

    def _served(self) -> list[str]:
        try:
            data = self._client.get(f"{self.base_url}/models").json()["data"]
            return [str(entry["id"]) for entry in data]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return []

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OpenAICompatBrain":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def parse_tool_call(call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    function = call.get("function", {})
    name = function.get("name")
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(name, str) or not isinstance(arguments, dict):
        raise ValueError("Invalid tool call")
    return name, arguments
