import io
import json
import wave

import httpx
import numpy as np
import pytest

from localdive.voice.hex import HexSTT
from localdive.voice.setup import VoiceSetup
from localdive.voice.stt import STTError


def test_loopback_and_utterance(tmp_path):
    path = tmp_path / "api.json"
    path.write_text(json.dumps({"port": 12345, "token": "fake-test-token", "apiVersion": 2}))
    calls = []

    def respond(request):
        calls.append(request)
        assert request.url.host == "127.0.0.1"
        assert request.headers["authorization"] == "Bearer fake-test-token"
        if request.url.path == "/health":
            return httpx.Response(200, json={"apiVersion": 2})
        assert request.url.params["model"] == "parakeet_unified_en"
        with wave.open(io.BytesIO(request.content), "rb") as wav:
            assert wav.getframerate() == 16000
            assert wav.getnchannels() == 1
            assert wav.getnframes() == 1024
        return httpx.Response(200, json={"transcript": "Hello."})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        stt = HexSTT(path, client=client)
        stt.probe()
        utterance = stt.begin()
        assert utterance.feed(np.zeros(512)) == ""
        assert utterance.feed(np.zeros(512)) == ""
        assert utterance.text() == "Hello."
        assert utterance.text() == "Hello."
        assert len(calls) == 2


def test_retry_and_auth_refresh(tmp_path, monkeypatch):
    path = tmp_path / "api.json"

    def write(token):
        path.write_text(json.dumps({"port": 1234, "token": token, "apiVersion": 2}))

    write("initial")
    monkeypatch.setattr("localdive.voice.hex.time.sleep", lambda _: None)
    calls = []

    def respond(request):
        calls.append(request.headers["authorization"])
        if len(calls) == 1:
            write("replacement")
            return httpx.Response(502)
        return httpx.Response(200, json={"transcript": "Ready"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert HexSTT(path, client=client).transcribe(np.zeros(512), 16000) == "Ready"
    assert calls == ["Bearer initial", "Bearer replacement"]


def test_bad_discovery(tmp_path):
    path = tmp_path / "api.json"
    path.write_text('{"port":"https://outside.test","token":"secret","apiVersion":2}')
    with pytest.raises(STTError, match="Open Hex"):
        HexSTT(path).probe()


def test_hex_uses_only_vad_for_listening():
    assert VoiceSetup({"stt": {"engine": "hex"}})._models(["listen"]) == ["vad-silero"]
    assert VoiceSetup({})._models(["listen"]) == ["stt-moonshine-tiny-en", "vad-silero"]
