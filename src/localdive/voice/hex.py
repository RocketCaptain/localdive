"""Hex speech recognition through its authenticated loopback API."""

from __future__ import annotations

import io
import json
import os
import sys
import time
import wave
from pathlib import Path

import httpx
import numpy as np

from localdive.voice.stt import STTError

MODEL = "parakeet_unified_en"


def discovery_path() -> Path:
    if sys.platform == "win32":
        root = Path(os.environ["APPDATA"])
    elif sys.platform == "darwin":
        root = Path.home() / "Library/Application Support"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return root / "hex/local-api.json"


class HexSTT:
    """No extra speech model, external bridge or remote audio transfer."""

    def __init__(self, path: Path | None = None, *, client: httpx.Client | None = None):
        self.path = path or discovery_path()
        self.client = client

    def _discover(self):
        try:
            with self.path.open("rb") as handle:
                payload = handle.read(8193)
            if len(payload) > 8192:
                raise ValueError
            data = json.loads(payload)
            port, token = data["port"], data["token"]
            if (
                type(port) is not int
                or not 0 < port < 65536
                or not isinstance(token, str)
                or not 0 < len(token) <= 4096
                or not token.isascii()
                or any(ord(c) < 33 or ord(c) > 126 for c in token)
                or str(data["apiVersion"]) != "2"
            ):
                raise ValueError
            return f"http://127.0.0.1:{port}", {"Authorization": "Bearer " + token}
        except (OSError, ValueError, KeyError, TypeError):
            raise STTError("Open Hex and enable its local API (version 2).") from None

    def _request(self, method, route, **kwargs):
        url, headers = self._discover()
        headers.update(kwargs.pop("headers", {}))
        client = self.client or httpx.Client(
            trust_env=False, follow_redirects=False, timeout=httpx.Timeout(10, connect=2)
        )
        try:
            with client.stream(method, url + route, headers=headers, **kwargs) as response:
                if response.status_code in (502, 503, 504):
                    return None
                if response.status_code != 200:
                    raise STTError(f"Hex returned HTTP {response.status_code}.")
                body = bytearray()
                for chunk in response.iter_bytes():
                    body.extend(chunk)
                    if len(body) > 1024 * 1024:
                        raise STTError("Hex response too large.")
                try:
                    result = json.loads(body)
                except ValueError:
                    raise STTError("Invalid Hex response.") from None
                if not isinstance(result, dict):
                    raise STTError("Invalid Hex response.")
                return result
        except httpx.TransportError:
            return None
        finally:
            if self.client is None:
                client.close()

    def probe(self):
        result = self._request("GET", "/health")
        if not result or str(result.get("apiVersion")) != "2":
            raise STTError("Hex's local API is not ready. Open Hex and check its speech setup.")

    def begin(self):
        return _HexUtterance(self)

    def transcribe(self, audio, sample_rate):
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not samples.size:
            return ""
        with io.BytesIO() as buffer:
            with wave.open(buffer, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
            content = buffer.getvalue()
        for attempt in range(2):
            result = self._request(
                "POST",
                "/transcriptions",
                params={"model": MODEL, "language": "en"},
                headers={"Content-Type": "audio/wav"},
                content=content,
            )
            if result is not None:
                text = result.get("transcript")
                if not isinstance(text, str):
                    raise STTError("Hex did not return a transcript.")
                return text.strip()
            if not attempt:
                time.sleep(0.25)
        raise STTError("Hex is temporarily unavailable. Try speaking again.")


class _HexUtterance:
    """Use completed utterances, not repeated HTTP calls for every audio block."""

    def __init__(self, recognizer):
        self.recognizer = recognizer
        self.audio = []
        self.transcript = ""
        self.decoded = 0

    def feed(self, samples):
        self.audio.append(samples.copy())
        return ""

    def text(self):
        if self.decoded != len(self.audio):
            self.transcript = self.recognizer.transcribe(np.concatenate(self.audio), 16000)
            self.decoded = len(self.audio)
        return self.transcript
