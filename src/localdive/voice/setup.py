"""Finds, downloads and loads the voice parts of localdive.

Nothing here imports sherpa-onnx or opens a device before a part is asked for, so localdive works
without the voice packages, without models, without a microphone and without a speaker.
"""

from __future__ import annotations

import importlib.util
import queue
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal, TypeVar

from localdive.config import resolve_voice
from localdive.report import INSTALL, describe_error
from localdive.voice import models
from localdive.voice.commands import fixed_request
from localdive.voice.echo import EchoFilter

Part = Literal["listen", "reply"]
OnModel = Callable[[dict[str, Any]], None]
OnEvent = Callable[[str, Any], None]
Loaded = TypeVar("Loaded")

PULL = "Run 'localdive models pull voice' to get them."


class VoiceUnavailable(RuntimeError):
    """A voice part cannot work. The message says why and what the user can do.

    code is voice_package, voice_models (missing), voice_download (failed), voice_broken,
    microphone or speaker. values holds the parts of the message that a translation needs.
    """

    def __init__(self, code: str, message: str, **values: object) -> None:
        super().__init__(message)
        self.code = code
        self.values = values


def _ignore(event: dict[str, Any]) -> None:
    pass


class VoiceSetup:
    """The voice parts for one configuration. Each part is loaded once and then kept."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._listen: dict[str, Any] = config.get("listen", {})
        self._reply: dict[str, Any] = config.get("reply", {})
        self._engine: dict[str, Any] = config.get("tts", {})
        self._echo = EchoFilter()
        self._parts: dict[str, Any] = {}
        self._lock = threading.Lock()

    def missing(self, parts: Sequence[Part] = ("listen", "reply")) -> list[models.ModelInfo]:
        """The models that have to be downloaded first."""
        for package in self._packages(parts):
            if importlib.util.find_spec(package) is None:
                raise VoiceUnavailable(
                    "voice_package",
                    f"The voice package {package} is not installed. Install localdive with the "
                    f"voice extra: {INSTALL}",
                    package=package,
                    link=INSTALL,
                )
        return models.missing(self._models(parts))

    def require(self, parts: Sequence[Part]) -> None:
        """Raise when something is missing, with the names and the command that gets it."""
        missing = self.missing(parts)
        if missing:
            names = ", ".join(info.name for info in missing)
            raise VoiceUnavailable(
                "voice_models", f"The speech models are missing: {names}. {PULL}", models=names
            )

    def download(
        self, parts: Sequence[Part] = ("listen", "reply"), on_model: OnModel = _ignore
    ) -> None:
        """Get the missing models. on_model reports the bytes of each one."""
        for info in self.missing(parts):
            role = "listen" if info.kind in {"stt", "vad"} else "reply"
            event = {"role": role, "model": info.name}

            def progress(
                key: str, done: int, total: int | None, event: dict[str, Any] = event
            ) -> None:
                on_model({**event, "phase": "download", "done": done, "total": total})
                if done == total:
                    on_model({**event, "phase": "unpacking"})

            try:
                models.ensure_model(info.key, progress=progress)
            except (models.ModelError, OSError) as error:
                on_model({**event, "phase": "failed"})
                raise VoiceUnavailable(
                    "voice_download",
                    f"{info.name} could not be downloaded: {describe_error(error)}. Check the "
                    "connection and the free disk space, then try again.",
                    models=info.name,
                    reason=describe_error(error),
                ) from error

    def listener(self, on_event: OnEvent, on_model: OnModel = _ignore, hands_free: bool = True):
        """Open the microphone. See voice/listener.py for the events."""
        self.require(["listen"])
        from localdive.voice.audio import AudioError
        from localdive.voice.listener import Listener, Sentences

        recognizer, detector = self._part("listen", self._load_recognizer, on_model)
        detector.reset()
        sentences = Sentences(
            recognizer,
            detector,
            on_event,
            hands_free=hands_free,
            complete=lambda text: fixed_request(text) is not None,
        )
        try:
            return Listener(
                sentences, on_event, self._echo, device=self._listen.get("input_device")
            )
        except AudioError as error:
            raise microphone_unavailable(describe_error(error)) from error

    def speaker(self, on_model: OnModel = _ignore):
        """The voice of localdive, with speak(text) and stop()."""
        self.require(["reply"])
        return self._part("reply", self._load_speaker, on_model)

    def hear(self, seconds: float) -> str:
        """Wait up to ``seconds`` for the user to say something and return the whole sentence."""
        events: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        listener = self.listener(lambda kind, value: events.put((kind, value)))
        deadline = time.monotonic() + seconds
        speaking = False
        try:
            while speaking or time.monotonic() < deadline:
                try:
                    kind, value = events.get(timeout=0.2)
                except queue.Empty:
                    continue
                if kind == "start":
                    speaking = True
                elif kind == "microphone" and value:
                    raise microphone_unavailable(value)
                elif kind == "final":
                    if value:
                        return value
                    speaking = False
            return ""
        finally:
            listener.close()

    def _packages(self, parts: Sequence[Part]) -> list[str]:
        packages = ["sounddevice"]
        if "listen" in parts or not self._voxcpm:
            packages.append("sherpa_onnx")
        if "reply" in parts and self._voxcpm:
            packages.append("voxcpm")
        return packages

    @property
    def _hex(self) -> bool:
        return self._config.get("stt", {}).get("engine") == "hex"

    @property
    def _voxcpm(self) -> bool:
        return self._engine.get("engine") == "voxcpm"

    def _resolved_voice(self) -> dict[str, str]:
        return resolve_voice(self._config)

    def _models(self, parts: Sequence[Part]) -> list[str]:
        resolved = self._resolved_voice()
        keys = []
        if "listen" in parts:
            if not self._hex:
                keys.append(resolved["stt"])
            keys.append(models.DEFAULT_VAD)
        if "reply" in parts and not self._voxcpm:
            keys.append(resolved["tts"])
        return keys

    def _part(self, part: Part, load: Callable[[], Loaded], on_model: OnModel) -> Loaded:
        with self._lock:
            if part not in self._parts:
                keys = self._models([part])
                name = (
                    "Hex Parakeet"
                    if part == "listen" and self._hex
                    else models.get(keys[0]).name
                    if keys
                    else "VoxCPM"
                )
                event = {"role": part, "model": name}
                on_model({**event, "phase": "loading"})
                started = time.monotonic()
                try:
                    self._parts[part] = load()
                except Exception as error:
                    on_model({**event, "phase": "failed"})
                    if part == "listen" and self._hex:
                        raise VoiceUnavailable(
                            "hex_unavailable", f"Hex Parakeet: {describe_error(error)}"
                        ) from error
                    raise VoiceUnavailable(
                        "voice_broken",
                        f"{event['model']} does not load: {describe_error(error)}. Delete "
                        f"{models.cache_root()} and get the speech models again with "
                        "'localdive models pull voice'.",
                        models=event["model"],
                        reason=describe_error(error),
                        folder=str(models.cache_root()),
                    ) from error
                seconds = round(time.monotonic() - started, 1)
                on_model({**event, "phase": "ready", "seconds": seconds})
            return self._parts[part]

    def _load_recognizer(self):
        from localdive.voice.stt import load_stt
        from localdive.voice.vad import SpeechDetector

        resolved = self._resolved_voice()
        if self._hex:
            from localdive.voice.hex import HexSTT

            recognizer = HexSTT()
            recognizer.probe()
            return recognizer, SpeechDetector(models.ensure_model(models.DEFAULT_VAD))
        return (
            load_stt(
                resolved["stt"],
                language=resolved["language"],
                partial_interval=float(self._listen.get("partial_interval", 0.6)),
            ),
            SpeechDetector(models.ensure_model(models.DEFAULT_VAD)),
        )

    def _load_speaker(self):
        from localdive.voice.audio import AudioPlayer
        from localdive.voice.tts import make_tts

        resolved = self._resolved_voice()
        return make_tts(
            self._engine,
            key=resolved["tts"],
            voice=self._reply.get("voice_name") or None,
            language=resolved["language"],
            player=AudioPlayer(self._reply.get("output_device"), self._echo.played),
        )


def microphone_unavailable(reason: str) -> VoiceUnavailable:
    fix = "Connect a microphone and check it in the sound settings."
    if sys.platform == "darwin":
        fix = (
            "Connect a microphone, and allow it for the app that runs localdive in System "
            "Settings > Privacy & Security > Microphone."
        )
    elif sys.platform == "win32":
        fix = (
            "Connect a microphone, and let desktop apps use it in Settings > Privacy & security > "
            "Microphone."
        )
    return VoiceUnavailable(
        "microphone", f"localdive cannot use the microphone: {reason}. {fix}", reason=reason
    )
