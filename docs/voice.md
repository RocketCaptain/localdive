# Voice

localdive uses [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) for speech recognition, voice activity detection and speech synthesis. [sounddevice](https://python-sounddevice.readthedocs.io/) handles microphone input and playback through PortAudio. Processing runs on your machine.

The `localdive[all]` installation includes the voice extra. The manual extra is `localdive[voice]` when you build a smaller installation.

## Listening modes

Always-listening mode is the default. Silero VAD segments complete utterances while the microphone stays open, including while localdive acts or speaks. Push-to-talk and microphone-off modes are available through configuration or `localdive up --listen`.

| Action | Windows and Linux | macOS |
|---|---|---|
| Talk or mute control | Ctrl+Alt+Space | Ctrl+Option+Space |
| Open the text box | Ctrl+Alt+L | Ctrl+Alt+L |
| Stop | Escape twice within 600 ms | Escape twice within 600 ms |

In push-to-talk mode, hold the talk key, speak, then release it. The default recorder captures mono float32 audio at 16 kHz.

Start the desktop interface with:

```sh
localdive up
```

## Speech recognition

The voice registry includes these STT choices:

| Registry key | Model | Size | Languages | License |
|---|---|---|---|---|
| `stt-moonshine-tiny-en` | Moonshine tiny, quantized | 28 MB | English (default) | MIT |
| `stt-whisper-tiny` | Whisper tiny, int8 (light multilingual) | 111 MB | 99 languages | MIT |
| `stt-whisper-base` | Whisper base, int8 (accurate 99-language fallback) | 198 MB | 99 languages | MIT |
| `stt-parakeet-tdt-0.6b-v3` | Parakeet TDT 0.6B v3, int8 (accurate European) | 466 MB | 25 European languages | CC-BY-4.0 |
| `stt-gigaam-v4` | GigaAM v4 transducer, int8 | 159 MB | Russian and English | MIT |
| `stt-sense-voice` | SenseVoice small, int8 | 155 MB | Chinese, English, Japanese, Korean and Cantonese | Custom; see the FunAudioLLM/SenseVoiceSmall model card |

Setting the single `language` key in `config.toml` (for example `language = "de"`, `language = "tr"` or `language = "fr"`) selects matching multilingual speech models automatically:

- **Light (`tiny` profile or `listen.model = "light"`):** `stt-whisper-tiny` (111 MB, MIT, 99 languages).
- **Accurate (`balanced`/`max`/`hermes` or `listen.model = "accurate"`):** `stt-parakeet-tdt-0.6b-v3` (466 MB, CC-BY-4.0) for the 25 European languages it covers, `stt-sense-voice` for Chinese/Cantonese, and `stt-whisper-base` (198 MB, MIT) for all other languages such as Turkish, Arabic or Hindi.

When `language` is empty or `en`, localdive keeps the fast English default (`stt-moonshine-tiny-en`). You can always override it with any explicit registry key in `listen.model` (for example `stt-gigaam-v4`). Partial results decode the accumulated audio again.

Profile metadata in `src/localdive/models.toml` also records the multilingual preset defaults and the exact profile tags listed in [models](models.md).

### Reuse Hex (optional)

With Hex running and its local API v2 enabled, set `[stt]` with
`engine = "hex"`. LocalDive discovers Hex's authenticated loopback service
and sends completed utterances to its existing English Parakeet model.
No duplicate STT weights are downloaded. Silero VAD and the microphone
package are still required. Credentials stay on the device and are reread
when Hex restarts. Set `engine = "sherpa-onnx"` to return to built-in STT.

## Spoken replies

| Registry key | Model | Size | Languages | License |
|---|---|---|---|---|
| `tts-kokoro-en` | Kokoro v0.19, int8, 11 voices | 98 MB | English (default) | Apache-2.0 |
| `tts-piper-amy` | Piper amy, low quality, int8 | 20 MB | English (light) | MIT (package); see model card for dataset |
| `tts-supertonic-3` | Supertonic 3, int8, 10 voices (`F1`–`F5`, `M1`–`M5`) | 123 MB | 31 languages (matching multilingual default) | OpenRAIL-M |

When `language` is set to a non-English language supported by Supertonic 3 (including German, Turkish, French, Spanish, Italian, Portuguese, Dutch, Polish, Russian, Arabic, Hindi, Japanese and Korean), localdive selects `tts-supertonic-3` automatically without needing external phonemizers or lexicons. With `language = "auto"`, localdive keeps English Kokoro TTS unless you set `reply.model = "multilingual"` explicitly. Note that while Supertonic-3's sample code is MIT, the model weights are licensed under BigScience Open RAIL-M (which carries use restrictions; see the model card's `LICENSE`). Set `reply.model` (or `reply.voice_name`, such as `"M1"` or `"F2"`) to override the voice explicitly.

Sherpa-onnx speech synthesis starts playback as chunks arrive. A stop interrupts the current sentence and clears queued speech.

## VoxCPM

OpenBMB's [VoxCPM](https://github.com/OpenBMB/VoxCPM) is an Apache-2.0 speech engine with multilingual synthesis and voice cloning. It needs PyTorch and runs best on a GPU or Apple Silicon. The default model is `openbmb/VoxCPM2`.

Install the voice and VoxCPM extras:

```sh
uv tool install "localdive[voice,voxcpm] @ git+https://github.com/EschatiaLabs/localdive"
```

Select VoxCPM in `config.toml`:

```toml
[tts]
engine = "voxcpm"
model = "openbmb/VoxCPM2"
cfg_value = 2.0
inference_timesteps = 10
normalize = false
```

For continuation-style voice cloning, add `prompt_wav = "/path/to/speaker.wav"` and the exact `prompt_text` transcript. VoxCPM2 also accepts `reference_wav` for reference-only cloning. The other generation settings are `min_len`, `max_len`, `denoise`, `retry_badcase`, `retry_badcase_max_times` and `retry_badcase_ratio_threshold`. Set `denoise = true` to load and use the denoiser for prompt or reference audio.

The first use downloads the model weights. VoxCPM generates a complete waveform before playback, and stop interrupts playback.

## Interruption and echo handling

Speech can interrupt reply audio while the microphone stays open. A stop word cancels the current task. Any other utterance cancels it and starts a correction with the previous request as context.

There is no acoustic echo cancellation. Automatic barge-in uses a higher VAD threshold during TTS and drops transcripts that closely match the sentence being played. Use headphones for reliable hands-free interruption. See [duplex sessions](duplex.md) for settings, event order and current limits.

## Model downloads and cache

Download the speech models before the first use:

```sh
localdive models pull voice
```

The command downloads only what is missing for the configured voices. Archives and data files are checked against published SHA-256 values before use. Models are stored below the `localdive/models` directory in the platformdirs user cache.

The registry includes the English lexicon and text normalization data required by Kokoro and Piper. Downloads resume from partial files where possible, and a checksum mismatch rejects the asset.

## Check audio support

```sh
localdive doctor --voice
```

The voice checks report missing voice extras, missing speech models, the microphones and a measured audio round trip. On macOS, grant **System Settings > Privacy & Security > Microphone** to the host app. On other systems, check the selected microphone and PortAudio installation when the doctor reports an audio-device error.

No microphone permission is needed for typed tasks. The MCP tools `say` and `listen` need the voice extra and the speech models on the same machine.
