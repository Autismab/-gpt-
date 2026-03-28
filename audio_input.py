from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional
import time
import wave

import audioop

import sounddevice as sd


TARGET_SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2
CHANNELS = 1


@dataclass
class AudioFrame:
    pcm16: bytes
    sample_rate: int
    timestamp_s: float
    duration_ms: int


@dataclass
class AudioInputConfig:
    sample_rate: int = TARGET_SAMPLE_RATE
    frame_ms: int = 30
    channels: int = CHANNELS
    device: Optional[int | str] = None
    wav_path: Optional[Path] = None

    @property
    def bytes_per_frame(self) -> int:
        samples = int(self.sample_rate * self.frame_ms / 1000)
        return samples * SAMPLE_WIDTH * self.channels


class WavAudioSource:
    def __init__(self, config: AudioInputConfig) -> None:
        if config.wav_path is None:
            raise ValueError("wav_path is required for WavAudioSource")
        self.config = config
        self._wav_path = Path(config.wav_path)

    def frames(self) -> Iterator[AudioFrame]:
        with wave.open(str(self._wav_path), "rb") as wf:
            source_rate = wf.getframerate()
            source_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            if sample_width != SAMPLE_WIDTH:
                raise ValueError(f"Only 16-bit WAV is supported, got sample width {sample_width}")

            chunk_samples = int(source_rate * self.config.frame_ms / 1000)
            state = None
            timestamp_s = 0.0

            while True:
                chunk = wf.readframes(chunk_samples)
                if not chunk:
                    break

                mono_pcm = _to_mono(chunk, sample_width, source_channels)
                if source_rate != self.config.sample_rate:
                    mono_pcm, state = audioop.ratecv(
                        mono_pcm,
                        SAMPLE_WIDTH,
                        CHANNELS,
                        source_rate,
                        self.config.sample_rate,
                        state,
                    )

                if not mono_pcm:
                    continue

                duration_ms = int(len(mono_pcm) / (SAMPLE_WIDTH * self.config.sample_rate) * 1000)
                frame = AudioFrame(
                    pcm16=mono_pcm,
                    sample_rate=self.config.sample_rate,
                    timestamp_s=timestamp_s,
                    duration_ms=duration_ms,
                )
                yield frame
                timestamp_s += duration_ms / 1000.0


class MicrophoneAudioSource:
    def __init__(self, config: AudioInputConfig) -> None:
        self.config = config

    def frames(self) -> Iterator[AudioFrame]:
        blocksize = int(self.config.sample_rate * self.config.frame_ms / 1000)
        with sd.RawInputStream(
            samplerate=self.config.sample_rate,
            channels=self.config.channels,
            dtype="int16",
            blocksize=blocksize,
            device=self.config.device,
        ) as stream:
            start_time = time.monotonic()
            while True:
                chunk, overflowed = stream.read(blocksize)
                if overflowed:
                    continue
                elapsed = time.monotonic() - start_time
                yield AudioFrame(
                    pcm16=bytes(chunk),
                    sample_rate=self.config.sample_rate,
                    timestamp_s=max(0.0, elapsed - self.config.frame_ms / 1000.0),
                    duration_ms=self.config.frame_ms,
                )


def list_input_devices() -> list[dict]:
    devices = []
    for index, device in enumerate(sd.query_devices()):
        if device.get("max_input_channels", 0) > 0:
            devices.append(
                {
                    "index": index,
                    "name": device.get("name", "unknown"),
                    "default_samplerate": int(device.get("default_samplerate", 0)),
                    "max_input_channels": int(device.get("max_input_channels", 0)),
                }
            )
    return devices


def _to_mono(pcm_data: bytes, sample_width: int, channels: int) -> bytes:
    if channels == 1:
        return pcm_data
    return audioop.tomono(pcm_data, sample_width, 0.5, 0.5)
