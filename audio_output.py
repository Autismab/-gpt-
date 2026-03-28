from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd


@dataclass
class AudioOutputConfig:
    device: Optional[int | str] = None


def list_output_devices() -> list[dict]:
    devices = []
    for index, device in enumerate(sd.query_devices()):
        if device.get("max_output_channels", 0) > 0:
            devices.append(
                {
                    "index": index,
                    "name": device.get("name", "unknown"),
                    "default_samplerate": int(device.get("default_samplerate", 0)),
                    "max_output_channels": int(device.get("max_output_channels", 0)),
                }
            )
    return devices


def play_pcm16(pcm16: bytes, sample_rate: int, channels: int = 1, device: Optional[int | str] = None) -> None:
    audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels)

    output_sample_rate = sample_rate
    if device is not None:
        device_info = sd.query_devices(device)
        default_sample_rate = int(device_info.get("default_samplerate", 0))
        if default_sample_rate > 0 and default_sample_rate != sample_rate:
            audio = _resample_audio(audio, sample_rate, default_sample_rate)
            output_sample_rate = default_sample_rate

    sd.play(audio, samplerate=output_sample_rate, device=device, blocking=True)


def _resample_audio(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio

    if audio.ndim == 1:
        return _resample_channel(audio, source_rate, target_rate)

    channels = [
        _resample_channel(audio[:, channel_index], source_rate, target_rate)
        for channel_index in range(audio.shape[1])
    ]
    return np.stack(channels, axis=1)


def _resample_channel(channel_audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if len(channel_audio) == 0:
        return channel_audio
    duration_s = len(channel_audio) / float(source_rate)
    target_length = max(1, int(round(duration_s * target_rate)))
    source_positions = np.linspace(0.0, len(channel_audio) - 1, num=len(channel_audio), dtype=np.float64)
    target_positions = np.linspace(0.0, len(channel_audio) - 1, num=target_length, dtype=np.float64)
    return np.interp(target_positions, source_positions, channel_audio).astype(np.float32)
