from __future__ import annotations

import asyncio
from dataclasses import dataclass
from tempfile import NamedTemporaryFile
from pathlib import Path

import edge_tts
from pydub import AudioSegment


@dataclass
class SynthesizedSpeech:
    text: str
    pcm16: bytes
    sample_rate: int
    channels: int = 1


@dataclass
class EdgeTtsConfig:
    voice: str = "zh-CN-XiaoyiNeural"
    rate: str | None = None
    volume: str | None = None
    pitch: str | None = None
    timeout: float = 30.0


class EdgeTtsSynthesizer:
    def __init__(self, config: EdgeTtsConfig) -> None:
        self.config = config

    def synthesize(self, text: str) -> SynthesizedSpeech:
        return asyncio.run(self._synthesize_async(text))

    async def _synthesize_async(self, text: str) -> SynthesizedSpeech:
        communicate = edge_tts.Communicate(
            text=text,
            voice=self.config.voice,
            rate=self.config.rate or "+0%",
            volume=self.config.volume or "+0%",
            pitch=self.config.pitch or "+0Hz",
        )

        with NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            await communicate.save(str(temp_path))
            audio = AudioSegment.from_file(str(temp_path), format="mp3")
            audio = audio.set_channels(1).set_sample_width(2)
            return SynthesizedSpeech(
                text=text,
                pcm16=audio.raw_data,
                sample_rate=audio.frame_rate,
                channels=audio.channels,
            )
        finally:
            temp_path.unlink(missing_ok=True)
