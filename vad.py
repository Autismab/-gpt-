from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Optional
import wave

import webrtcvad

from audio_input import AudioFrame, SAMPLE_WIDTH


@dataclass
class SpeechSegment:
    segment_id: int
    start_s: float
    end_s: float
    pcm16: bytes
    sample_rate: int

    @property
    def duration_ms(self) -> int:
        return int(len(self.pcm16) / (self.sample_rate * SAMPLE_WIDTH) * 1000)


@dataclass
class VadConfig:
    aggressiveness: int = 2
    frame_ms: int = 30
    start_trigger_frames: int = 2
    end_trigger_frames: int = 20
    min_speech_ms: int = 800
    max_speech_ms: int = 15000
    pre_speech_padding_frames: int = 10


@dataclass
class VadSegmenter:
    config: VadConfig
    _pre_buffer: Deque[AudioFrame] = field(default_factory=deque)
    _speech_frames: list[AudioFrame] = field(default_factory=list)
    _voiced_streak: int = 0
    _silence_streak: int = 0
    _in_speech: bool = False
    _segment_id: int = 0
    _vad: webrtcvad.Vad = field(init=False)

    def __post_init__(self) -> None:
        self._vad = webrtcvad.Vad(self.config.aggressiveness)

    def process_frame(self, frame: AudioFrame) -> Optional[SpeechSegment]:
        is_speech = self._is_speech(frame)

        if not self._in_speech:
            self._append_pre_buffer(frame)
            if is_speech:
                self._voiced_streak += 1
            else:
                self._voiced_streak = 0

            if self._voiced_streak >= self.config.start_trigger_frames:
                self._in_speech = True
                self._speech_frames = list(self._pre_buffer)
                self._silence_streak = 0
            return None

        self._speech_frames.append(frame)
        if is_speech:
            self._silence_streak = 0
        else:
            self._silence_streak += 1

        duration_ms = sum(item.duration_ms for item in self._speech_frames)
        if self._silence_streak >= self.config.end_trigger_frames or duration_ms >= self.config.max_speech_ms:
            return self._finalize_segment()
        return None

    def flush(self) -> Optional[SpeechSegment]:
        if not self._speech_frames:
            return None
        return self._finalize_segment(force=True)

    def _append_pre_buffer(self, frame: AudioFrame) -> None:
        self._pre_buffer.append(frame)
        while len(self._pre_buffer) > self.config.pre_speech_padding_frames:
            self._pre_buffer.popleft()

    def _is_speech(self, frame: AudioFrame) -> bool:
        return self._vad.is_speech(frame.pcm16, frame.sample_rate)

    def _finalize_segment(self, force: bool = False) -> Optional[SpeechSegment]:
        frames = self._speech_frames
        self._speech_frames = []
        self._pre_buffer.clear()
        self._voiced_streak = 0
        self._silence_streak = 0
        self._in_speech = False

        if not frames:
            return None

        pcm16 = b"".join(frame.pcm16 for frame in frames)
        sample_rate = frames[0].sample_rate
        start_s = frames[0].timestamp_s
        end_s = frames[-1].timestamp_s + frames[-1].duration_ms / 1000.0
        duration_ms = int(len(pcm16) / (sample_rate * SAMPLE_WIDTH) * 1000)
        if not force and duration_ms < self.config.min_speech_ms:
            return None
        if force and duration_ms == 0:
            return None

        segment = SpeechSegment(
            segment_id=self._segment_id,
            start_s=start_s,
            end_s=end_s,
            pcm16=pcm16,
            sample_rate=sample_rate,
        )
        self._segment_id += 1
        return segment


def save_segment_wav(segment: SpeechSegment, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"segment_{segment.segment_id:04d}.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(segment.sample_rate)
        wf.writeframes(segment.pcm16)
    return path
