from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

from vosk import KaldiRecognizer, Model

from vad import SpeechSegment


@dataclass
class TranscriptResult:
    segment_id: int
    start_s: float
    end_s: float
    text: str


class VoskTranscriber:
    def __init__(self, model_path: str | Path, sample_rate: int = 16000) -> None:
        self.model_path = str(model_path)
        self.sample_rate = sample_rate
        self._model = Model(self.model_path)

    def transcribe(self, segment: SpeechSegment) -> TranscriptResult:
        recognizer = KaldiRecognizer(self._model, float(self.sample_rate))
        recognizer.SetWords(True)
        recognizer.AcceptWaveform(segment.pcm16)
        payload = json.loads(recognizer.FinalResult())
        text = (payload.get("text") or "").strip()
        return TranscriptResult(
            segment_id=segment.segment_id,
            start_s=segment.start_s,
            end_s=segment.end_s,
            text=text,
        )
