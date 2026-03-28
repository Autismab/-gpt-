from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
import wave

from faster_whisper import WhisperModel

from vad import SpeechSegment


@dataclass
class TranscriptResult:
    segment_id: int
    start_s: float
    end_s: float
    text: str
    language: str | None = None


class FasterWhisperTranscriber:
    def __init__(
        self,
        model_name: str = "small",
        model_dir: str | Path | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
        language: str = "zh",
    ) -> None:
        download_root = str(model_dir) if model_dir else None
        self.language = language
        self._model = WhisperModel(model_name, device=device, compute_type=compute_type, download_root=download_root)

    def transcribe(self, segment: SpeechSegment) -> TranscriptResult:
        with NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            with wave.open(str(temp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(segment.sample_rate)
                wf.writeframes(segment.pcm16)

            segments, info = self._model.transcribe(
                str(temp_path),
                language=self.language,
                vad_filter=False,
            )
            text = " ".join(item.text.strip() for item in segments if item.text.strip()).strip()
            language = getattr(info, "language", None)
            return TranscriptResult(
                segment_id=segment.segment_id,
                start_s=segment.start_s,
                end_s=segment.end_s,
                text=text,
                language=language,
            )
        finally:
            temp_path.unlink(missing_ok=True)
