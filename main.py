from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import traceback

from audio_input import AudioInputConfig, MicrophoneAudioSource, WavAudioSource, list_input_devices
from audio_output import list_output_devices, play_pcm16
from llm_client import ChatLlmClient
from stt_vosk import VoskTranscriber
from vad import VadConfig, VadSegmenter, save_segment_wav

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except AttributeError:
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audio input + WebRTC VAD + STT test harness")
    parser.add_argument("--source", choices=["mic", "wav"], default="mic")
    parser.add_argument("--wav-path", type=Path, help="Path to input wav when --source wav")
    parser.add_argument("--stt-engine", choices=["vosk", "whisper"], default="vosk")
    parser.add_argument("--model-path", type=Path, help="Path to a Vosk model directory")
    parser.add_argument("--whisper-model", default="small", help="Faster-Whisper model name")
    parser.add_argument("--whisper-model-dir", type=Path, help="Optional Faster-Whisper download/cache directory")
    parser.add_argument("--whisper-device", default="cpu", help="Faster-Whisper device, e.g. cpu or cuda")
    parser.add_argument("--whisper-compute-type", default="int8", help="Faster-Whisper compute type, e.g. int8 or float16")
    parser.add_argument("--language", default="zh", help="Recognition language code")
    parser.add_argument("--use-llm", action="store_true", help="Send recognized text to an LLM and print the reply")
    parser.add_argument("--llm-base-url", help="Responses API base URL, e.g. https://api.openai.com/v1 or a compatible endpoint")
    parser.add_argument("--llm-model", help="LLM model name")
    parser.add_argument("--llm-api-key", help="Optional API key for the LLM endpoint")
    parser.add_argument("--llm-timeout", type=float, default=30.0, help="LLM request timeout in seconds")
    parser.add_argument("--llm-stream", action="store_true", help="Stream assistant text output while the LLM is responding")
    parser.add_argument("--use-tts", action="store_true", help="Speak assistant replies through the selected output device")
    parser.add_argument("--tts-voice", default="zh-CN-XiaoyiNeural", help="Edge-TTS voice name")
    parser.add_argument("--tts-rate", help="Optional Edge-TTS rate, e.g. +10%%")
    parser.add_argument("--tts-volume", help="Optional Edge-TTS volume, e.g. +0%%")
    parser.add_argument("--tts-pitch", help="Optional Edge-TTS pitch, e.g. +0Hz")
    parser.add_argument("--tts-timeout", type=float, default=30.0, help="TTS request timeout in seconds")
    parser.add_argument("--speaker-device", help="Output device index or name for playback")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--frame-ms", type=int, default=30)
    parser.add_argument("--device", help="Microphone input device index or name")
    parser.add_argument("--vad-aggressiveness", type=int, choices=[0, 1, 2, 3], default=2)
    parser.add_argument("--start-trigger-frames", type=int, default=2)
    parser.add_argument("--end-trigger-frames", type=int, default=20)
    parser.add_argument("--min-speech-ms", type=int, default=800)
    parser.add_argument("--max-speech-ms", type=int, default=15000)
    parser.add_argument("--pre-speech-padding-frames", type=int, default=10)
    parser.add_argument("--save-segments-dir", type=Path, help="Optional directory to save segmented wav files")
    parser.add_argument("--list-devices", action="store_true", help="List available input devices and exit")
    parser.add_argument("--list-output-devices", action="store_true", help="List available output devices and exit")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.list_devices:
        for device in list_input_devices():
            print(f"[{device['index']}] {device['name']} (channels={device['max_input_channels']}, default_sr={device['default_samplerate']})")
        return 0

    if getattr(args, "list_output_devices", False):
        for device in list_output_devices():
            print(f"[{device['index']}] {device['name']} (channels={device['max_output_channels']}, default_sr={device['default_samplerate']})")
        return 0

    if args.stt_engine == "vosk" and args.model_path is None:
        raise SystemExit("--model-path is required when --stt-engine vosk")

    if args.source == "wav" and not args.wav_path:
        raise SystemExit("--wav-path is required when --source wav")

    device = _parse_device(args.device)
    input_config = AudioInputConfig(
        sample_rate=args.sample_rate,
        frame_ms=args.frame_ms,
        device=device,
        wav_path=args.wav_path,
    )
    vad_config = VadConfig(
        aggressiveness=args.vad_aggressiveness,
        frame_ms=args.frame_ms,
        start_trigger_frames=args.start_trigger_frames,
        end_trigger_frames=args.end_trigger_frames,
        min_speech_ms=args.min_speech_ms,
        max_speech_ms=args.max_speech_ms,
        pre_speech_padding_frames=args.pre_speech_padding_frames,
    )

    if args.source == "wav":
        source = WavAudioSource(input_config)
    else:
        source = MicrophoneAudioSource(input_config)

    print(f"starting stt_engine={args.stt_engine}")
    transcriber = _build_transcriber(args)
    print("transcriber_ready")
    try:
        llm_client = _build_llm_client(args)
    except Exception as exc:
        print(f"llm_setup_error={exc!r}", file=sys.stderr)
        raise
    if llm_client is not None:
        print("llm_client_ready")
    tts_synthesizer = _build_tts_synthesizer(args)
    if tts_synthesizer is not None:
        print("tts_ready")
    segmenter = VadSegmenter(vad_config)

    print(f"source={args.source} sample_rate={args.sample_rate} frame_ms={args.frame_ms}")
    if args.source == "mic":
        print("Listening... Press Ctrl+C to stop.")

    try:
        for frame in source.frames():
            segment = segmenter.process_frame(frame)
            if segment is None:
                continue
            _handle_segment(segment, transcriber, llm_client, tts_synthesizer, args.speaker_device, args.save_segments_dir)
    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as exc:
        print(f"runtime_error={exc!r}", file=sys.stderr)
        traceback.print_exc()
        raise
    finally:
        final_segment = segmenter.flush()
        if final_segment is not None:
            _handle_segment(final_segment, transcriber, llm_client, tts_synthesizer, args.speaker_device, args.save_segments_dir)
    return 0


def _handle_segment(segment, transcriber, llm_client, tts_synthesizer, speaker_device, save_segments_dir: Path | None) -> None:
    if save_segments_dir is not None:
        path = save_segment_wav(segment, save_segments_dir)
        print(f"saved_segment={path}")

    stt_started_at = time.perf_counter()
    result = transcriber.transcribe(segment)
    stt_elapsed_ms = (time.perf_counter() - stt_started_at) * 1000
    if not result.text:
        return

    print(f"[{result.start_s:07.2f} -> {result.end_s:07.2f}] {result.text}")
    print(f"timing stt={stt_elapsed_ms:.0f}ms")
    if llm_client is None:
        return

    try:
        llm_started_at = time.perf_counter()
        if llm_client.stream:
            streamer = _StreamSentenceEmitter(tts_synthesizer, _parse_device(speaker_device))
            sys.stdout.write("assistant: ")
            sys.stdout.flush()
            reply = llm_client.generate_reply(result.text, on_text_chunk=streamer.on_chunk)
            streamer.flush_tail()
            sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            reply = llm_client.generate_reply(result.text)
        llm_elapsed_ms = (time.perf_counter() - llm_started_at) * 1000
    except Exception as exc:
        print(f"llm_error={exc!r}", file=sys.stderr)
        return
    if not reply.text:
        return

    if not llm_client.stream:
        print(f"assistant: {reply.text}")
    print(f"timing llm={llm_elapsed_ms:.0f}ms")
    if tts_synthesizer is None or llm_client.stream:
        return

    try:
        tts_synth_started_at = time.perf_counter()
        speech = tts_synthesizer.synthesize(reply.text)
        tts_synth_elapsed_ms = (time.perf_counter() - tts_synth_started_at) * 1000

        output_device = _parse_device(speaker_device)
        tts_play_started_at = time.perf_counter()
        play_pcm16(speech.pcm16, sample_rate=speech.sample_rate, channels=speech.channels, device=output_device)
        tts_play_elapsed_ms = (time.perf_counter() - tts_play_started_at) * 1000

        print(f"timing tts_synth={tts_synth_elapsed_ms:.0f}ms play={tts_play_elapsed_ms:.0f}ms")
    except Exception as exc:
        print(f"tts_error={exc!r}", file=sys.stderr)
        traceback.print_exc()


def _build_llm_client(args):
    if not args.use_llm:
        return None
    return ChatLlmClient(
        base_url=args.llm_base_url,
        model=args.llm_model,
        api_key=args.llm_api_key,
        timeout=args.llm_timeout,
        stream=args.llm_stream,
    )


def _build_tts_synthesizer(args):
    if not args.use_tts:
        return None
    from tts_edge import EdgeTtsConfig, EdgeTtsSynthesizer

    config = EdgeTtsConfig(
        voice=args.tts_voice,
        rate=args.tts_rate,
        volume=args.tts_volume,
        pitch=args.tts_pitch,
        timeout=args.tts_timeout,
    )
    return EdgeTtsSynthesizer(config)


def _build_transcriber(args):
    if args.stt_engine == "whisper":
        from stt_faster_whisper import FasterWhisperTranscriber

        return FasterWhisperTranscriber(
            model_name=args.whisper_model,
            model_dir=args.whisper_model_dir,
            device=args.whisper_device,
            compute_type=args.whisper_compute_type,
            language=args.language,
        )
    return VoskTranscriber(args.model_path, sample_rate=args.sample_rate)


def _parse_device(value: str | None):
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


class _StreamSentenceEmitter:
    def __init__(self, tts_synthesizer, output_device) -> None:
        self._tts_synthesizer = tts_synthesizer
        self._output_device = output_device
        self._buffer = ""

    def on_chunk(self, chunk: str) -> None:
        sys.stdout.write(chunk)
        sys.stdout.flush()
        self._buffer += chunk
        sentences, remainder = _split_complete_sentences(self._buffer)
        self._buffer = remainder
        for sentence in sentences:
            self._speak(sentence)

    def flush_tail(self) -> None:
        tail = self._buffer.strip()
        self._buffer = ""
        if tail:
            self._speak(tail)

    def _speak(self, text: str) -> None:
        if self._tts_synthesizer is None:
            return
        speech = self._tts_synthesizer.synthesize(text)
        play_pcm16(speech.pcm16, sample_rate=speech.sample_rate, channels=speech.channels, device=self._output_device)


def _split_complete_sentences(text: str) -> tuple[list[str], str]:
    boundaries = {"。", "！", "？", ".", "!", "?", "\n"}
    sentences: list[str] = []
    start = 0
    for index, char in enumerate(text):
        if char not in boundaries:
            continue
        sentence = text[start:index + 1].strip()
        if sentence:
            sentences.append(sentence)
        start = index + 1
    return sentences, text[start:]


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"startup_error={exc!r}", file=sys.stderr)
        raise
