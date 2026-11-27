"""
Phase 1: Transcription module using faster-whisper.

Given an audio file, returns a list of segments with start/end timestamps
and text. This output gets merged with diarization output in diarize.py.
"""
import torch
from dataclasses import dataclass
from faster_whisper import WhisperModel


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


def load_whisper_model(model_size: str = "medium", device: str = "cuda", compute_type: str = "float16"):
    """
    model_size options: small, base, small, medium, large-v3
    On a 4GB VRAM card, 'small' or 'medium' are the sweet spot.
    Use compute_type='int8' if you hit CUDA out-of-memory errors on 'medium'.
    """
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_audio(model: WhisperModel, audio_path: str, language: str = None) -> list[TranscriptSegment]:
    """
    language=None lets Whisper auto-detect. Pass e.g. 'hi' or 'en' to force a language
    if you know it in advance (slightly faster, occasionally more accurate).
    Whisper handles code-switching reasonably even without forcing a language.
    """
    segments, info = model.transcribe(
            audio_path,
            language=language,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
    print(f"Detected language: {info.language} (probability: {info.language_probability:.2f})")

    result = []
    for seg in segments:
        result.append(TranscriptSegment(start=seg.start, end=seg.end, text=seg.text.strip()))
    return result


if __name__ == "__main__":
    import sys
    import json

    audio_file = sys.argv[1] if len(sys.argv) > 1 else "../../data/samples/test1.wav"

    print(f"Loading Whisper model...")
    model = load_whisper_model(model_size="small")

    print(f"Transcribing {audio_file}...")
    segments = transcribe_audio(model, audio_file)

    for seg in segments:
        print(f"[{seg.start:.1f}s - {seg.end:.1f}s] {seg.text}")

    # Save raw output for the next pipeline stage
    output = [{"start": s.start, "end": s.end, "text": s.text} for s in segments]
    with open("transcript_raw.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print("\nSaved to transcript_raw.json")
