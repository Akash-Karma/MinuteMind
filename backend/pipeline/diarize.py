"""
Phase 1: Speaker diarization using pyannote.audio, merged with Whisper transcript segments.

Diarization tells us WHO spoke WHEN (speaker turns with timestamps).
Whisper tells us WHAT was said WHEN.
This module merges the two into a single speaker-labeled transcript.

Usage (from the project root, venv active):
  python backend/pipeline/diarize.py data/samples/meeting01.wav
  python backend/pipeline/diarize.py data/samples/meeting01.wav transcript_merged_01.json
"""
import os
from dataclasses import dataclass
from dotenv import load_dotenv
from pyannote.audio import Pipeline

load_dotenv()


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: str


def load_diarization_pipeline():
    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set in .env — see SETUP.md step 5")
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)
    # Move to GPU if available for speed
    import torch
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    return pipeline


def diarize_audio(pipeline: Pipeline, audio_path: str) -> list[SpeakerTurn]:
    diarization = pipeline(audio_path)
    turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append(SpeakerTurn(start=turn.start, end=turn.end, speaker=speaker))
    return turns


def assign_speaker_to_segment(segment_start: float, segment_end: float, turns: list[SpeakerTurn]) -> str:
    """
    Finds which speaker turn has the greatest time overlap with a given
    Whisper segment. If the segment overlaps no turn at all (it fell in a gap),
    falls back to the nearest turn in time, so no segment is ever labeled "Unknown"
    (which would otherwise be treated as a real speaker downstream).
    """
    best_speaker = "Unknown"
    best_overlap = 0.0
    for turn in turns:
        overlap = max(0.0, min(segment_end, turn.end) - max(segment_start, turn.start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = turn.speaker

    if best_overlap == 0.0 and turns:
        mid = (segment_start + segment_end) / 2
        best_speaker = min(turns, key=lambda t: min(abs(t.start - mid), abs(t.end - mid))).speaker
    return best_speaker


def merge_transcript_and_diarization(transcript_segments, speaker_turns) -> list[dict]:
    """
    transcript_segments: list of TranscriptSegment (from transcribe.py)
    speaker_turns: list of SpeakerTurn (from this module)
    Returns a unified list of dicts ready for the extraction stage.
    """
    merged = []
    for seg in transcript_segments:
        speaker = assign_speaker_to_segment(seg.start, seg.end, speaker_turns)
        merged.append({
            "start": seg.start,
            "end": seg.end,
            "speaker": speaker,
            "text": seg.text,
        })
    return merged


def format_transcript(merged: list[dict]) -> str:
    """Pretty-prints the merged transcript, collapsing consecutive same-speaker lines."""
    lines = []
    prev_speaker = None
    for entry in merged:
        ts = f"{int(entry['start'] // 60):02d}:{int(entry['start'] % 60):02d}"
        if entry["speaker"] != prev_speaker:
            lines.append(f"\n[{entry['speaker']}, {ts}] {entry['text']}")
            prev_speaker = entry["speaker"]
        else:
            lines[-1] += " " + entry["text"]
    return "\n".join(lines).strip()


if __name__ == "__main__":
    import sys
    import json
    from transcribe import load_whisper_model, transcribe_audio

    audio_file = sys.argv[1] if len(sys.argv) > 1 else "data/samples/test_sample.wav"
    out_file = sys.argv[2] if len(sys.argv) > 2 else "transcript_merged.json"

    print("Loading models (this can take a minute the first time)...")
    whisper_model = load_whisper_model(model_size="small")
    diar_pipeline = load_diarization_pipeline()

    print(f"Transcribing {audio_file}...")
    transcript_segments = transcribe_audio(whisper_model, audio_file)

    print(f"Diarizing {audio_file}...")
    speaker_turns = diarize_audio(diar_pipeline, audio_file)

    print("Merging...")
    merged = merge_transcript_and_diarization(transcript_segments, speaker_turns)

    print("\n" + "=" * 50)
    print("SPEAKER-LABELED TRANSCRIPT")
    print("=" * 50)
    print(format_transcript(merged))

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    print(f"\n\nSaved to {out_file} — this feeds into Phase 2 (extraction).")