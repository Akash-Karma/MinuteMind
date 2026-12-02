"""Glue between the web app and the pipeline modules in backend/pipeline.

PIPELINE_MODE=real (default): ffmpeg -> Whisper -> pyannote -> merge -> Ollama extraction.
PIPELINE_MODE=fake          : canned transcript and action items after short pauses. Lets you try the
                              whole app (upload, review, export, n8n) without the GPU or Ollama.
"""
import gc
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import db

MODE = os.getenv("PIPELINE_MODE", "real").lower()
PIPELINE_DIR = Path(__file__).resolve().parents[1] / "pipeline"
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")


def _pipeline_imports():
    """The pipeline scripts import each other by plain module name, so their folder goes on sys.path."""
    if str(PIPELINE_DIR) not in sys.path:
        sys.path.insert(0, str(PIPELINE_DIR))


def _report(mid, status, stage):
    db.update_meeting(mid, status=status, stage=stage)


# ----------------------------------------------------------------- audio

def upload_path(meeting):
    ext = Path(meeting["filename"] or "audio").suffix or ".bin"
    return db.meeting_dir(meeting["id"]) / f"upload{ext}"


def convert_to_wav(src, dst):
    """Any audio or video file -> 16 kHz mono WAV (what Whisper and pyannote expect)."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg was not found. Install it with: winget install Gyan.FFmpeg "
                           "(then open a new terminal).")
    p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vn", "-ar", "16000",
                        "-ac", "1", str(dst)], capture_output=True, text=True)
    if p.returncode != 0 or not Path(dst).exists():
        raise RuntimeError("ffmpeg could not read this file: " + (p.stderr.strip()[-300:] or "unknown error"))
    return dst


# ----------------------------------------------------- transcribe + diarize

FAKE_TURNS = [
    {"speaker": "SPEAKER_00", "start": 0.0, "text": "Okay everyone, let's start the weekly project meeting. First, the client demo is next Friday."},
    {"speaker": "SPEAKER_01", "start": 8.0, "text": "Right, I can prepare the slides for the demo. I will send the draft by Wednesday."},
    {"speaker": "SPEAKER_00", "start": 14.0, "text": "Great. We also need someone to book the conference room."},
    {"speaker": "SPEAKER_01", "start": 18.0, "text": "Priya, can you book the room for Friday morning?"},
    {"speaker": "SPEAKER_00", "start": 22.0, "text": "Sure, I will book the room by tomorrow afternoon."},
    {"speaker": "SPEAKER_01", "start": 26.0, "text": "One more thing, the budget numbers are still missing."},
    {"speaker": "SPEAKER_00", "start": 30.0, "text": "I will email the updated budget to the full team by Thursday."},
    {"speaker": "SPEAKER_01", "start": 35.0, "text": "Perfect. Then we are done. Thanks everyone."},
]
FAKE_ITEMS = [
    {"task": "Send the demo slides draft", "owner": "SPEAKER_01", "deadline": "by Wednesday",
     "evidence": "I will send the draft by Wednesday."},
    {"task": "Book the conference room", "owner": "SPEAKER_00", "deadline": "by tomorrow afternoon",
     "evidence": "Sure, I will book the room by tomorrow afternoon."},
    {"task": "Email the updated budget to the full team", "owner": "SPEAKER_00", "deadline": "by Thursday",
     "evidence": "I will email the updated budget to the full team by Thursday."},
    {"task": "Chase the missing budget numbers", "owner": "SPEAKER_01", "deadline": None,
     "evidence": "One more thing, the budget numbers are still missing.", "needs_review": True,
     "note": "Demo item: looks like a remark, not a commitment"},
]


def _free_gpu():
    gc.collect()
    try:                                   # best effort: never let memory cleanup fail a job
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def transcribe_and_diarize(mid, wav, num_speakers=None):
    """Returns turns: [{"speaker", "start", "text"}] with consecutive same-speaker segments merged."""
    if MODE == "fake":
        for status, msg in (("transcribing", "Transcribing (demo mode)"), ("diarizing", "Finding speakers (demo mode)")):
            _report(mid, status, msg)
            time.sleep(0.6)
        return [dict(t) for t in FAKE_TURNS]

    _pipeline_imports()
    from transcribe import load_whisper_model, transcribe_audio
    import diarize as dz
    import extract

    _report(mid, "transcribing", f"Transcribing with Whisper ({WHISPER_MODEL}); the first run downloads the model")
    whisper = load_whisper_model(WHISPER_MODEL)
    segments = transcribe_audio(whisper, str(wav))
    del whisper
    _free_gpu()

    _report(mid, "diarizing", "Finding who spoke when (pyannote)")
    pipe = dz.load_diarization_pipeline()
    kwargs = {"num_speakers": int(num_speakers)} if num_speakers else {}
    diarization = pipe(str(wav), **kwargs)
    speaker_turns = [dz.SpeakerTurn(start=t.start, end=t.end, speaker=spk)
                     for t, _, spk in diarization.itertracks(yield_label=True)]
    del pipe, diarization
    _free_gpu()                       # hand the VRAM back before Ollama loads its model

    merged = dz.merge_transcript_and_diarization(segments, speaker_turns)
    return extract.collapse_turns(merged)


# ------------------------------------------------------------- extraction

def _locate_time(item, turns):
    try:
        _pipeline_imports()
        import extract
        loc = extract._locate(item, turns)
        return extract.fmt_ts(turns[loc[0]]["start"]) if loc else ""
    except Exception:
        return ""


def extract_items(turns, options, roster):
    """Returns items as plain dicts: task, owner, deadline, evidence, time, note, needs_review."""
    if MODE == "fake":
        time.sleep(0.6)
        items = [dict(i) for i in FAKE_ITEMS]
    else:
        _pipeline_imports()
        import extract
        model = options.get("model") or DEFAULT_MODEL
        use_hybrid = options.get("extractor") == "hybrid" and hasattr(extract, "extract_hybrid")
        fn = extract.extract_hybrid if use_hybrid else extract.extract_llm
        items = fn(turns, model, roster or None)
        if options.get("verify") and hasattr(extract, "verify_items"):
            items, _ = extract.verify_items(items, turns, model, drop=False)
    out = []
    for it in items:
        note = it.get("note") or it.get("verifier_reason") or ""
        if it.get("owner_raw") and not note:
            note = f"Owner was corrected (the model wrote {it['owner_raw']!r})"
        out.append({
            "task": it["task"], "owner": it.get("owner", ""), "deadline": it.get("deadline"),
            "evidence": it.get("evidence", ""), "time": it.get("time") or _locate_time(it, turns),
            "note": note, "needs_review": bool(it.get("needs_review")),
        })
    return out


# ------------------------------------------------------------------ jobs

def run_full(mid):
    m = db.get_meeting(mid)
    if not m:
        return
    _report(mid, "converting", "Preparing the audio (ffmpeg)")
    src = upload_path(m)
    wav = convert_to_wav(src, db.meeting_dir(mid) / "audio.wav")
    turns = transcribe_and_diarize(mid, wav, m["options"].get("num_speakers"))
    db.update_meeting(mid, turns=turns)                 # saved now, so a failed extraction can be retried
    _extract_and_save(mid, turns, m["options"], m["roster"])


def run_reextract(mid):
    m = db.get_meeting(mid)
    if not m or not m["turns"]:
        raise RuntimeError("This meeting has no transcript yet.")
    _extract_and_save(mid, m["turns"], m["options"], m["roster"])


def _extract_and_save(mid, turns, options, roster):
    _report(mid, "extracting", "Extracting action items" + (" (demo mode)" if MODE == "fake" else " with the local LLM"))
    items = extract_items(turns, options, roster)
    db.replace_model_items(mid, items)
    db.update_meeting(mid, status="done", stage="Done", error="")
