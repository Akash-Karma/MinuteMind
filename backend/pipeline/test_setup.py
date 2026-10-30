"""
Phase 0 verification script.
Run this after completing SETUP.md to confirm every tool is reachable
before we build the real pipeline. Prints a clear PASS/FAIL per component.
"""
import os
import sys
from dotenv import load_dotenv

load_dotenv()


def check_torch_gpu():
    try:
        import torch
        available = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if available else "N/A"
        status = "PASS" if available else "FAIL (GPU not detected — check NVIDIA drivers/CUDA)"
        print(f"[Torch/CUDA] {status} — device: {name}")
        return available
    except Exception as e:
        print(f"[Torch/CUDA] FAIL — {e}")
        return False


def check_whisper():
    try:
        from faster_whisper import WhisperModel
        # Load the smallest model just to confirm it downloads/initializes.
        model = WhisperModel("tiny", device="cuda", compute_type="float16")
        print("[Whisper] PASS — faster-whisper loaded on GPU (tiny model)")
        return True
    except Exception as e:
        print(f"[Whisper] FAIL — {e}")
        print("  -> If this is a CUDA/cuDNN error, try compute_type='int8' or device='cpu' as fallback.")
        return False


def check_pyannote():
    try:
        from pyannote.audio import Pipeline
        token = os.getenv("HF_TOKEN")
        if not token:
            print("[Pyannote] FAIL — HF_TOKEN not found in .env file")
            return False
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=token,
        )
        print("[Pyannote] PASS — diarization pipeline loaded")
        return True
    except Exception as e:
        print(f"[Pyannote] FAIL — {e}")
        print("  -> Make sure you accepted terms for BOTH speaker-diarization-3.1 and segmentation-3.0 on huggingface.co")
        return False


def check_ollama():
    try:
        import ollama
        response = ollama.chat(
            model="mistral",
            messages=[{"role": "user", "content": "Reply with just the word: OK"}],
        )
        print(f"[Ollama] PASS — model responded: {response['message']['content'].strip()[:50]}")
        return True
    except Exception as e:
        print(f"[Ollama] FAIL — {e}")
        print("  -> Make sure 'ollama serve' is running and you've run 'ollama pull mistral'")
        return False


if __name__ == "__main__":
    print("=" * 50)
    print("MinuteMind Phase 0 Environment Check")
    print("=" * 50)
    results = {
        "torch_gpu": check_torch_gpu(),
        "whisper": check_whisper(),
        "pyannote": check_pyannote(),
        "ollama": check_ollama(),
    }
    print("=" * 50)
    if all(results.values()):
        print("All checks passed. You're ready for Phase 1.")
    else:
        failed = [k for k, v in results.items() if not v]
        print(f"Failed checks: {failed}. Fix these before moving on.")
        sys.exit(1)
