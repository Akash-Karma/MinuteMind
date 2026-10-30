# Phase 0 — Environment Setup (run these on YOUR laptop, not in any cloud sandbox)

Your Ryzen 7 6800H + RTX 3050 (4GB) setup is fine for all of this.

## 1. Install Python + create a virtual environment

```bash
# Check you have Python 3.10 or 3.11 (3.12 can have dependency issues with some ML libs)
python --version

# From the project root:
python -m venv venv

# Activate it:
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# Windows (cmd):
venv\Scripts\activate.bat
# Mac/Linux:
source venv/bin/activate
```

## 2. Install PyTorch with CUDA support FIRST (important — do this before requirements.txt)

Your RTX 3050 needs the CUDA build of PyTorch, not the CPU-only default.

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Verify GPU is detected:
```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
You should see `True` and `NVIDIA GeForce RTX 3050 Laptop GPU`. If it says `False`, your NVIDIA drivers or CUDA toolkit need updating — install the latest driver from nvidia.com first.

## 3. Install the rest of the dependencies

```bash
pip install -r backend/requirements.txt
```

## 4. Install Ollama (for the local LLM)

Download from https://ollama.com/download (Windows/Mac/Linux installer).

Then pull a quantized model that fits your 4GB VRAM:
```bash
ollama pull mistral        # ~4.1GB, Q4 quantized by default — good balance
# OR, if that's too tight on VRAM:
ollama pull llama3.2:3b    # smaller, faster, slightly less capable
```

Test it:
```bash
ollama run mistral "Say hello in one sentence."
```

## 5. Get a Hugging Face account + token (needed for pyannote diarization models)

1. Sign up free at https://huggingface.co
2. Go to https://huggingface.co/pyannote/speaker-diarization-3.1 and click "Agree" to accept terms
3. Also accept terms at https://huggingface.co/pyannote/segmentation-3.0
4. Get an access token: https://huggingface.co/settings/tokens (create a "Read" token)
5. Create a `.env` file in the project root:
   ```
   HF_TOKEN=your_token_here
   ```

## 6. Record a test audio clip

Record yourself talking for ~1-2 minutes on your phone or laptop mic, save as `data/samples/test1.wav` (or .mp3 — the pipeline handles both). This is what we'll run the pipeline against first.

## 7. Verify everything works

Once you've done the above, run:
```bash
python backend/pipeline/test_setup.py
```
This checks that Whisper, pyannote, and Ollama are all reachable before we build the real pipeline. Send me the output and we'll move to Phase 1 proper.
