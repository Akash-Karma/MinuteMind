# MinuteMind

**A local-first meeting intelligence system.** Upload a meeting recording and MinuteMind transcribes it, works out who said what, extracts action items (task, owner, deadline), lets you review them, and pushes the approved ones to your calendar.

Everything up to the calendar step runs on your own machine. No audio or transcript is sent to a cloud AI service.

![Python](https://img.shields.io/badge/python-3.11-blue)
![Status](https://img.shields.io/badge/status-working%20prototype-orange)
![Runs](https://img.shields.io/badge/runs-100%25%20local-green)

> **Status:** working end-to-end prototype, built as a CSE capstone project. Extraction accuracy is still being measured, and the numbers in [Evaluation](#evaluation) are early and provisional. Please read [Limitations](#limitations) before relying on it.

---

## Table of contents

- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Hardware and requirements](#hardware-and-requirements)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Running the app](#running-the-app)
- [Using the web interface](#using-the-web-interface)
- [Calendar automation with n8n](#calendar-automation-with-n8n)
- [Command-line pipeline](#command-line-pipeline)
- [Extraction methods](#extraction-methods)
- [Evaluation](#evaluation)
- [Configuration reference](#configuration-reference)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Features

- **Audio and video input.** Any file ffmpeg can read (WAV, MP3, M4A, MP4, and so on) is converted to 16 kHz mono audio first.
- **Transcription** with [faster-whisper](https://github.com/SYSTRAN/faster-whisper), running on the GPU.
- **Speaker diarization** with [pyannote.audio](https://github.com/pyannote/pyannote-audio), merged into the transcript so every line has a speaker.
- **Action-item extraction** with a local LLM (Mistral 7B through [Ollama](https://ollama.com)), returning structured JSON: task, owner, deadline, and the transcript line it came from as evidence.
- **Three extraction strategies:** a regex baseline, a pure LLM method, and an experimental hybrid that only shows the LLM the parts of the transcript near commitment cues.
- **Speaker roster.** You name the speakers and give their roles, and extraction is re-run using that. This fixed wrong owners in our tests (see [Evaluation](#evaluation)).
- **Human review step.** Edit, approve, reject, or add items before anything is exported. Doubtful items carry a "Check this" note.
- **Deadline resolution.** Phrases such as "by Friday", "tomorrow afternoon", "in 3 days", and "March 5" are resolved to real dates, based on the meeting date. Phrases it can't parse are left blank rather than guessed.
- **Exports:** calendar file (`.ics`, for Google Calendar or Outlook), CSV, JSON, or a webhook to n8n.
- **Failure-tolerant.** If Ollama is off, the transcript is kept and a "Retry extraction" button appears.
- **Demo mode** that uses canned results, so you can try the whole interface without a GPU or Ollama.

---

## How it works

```mermaid
flowchart LR
    A[Audio / video upload] --> B[ffmpeg<br/>16 kHz mono WAV]
    B --> C[faster-whisper<br/>transcription]
    C --> D[pyannote.audio<br/>speaker diarization]
    D --> E[Merge<br/>speaker + text]
    E --> F[Ollama / Mistral<br/>action-item extraction]
    F --> G[Web UI<br/>review and approve]
    G --> H[.ics / CSV / JSON]
    G --> I[n8n webhook]
    I --> J[Google Calendar]
```

The stages run one at a time, not concurrently. On a 4 GB GPU, Whisper, pyannote, and the LLM can't all be in memory together, so the app releases GPU memory between stages so that Ollama can load.

---

## Tech stack

| Layer | Tool |
|---|---|
| Audio handling | ffmpeg |
| Transcription | faster-whisper (Whisper, `small` model by default) |
| Diarization | pyannote.audio 3.1 |
| LLM | Mistral 7B (quantized) via Ollama; `llama3.2:3b` also tested |
| Backend | Python 3.11, FastAPI, Uvicorn |
| Storage | Local files and a local database under `data/app/` |
| Frontend | Plain HTML/JavaScript served by the backend (no build step) |
| Evaluation | jiwer (WER), custom precision/recall/F1 scorer |
| Automation | n8n (Docker) and Google Calendar API |

---

## Hardware and requirements

Developed and tested on:

- Windows 11, PowerShell
- NVIDIA RTX 3050 Laptop GPU (**4 GB VRAM**), 16 GB RAM
- Python **3.11** (3.12+ is avoided because some ML libraries lag behind)

You will need:

- Python 3.11
- An NVIDIA GPU with up-to-date drivers (CPU works but is much slower)
- [ffmpeg](https://ffmpeg.org/) on your PATH
- [Ollama](https://ollama.com/download)
- A free [Hugging Face](https://huggingface.co) account and access token (pyannote's models are gated)
- Optional: [Docker Desktop](https://www.docker.com/products/docker-desktop/) and a Google account, for the n8n calendar automation

A full run on a laptop-class GPU takes a few minutes per meeting. Extraction alone takes about a minute.

---

## Project structure

```
minutemind/
├── .env                       # your Hugging Face token (never commit this)
├── .env.example
├── requirements_app.txt       # extra dependencies for the web app
├── run_demo.ps1               # starts the app in demo mode
├── sample.json                # synthetic transcript for quick tests
├── experiments.json           # config for the experiment runner
│
├── backend/
│   ├── requirements.txt       # pipeline dependencies (pinned)
│   ├── app/                   # FastAPI app, job queue, exports, web UI
│   │   └── main.py
│   └── pipeline/
│       ├── test_setup.py      # checks GPU, Whisper, pyannote, Ollama
│       ├── transcribe.py      # faster-whisper transcription
│       ├── diarize.py         # diarization + merge with transcript
│       ├── extract.py         # rules / llm / hybrid extraction
│       ├── evaluate.py        # precision / recall / F1 against gold labels
│       ├── compare_models.py  # compare several Ollama models
│       ├── run_experiments.py # repeated-run experiment table
│       └── wer_check.py       # word error rate against a reference
│
└── data/
    ├── samples/               # test audio
    ├── labeled/               # gold action-item files and rosters
    ├── reference/             # reference transcripts for WER
    └── app/                   # uploads, converted audio, database (git-ignored)
```

---

## Installation

All commands are for PowerShell, run from the project root.

### 1. Create the virtual environment

```powershell
py -3.11 -m venv venv
venv\Scripts\Activate.ps1
python --version        # should print Python 3.11.x
```

### 2. Install PyTorch with CUDA

Install the CUDA build of PyTorch first, pinned, so pip doesn't replace it with a CPU build later:

```powershell
pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

You want `2.5.1+cu121 True`. If it says `+cpu`, redo this step.

### 3. Install the remaining dependencies

```powershell
pip install -r backend/requirements.txt
pip install -r requirements_app.txt
```

Re-check the torch version afterwards, since other packages can pull in a different build.

### 4. Install ffmpeg

```powershell
winget install Gyan.FFmpeg
ffmpeg -version
```

Open a new terminal afterwards so the PATH update takes effect.

### 5. Install Ollama and pull the model

Download Ollama from <https://ollama.com/download>, then:

```powershell
ollama --version
ollama pull mistral
ollama run mistral "Say hello in one sentence."
```

Use the plain `mistral` tag with no `:cloud` suffix, so everything stays local.

### 6. Hugging Face token (for diarization)

1. Create a free account at <https://huggingface.co>.
2. Open both of these pages and click **Agree** on each, otherwise the download fails:
   - <https://huggingface.co/pyannote/speaker-diarization-3.1>
   - <https://huggingface.co/pyannote/segmentation-3.0>
3. Create an access token under **Settings → Access Tokens**.
4. Copy `.env.example` to `.env` and add:

```
HF_TOKEN=hf_your_actual_token_here
```

### 7. Verify the setup

```powershell
python backend/pipeline/test_setup.py
```

It checks PyTorch with CUDA, Whisper on the GPU, pyannote, and Ollama. The first run downloads models and takes a while. All four should print `PASS`.

---

## Running the app

### Demo mode (no GPU or Ollama needed)

Uses canned results so you can explore the whole interface:

```powershell
$env:PIPELINE_MODE="fake"; $env:MINUTEMIND_DATA="data/app_demo"
$env:N8N_WEBHOOK_URL="http://127.0.0.1:8000/api/dev/echo"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>, upload any audio file, approve a few items, and try the exports. "Send to n8n" goes to a built-in stand-in; open <http://127.0.0.1:8000/api/dev/echo> to see what it received. The `run_demo.ps1` script does the same thing. If PowerShell blocks it, run `Unblock-File .\run_demo.ps1` first.

### Real mode

Start Ollama, then:

```powershell
venv\Scripts\Activate.ps1
$env:N8N_WEBHOOK_URL="http://localhost:5678/webhook/minutemind"   # optional, see the n8n section
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

If you switched from demo mode in the same terminal, clear the demo variables first:

```powershell
Remove-Item Env:PIPELINE_MODE, Env:MINUTEMIND_DATA -ErrorAction SilentlyContinue
```

Environment variables are read only at startup, so restart the app after changing any of them.

---

## Using the web interface

1. **Upload** a recording, with an optional title, meeting date, speaker count, and extraction mode.
2. **Wait for processing.** The page shows progress through each stage.
3. **Name the speakers** and their roles. This becomes the roster. Press **Save and re-extract** to re-run only the extraction, which is quick.
4. **Review items.** Edit the task, owner, or deadline, approve or reject each one, or add one the model missed. Deadlines show the calendar date they resolve to.
5. **Export** the approved items as `.ics`, CSV, or JSON, or send them to n8n.

The export buttons stay disabled until at least one item is approved. A line under them explains why. The badge in the top-right corner shows whether an n8n address is configured.

**Privacy:** recordings, converted audio, and the database stay in `data/app/` on your machine. The app listens on `127.0.0.1` only.

---

## Calendar automation with n8n

n8n is optional. The `.ics` export already gets items into Google Calendar by import. n8n adds one-click automation.

n8n 3.0 stops supporting npm installs and is Docker-only, so use Docker.

### 1. Start n8n

```powershell
docker volume create n8n_data
docker run -d --name n8n --restart unless-stopped -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```

Open <http://localhost:5678> and create the owner account. Later, `docker start n8n` / `docker stop n8n` controls it.

### 2. Build the workflow

`Webhook → Split Out → Google Calendar (Create an event)`

| Node | Settings |
|---|---|
| Webhook | Method `POST`, path `minutemind`, respond **Immediately** |
| Split Out | Fields to split out: `body.items` |
| Google Calendar | Resource **Event**, operation **Create**, choose your calendar |

Google Calendar field expressions:

- **Start:** `{{ DateTime.fromISO($json.due_date + 'T' + ($json.due_time || '09:00')) }}`
- **End:** `{{ DateTime.fromISO($json.due_date + 'T' + ($json.due_time || '09:00')).plus({ hours: 1 }) }}`
- **Summary:** `{{ $json.task }}`
- **Description:** `Owner: {{ $json.owner_label }}` plus the `evidence` line

Items with no time default to 09:00. Set the workflow time zone (workflow menu → Settings) to match yours, for example `Asia/Kolkata`.

### 3. Connect Google

1. In [Google Cloud Console](https://console.cloud.google.com), create a project and enable the **Google Calendar API**.
2. Configure the OAuth consent screen (External) and add your own account under **Test users**.
3. Create an **OAuth client ID** of type *Web application* with this redirect URI:
   `http://localhost:5678/rest/oauth2-credential/callback`
4. Paste the client ID and secret into the n8n credential and press **Sign in with Google**. Click **Advanced → Go to app (unsafe)** on the unverified-app warning, and **tick every permission checkbox**. A missing calendar permission causes `403 insufficient authentication scopes`.

### 4. Test, then go live

- **Test URL** (`/webhook-test/minutemind`) works for **one request** after you click *Listen for test event*. A 404 means n8n wasn't listening.
- **Production URL** (`/webhook/minutemind`) works once the workflow is **Published/Active**. Use this one day to day.

### Webhook payload

```json
{
  "meeting": { "title": "Design sync", "date": "2026-12-02" },
  "items": [
    {
      "id": 4,
      "task": "Prepare the slides for the demo",
      "owner": "SPEAKER_01",
      "owner_label": "Laura",
      "deadline_text": "by Wednesday",
      "due_date": "2026-12-09",
      "due_time": null,
      "evidence": "I can prepare the slides for the demo. I will send the draft by Wednesday.",
      "needs_review": false
    }
  ]
}
```

Sending the same items twice creates duplicate calendar events.

---

## Command-line pipeline

Each stage can be run without the web app. Output files are overwritten by each run, so rename them as you go.

```powershell
# 1. Transcribe and diarize (writes transcript_merged.json)
python backend/pipeline/diarize.py data/samples/meeting01.wav transcript_merged_01.json

# 2. Extract action items
python backend/pipeline/extract.py transcript_merged_01.json --method llm --model mistral --roster roster_01.json

# 3. Score against hand-labeled gold items
python backend/pipeline/evaluate.py action_items_llm.json data/labeled/meeting01_gold.json
```

Other tools:

```powershell
# Which parts of the transcript would the hybrid method send to the LLM? (no model call)
python backend/pipeline/extract.py meeting01.json --show-windows

# Compare several local models
python backend/pipeline/compare_models.py transcript_merged.json data/labeled/test_sample_gold.json --models mistral llama3.2:3b

# Repeat runs and report mean (min-max) for precision / recall / F1
python backend/pipeline/run_experiments.py --runs 3 --model mistral

# Word error rate against a reference transcript
python backend/pipeline/wer_check.py data/reference/meeting01_reference.md meeting01.json --collapse-repeats --diagnose
```

---

## Extraction methods

| Method | How it works | When to use it |
|---|---|---|
| `rules` | Regex baseline looking for phrases like "I will" / "I'll" | Baseline for comparison |
| `llm` | Local LLM reads the transcript in chunks and returns structured JSON | Default |
| `hybrid` | Cue words ("I'll", "you're going to", "can you", "need to", spoken deadlines) pick windows of nearby turns, and only those go to the LLM | Experimental, aimed at small models that get distracted by chatter |

Shared guardrails apply to all methods:

- **Deadline cleanup** pulls just the time phrase out of the model's output.
- **Owner repair** fixes invented speaker labels.
- **Roster** (`--roster`) maps each speaker to a name and role, and adds role rules to the prompt.
- **Verifier** (`--verify`) marks items it doubts as `needs_review`, shown as "Check this". A hard-filter variant (`--verify-drop`) exists but is not used, because it was unreliable (see below).

---

## Evaluation

> **These are early results on very small data, not benchmark claims.** Accuracy work is deliberately parked while the prototype is completed. Numbers will change, and the labels for the real meeting are still being verified.

**Test cases**

- `sample`: a short synthetic recording with 3 known action items.
- `meeting01`: a scripted meeting transcript with a human-labeled gold file. Its reference script is likely machine-generated, so some "errors" may come from the reference.

**Extraction (Mistral 7B via Ollama, 3 runs each)**

| Case | Setup | Precision | Recall | F1 |
|---|---|---|---|---|
| sample | LLM | 1.00 | 1.00 | 1.00 |
| meeting01 | LLM, no roster (early draft gold labels) | 0.00 | 0.00 | 0.00 |
| meeting01 | LLM + roster | 0.50 | 0.50 | 0.50 (0.57 against the revised gold file) |

Findings so far:

- **Extraction is stable.** Mistral returned the same 4 items on all three runs of `meeting01`.
- **The roster matters.** Without it, both extracted owners were wrong. With it, both were correct.
- **Recall is the weak spot**, not precision. Some commitments in `meeting01` are passive or hedged and are missed.
- **The hard-filter verifier is unreliable** (F1 across runs: 0.67, 0.40, 0.40), so only flag-only mode is used.
- **`llama3.2:3b` is fast but unreliable.** It matched Mistral on the short sample (about 4 s per run versus about 25 s) but produced false positives on `meeting01`. The hybrid method was built to address this and has **not yet been measured**.

**Transcription (Whisper `small`, `meeting01`)**

| Region | Reference words | WER |
|---|---|---|
| Whole meeting | 2,424 | 0.210 |
| Wrap-up (where the action items are) | 81 | 0.049 |

Most of the whole-meeting error comes from deletions: the reference script is near-verbatim and includes stutters and backchannels ("yeah", "mhm") that Whisper omits. The wrap-up section is nearly perfect, which matters most for action items.

**Not yet done:** a larger labeled set, English baseline on AMI Meeting Corpus, diarization error rate, hybrid-method results, and a multilingual or code-switched evaluation.

---

## Configuration reference

| Variable | Purpose | Default |
|---|---|---|
| `HF_TOKEN` | Hugging Face token for pyannote (set in `.env`) | none, required |
| `N8N_WEBHOOK_URL` | Where "Send to n8n" posts the approved items | unset (button disabled) |
| `PIPELINE_MODE` | Set to `fake` for demo mode with canned results | real pipeline |
| `MINUTEMIND_DATA` | Folder for uploads, audio, and the database | `data/app` |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` or version shows `+cpu` | Reinstall torch with the pinned `+cu121` command in [Installation](#2-install-pytorch-with-cuda) |
| `cublas64_12.dll` not found when Whisper first uses the GPU | Add `import torch` at the top of `transcribe.py` so its CUDA libraries load first |
| CUDA out of memory | Use Whisper `small` (or `tiny`) instead of `medium`, and run stages one at a time |
| pyannote download fails or returns 401/403 | Accept the terms on **both** model pages and check `HF_TOKEN` in `.env` |
| pyannote crashes on import with a NumPy or pandas error | Install from the pinned `backend/requirements.txt` rather than upgrading packages one by one |
| `self signed certificate in certificate chain` | Antivirus HTTPS scanning is intercepting downloads. Turn it off temporarily or download the model files manually |
| Windows symlink warning from Hugging Face | Harmless. Enable Developer Mode to remove it |
| "Send to n8n" is greyed out | Check the badge (n8n address missing) and that at least one item is approved. Restart the app after setting `N8N_WEBHOOK_URL` |
| n8n returns `404 ... webhook not registered` | In test mode, click *Listen for test event* and send right away, or use the production URL with the workflow active |
| n8n returns `403 insufficient authentication scopes` | Re-run Google sign-in and tick all permission checkboxes, or remove the app at myaccount.google.com/permissions and reconnect |
| Events appear at the wrong hour | Set the n8n workflow time zone to your own |
| Page looks outdated after updating | Hard refresh with Ctrl+F5 |

---

## Limitations

- **Local only, no login.** It listens on `127.0.0.1`. Do not expose it to a network.
- **One meeting at a time.** Uploads queue, because there is one GPU.
- **Accuracy is unproven.** See [Evaluation](#evaluation). Review every item before exporting. That is the reason the review step exists.
- **Recall is limited.** Passive, hedged, or indirect commitments can be missed, and the hybrid method's cue list has a recall ceiling too.
- **Small-VRAM trade-offs.** On a 4 GB GPU, the `small` Whisper model and a quantized 7B LLM are the practical choice, and a full run takes minutes.
- **English-first.** Multilingual and code-switched speech (for example Hindi-English) is a stated goal but is **not yet evaluated**. Expect lower accuracy there.
- **Deadline parsing is rule-based.** It handles common phrases and leaves others blank. "By Wednesday" said on a Wednesday resolves to the *next* Wednesday.
- **Recordings are not anonymized.** They are stored on disk in `data/app/`. Delete them when you no longer need them, and get consent from participants before recording meetings.

---

## Roadmap

- [ ] Measure the hybrid extractor and decide whether it replaces plain LLM extraction
- [ ] Larger hand-labeled evaluation set, plus AMI Meeting Corpus as an English baseline
- [ ] Diarization error rate (DER) measurement
- [ ] Multilingual and Hindi-English code-switched evaluation
- [ ] Compare local Mistral against a cloud model (F1 gap versus privacy and cost)
- [ ] Skip items already sent, to prevent duplicate calendar events
- [ ] Read `N8N_WEBHOOK_URL` from `.env`
- [ ] UI polish (wider deadline field, dropdown width)
- [ ] Optional React frontend
- [ ] Live or streaming capture (future work)

---

## Acknowledgements

- [OpenAI Whisper](https://github.com/openai/whisper) and [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [pyannote.audio](https://github.com/pyannote/pyannote-audio)
- [Ollama](https://ollama.com) and [Mistral](https://mistral.ai)
- [FFmpeg](https://ffmpeg.org)
- [n8n](https://n8n.io)
- [jiwer](https://github.com/jitsi/jiwer) for word error rate
- [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (planned evaluation data)

Model licenses differ. Whisper and faster-whisper are MIT-licensed, and the pyannote pipeline is gated behind Hugging Face's terms. Check each model's license before using this project commercially.

---

## License

Add your chosen license here (for example MIT) and a `LICENSE` file at the repository root.

Built by **Your Name**, CSE capstone project.
