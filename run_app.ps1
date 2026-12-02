# Real mode: ffmpeg + Whisper + pyannote + your local Ollama model.
# Run from the project root with the venv active (and Ollama running):   .\run_app.ps1
# If PowerShell says the script is blocked, run once:  Unblock-File .\run_app.ps1
Remove-Item Env:PIPELINE_MODE, Env:MINUTEMIND_DATA -ErrorAction SilentlyContinue
$env:WHISPER_MODEL = "small"
$env:OLLAMA_MODEL = "mistral"
# After you have an n8n webhook, uncomment and paste its production URL:
# $env:N8N_WEBHOOK_URL = "http://localhost:5678/webhook/minutemind"
Write-Host "Open http://127.0.0.1:8000  (Ctrl+C stops the app)"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
