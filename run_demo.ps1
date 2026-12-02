# Demo mode: the whole app with canned results, no GPU or Ollama needed.
# Run from the project root with the venv active:   .\run_demo.ps1
# If PowerShell says the script is blocked, run once:  Unblock-File .\run_demo.ps1
$env:PIPELINE_MODE = "fake"
$env:MINUTEMIND_DATA = "data/app_demo"
$env:N8N_WEBHOOK_URL = "http://127.0.0.1:8000/api/dev/echo"
Write-Host "Demo mode. Open http://127.0.0.1:8000  (Ctrl+C stops the app)"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
