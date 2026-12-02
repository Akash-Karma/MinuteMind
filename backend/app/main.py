"""MinuteMind prototype API. Run from the project root:
    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
"""
import os
import shutil
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from . import db, exporters, jobs, pipeline_service as ps

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "600"))
ITEM_STATUSES = {"pending", "approved", "rejected"}
LAST_ECHO = {}


@asynccontextmanager
async def lifespan(app):
    db.init()
    db.mark_stuck_as_failed()
    jobs.start()
    yield


app = FastAPI(title="MinuteMind", lifespan=lifespan)


# ---------------------------------------------------------------- helpers

def _meeting_or_404(mid):
    m = db.get_meeting(mid)
    if not m:
        raise HTTPException(404, "Meeting not found")
    return m


def _item_view(item, meeting):
    v = dict(item)
    v["needs_review"] = bool(v["needs_review"])
    v["due"] = exporters.due(item, meeting["meeting_date"])
    return v


def _full(m):
    speakers = sorted({t["speaker"] for t in m["turns"]} | set(m["roster"]))
    return {**m, "speakers": speakers, "items": [_item_view(i, m) for i in db.list_items(m["id"])]}


def _export_items(mid, status):
    items = db.list_items(mid)
    if status == "approved":
        return [i for i in items if i["status"] == "approved"]
    return [i for i in items if i["status"] != "rejected"]


def _download(content, media_type, filename):
    return Response(content, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


# ----------------------------------------------------------------- routes

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config():
    return {"pipeline_mode": ps.MODE, "n8n_configured": bool(os.getenv("N8N_WEBHOOK_URL")),
            "default_model": ps.DEFAULT_MODEL, "whisper_model": ps.WHISPER_MODEL}


@app.get("/api/meetings")
def list_meetings():
    return db.list_meetings()


@app.post("/api/meetings")
async def create_meeting(
    file: UploadFile = File(...),
    title: str = Form(""),
    meeting_date: str = Form(""),
    extractor: str = Form("llm"),
    verify: bool = Form(False),
    num_speakers: int = Form(0),
    model: str = Form(""),
):
    if extractor not in ("llm", "hybrid"):
        raise HTTPException(400, "extractor must be 'llm' or 'hybrid'")
    try:
        md = date.fromisoformat(meeting_date).isoformat() if meeting_date else date.today().isoformat()
    except ValueError:
        raise HTTPException(400, "meeting_date must look like 2026-11-30")
    name = file.filename or "recording"
    options = {"extractor": extractor, "verify": verify, "model": model.strip(),
               "num_speakers": num_speakers if num_speakers and num_speakers > 0 else None}
    mid = db.create_meeting(title.strip() or Path(name).stem, name, md, options)
    dest = ps.upload_path(db.get_meeting(mid))
    written, limit = 0, MAX_UPLOAD_MB * 1024 * 1024
    with open(dest, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > limit:
                out.close()
                db.delete_meeting(mid)
                shutil.rmtree(db.meeting_dir(mid), ignore_errors=True)
                raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB")
            out.write(chunk)
    if written == 0:
        db.delete_meeting(mid)
        raise HTTPException(400, "The uploaded file is empty")
    jobs.submit("full", mid)
    return {"id": mid}


@app.get("/api/meetings/{mid}")
def get_meeting(mid: str):
    return _full(_meeting_or_404(mid))


@app.delete("/api/meetings/{mid}")
def delete_meeting(mid: str):
    _meeting_or_404(mid)
    db.delete_meeting(mid)
    shutil.rmtree(db.meeting_dir(mid), ignore_errors=True)
    return {"ok": True}


class RosterBody(BaseModel):
    roster: dict[str, str]


@app.put("/api/meetings/{mid}/roster")
def save_roster(mid: str, body: RosterBody):
    _meeting_or_404(mid)
    roster = {k: v.strip() for k, v in body.roster.items() if v and v.strip()}
    db.update_meeting(mid, roster=roster)
    return {"ok": True, "roster": roster}


class ReextractBody(BaseModel):
    extractor: str | None = None
    verify: bool | None = None


@app.post("/api/meetings/{mid}/reextract")
def reextract(mid: str, body: ReextractBody = ReextractBody()):
    m = _meeting_or_404(mid)
    if not m["turns"]:
        raise HTTPException(400, "This meeting has no transcript yet.")
    if m["status"] in db.PROCESSING:
        raise HTTPException(409, "This meeting is still processing.")
    options = dict(m["options"])
    if body.extractor in ("llm", "hybrid"):
        options["extractor"] = body.extractor
    if body.verify is not None:
        options["verify"] = body.verify
    db.update_meeting(mid, options=options, status="queued", stage="Waiting in the queue", error="")
    jobs.submit("reextract", mid)
    return {"ok": True}


class ItemBody(BaseModel):
    task: str | None = None
    owner: str | None = None
    deadline: str | None = None
    status: str | None = None


@app.post("/api/meetings/{mid}/items")
def add_item(mid: str, body: ItemBody):
    m = _meeting_or_404(mid)
    if not (body.task or "").strip():
        raise HTTPException(400, "The task cannot be empty")
    iid = db.add_item(mid, body.task.strip(), body.owner or "", (body.deadline or "").strip() or None,
                      status="approved", source="manual")
    return _item_view(db.get_item(iid), m)


@app.patch("/api/items/{item_id}")
def patch_item(item_id: int, body: ItemBody):
    item = db.get_item(item_id)
    if not item:
        raise HTTPException(404, "Item not found")
    fields = {}
    if body.task is not None:
        if not body.task.strip():
            raise HTTPException(400, "The task cannot be empty")
        fields["task"] = body.task.strip()
    if body.owner is not None:
        fields["owner"] = body.owner
    if body.deadline is not None:
        fields["deadline"] = body.deadline.strip() or None
    if body.status is not None:
        if body.status not in ITEM_STATUSES:
            raise HTTPException(400, "status must be pending, approved or rejected")
        fields["status"] = body.status
    db.update_item(item_id, **fields)
    return _item_view(db.get_item(item_id), db.get_meeting(item["meeting_id"]))


@app.delete("/api/items/{item_id}")
def remove_item(item_id: int):
    db.delete_item(item_id)
    return {"ok": True}


@app.get("/api/meetings/{mid}/export.{fmt}")
def export(mid: str, fmt: str, status: str = Query("approved", pattern="^(approved|all)$")):
    m = _meeting_or_404(mid)
    items = _export_items(mid, status)
    base = "".join(c if c.isalnum() or c in "-_" else "_" for c in m["title"])[:40] or "meeting"
    if fmt == "json":
        return _download(JSONResponse(exporters.build_payload(m, items)).body, "application/json", f"{base}.json")
    if fmt == "csv":
        return _download(exporters.build_csv(m, items).encode("utf-8-sig"), "text/csv", f"{base}.csv")
    if fmt == "ics":
        ics, skipped = exporters.build_ics(m, items)
        resp = _download(ics.encode("utf-8"), "text/calendar", f"{base}.ics")
        resp.headers["X-Skipped-Items"] = str(len(skipped))
        return resp
    raise HTTPException(404, "Unknown export format")


@app.post("/api/meetings/{mid}/sync")
def sync(mid: str, status: str = Query("approved", pattern="^(approved|all)$")):
    url = os.getenv("N8N_WEBHOOK_URL")
    if not url:
        raise HTTPException(400, "N8N_WEBHOOK_URL is not set. Set it to your n8n webhook URL and restart the app.")
    m = _meeting_or_404(mid)
    items = _export_items(mid, status)
    if not items:
        raise HTTPException(400, "There are no approved items to send. Approve at least one item first.")
    try:
        code, text = exporters.post_json(url, exporters.build_payload(m, items))
    except Exception as e:
        raise HTTPException(502, f"Could not reach n8n: {e}")
    if code >= 400:
        raise HTTPException(502, f"n8n answered {code}: {text[:200]}")
    return {"ok": True, "sent": len(items), "n8n_status": code}


@app.post("/api/dev/echo")
async def dev_echo(payload: dict):
    """A stand-in for n8n: point N8N_WEBHOOK_URL here to test the sync button without n8n."""
    LAST_ECHO.clear()
    LAST_ECHO.update(payload)
    return {"received": len(payload.get("items", []))}


@app.get("/api/dev/echo")
def dev_echo_last():
    return LAST_ECHO
