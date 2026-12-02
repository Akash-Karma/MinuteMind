"""Exports: JSON payload (for n8n), CSV, and an iCalendar (.ics) file any calendar app can import."""
import csv
import io
import json
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

from . import dates


def display_name(owner, roster):
    """'SPEAKER_01' -> 'David' when the roster says 'David, industrial designer'."""
    text = (roster or {}).get(owner, "")
    return text.split(",")[0].strip() or owner


def due(item, meeting_date):
    try:
        ref = date.fromisoformat(meeting_date)
    except (TypeError, ValueError):
        ref = date.today()
    r = dates.resolve_deadline(item.get("deadline"), ref)
    if not r:
        return None
    return {"date": r["date"].isoformat(), "time": r["time"]}


def build_payload(meeting, items):
    roster = meeting.get("roster") or {}
    out = []
    for it in items:
        d = due(it, meeting["meeting_date"])
        out.append({
            "id": it["id"], "task": it["task"], "owner": display_name(it["owner"], roster),
            "owner_label": it["owner"], "deadline_text": it["deadline"],
            "due_date": d["date"] if d else None, "due_time": d["time"] if d else None,
            "evidence": it["evidence"], "needs_review": bool(it["needs_review"]),
        })
    return {"source": "minutemind",
            "meeting": {"id": meeting["id"], "title": meeting["title"], "date": meeting["meeting_date"]},
            "items": out}


def build_csv(meeting, items):
    roster = meeting.get("roster") or {}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["task", "owner", "deadline_text", "due_date", "due_time", "evidence", "status"])
    for it in items:
        d = due(it, meeting["meeting_date"]) or {}
        w.writerow([it["task"], display_name(it["owner"], roster), it["deadline"] or "",
                    d.get("date", ""), d.get("time") or "", it["evidence"], it["status"]])
    return buf.getvalue()


def _esc(s):
    return (str(s).replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
            .replace("\r\n", "\\n").replace("\n", "\\n"))


def _fold(line):
    """RFC 5545: lines are at most 75 octets; continuation lines start with a space."""
    out, cur, size = [], "", 0
    for ch in line:
        n = len(ch.encode("utf-8"))
        if size + n > 74:
            out.append(cur)
            cur, size = " ", 1
        cur += ch
        size += n
    out.append(cur)
    return "\r\n".join(out)


def build_ics(meeting, items):
    """One event per item that has a resolvable date. Returns (ics_text, skipped_items)."""
    roster = meeting.get("roster") or {}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//MinuteMind//Prototype//EN", "CALSCALE:GREGORIAN"]
    skipped = []
    for it in items:
        d = due(it, meeting["meeting_date"])
        if not d:
            skipped.append(it)
            continue
        day = date.fromisoformat(d["date"])
        lines += ["BEGIN:VEVENT", f"UID:minutemind-{meeting['id']}-{it['id']}@local", f"DTSTAMP:{stamp}"]
        if d["time"]:
            hh, mm = map(int, d["time"].split(":"))
            lines += [f"DTSTART:{day.strftime('%Y%m%d')}T{hh:02d}{mm:02d}00", "DURATION:PT30M"]
        else:
            lines += [f"DTSTART;VALUE=DATE:{day.strftime('%Y%m%d')}",
                      f"DTEND;VALUE=DATE:{(day + timedelta(days=1)).strftime('%Y%m%d')}"]
        owner = display_name(it["owner"], roster)
        lines.append(f"SUMMARY:{_esc(it['task'] + (' (' + owner + ')' if owner else ''))}")
        desc = f"From meeting: {meeting['title']}"
        if it["deadline"]:
            desc += f"\nSaid: {it['deadline']}"
        if it["evidence"]:
            desc += f"\nEvidence: {it['evidence']}"
        lines += [f"DESCRIPTION:{_esc(desc)}", "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return "\r\n".join(_fold(l) for l in lines) + "\r\n", skipped


def post_json(url, payload, timeout=15):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(500).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(500).decode("utf-8", "replace")
