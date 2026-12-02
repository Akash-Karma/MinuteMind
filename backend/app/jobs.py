"""One background worker. The GPU can only do one meeting at a time, so jobs run in a queue."""
import queue
import threading
import traceback

from . import db, pipeline_service as ps

_q = queue.Queue()
_started = False


def submit(kind, meeting_id):
    _q.put((kind, meeting_id))


def _loop():
    while True:
        kind, mid = _q.get()
        try:
            if kind == "full":
                ps.run_full(mid)
            elif kind == "reextract":
                ps.run_reextract(mid)
        except Exception as e:                      # show the reason in the UI instead of dying silently
            traceback.print_exc()
            db.update_meeting(mid, status="failed", stage="", error=str(e)[:600] or e.__class__.__name__)
        finally:
            _q.task_done()


def start():
    global _started
    if not _started:
        threading.Thread(target=_loop, daemon=True, name="minutemind-worker").start()
        _started = True
