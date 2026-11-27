"""
Phase 2: Action-item extraction from a speaker-labeled transcript.

Input : transcript_merged.json (output of diarize.py)
Output: action_items_<method>.json

Two approaches, so we can compare them in the evaluation:
  rules : regex baseline (fast, no model, noisy)
  llm   : local LLM via Ollama, forced to return JSON

Usage:
  python backend/pipeline/extract.py meeting01.json --method rules
  python backend/pipeline/extract.py meeting01.json --method llm --model mistral --roster roster_01.json
  python backend/pipeline/extract.py meeting01.json --method both
  python backend/pipeline/extract.py meeting01.json --method hybrid --roster roster_01.json
  python backend/pipeline/extract.py meeting01.json --show-windows
  python backend/pipeline/extract.py meeting01.json --method llm --roster roster_01.json --verify
  python backend/pipeline/extract.py meeting01.json --method llm --roster roster_01.json --verify-drop

Outputs are named after the transcript: meeting01.json -> action_items_meeting01_llm.json,
so runs on different meetings can never overwrite or be confused with each other.
"""
import argparse
import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------- shared

def collapse_turns(merged):
    """Group consecutive same-speaker segments into one turn each."""
    turns = []
    for seg in merged:
        if turns and turns[-1]["speaker"] == seg["speaker"]:
            turns[-1]["text"] += " " + seg["text"].strip()
        else:
            turns.append({"speaker": seg["speaker"], "start": seg["start"],
                          "text": seg["text"].strip()})
    return turns


def fmt_ts(sec):
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def turns_to_text(turns):
    return "\n".join(f"[{t['speaker']}, {fmt_ts(t['start'])}] {t['text']}" for t in turns)


def chunk_turns(turns, max_chars=3000):
    """Split long meetings into chunks of whole turns (no overlap yet)."""
    chunks, cur, size = [], [], 0
    for t in turns:
        n = len(t["text"]) + 20
        if cur and size + n > max_chars:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(t)
        size += n
    if cur:
        chunks.append(cur)
    return chunks


def dedupe(items):
    seen, out = set(), []
    for it in items:
        key = (it["owner"].lower(), re.sub(r"\W+", " ", it["task"].lower()).strip())
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out

# ---------------------------------------------------------- approach A: rules

DAYS = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
PART = r"(?:\s+(?:morning|afternoon|evening))?"
DEADLINE_RE = re.compile(
    rf"\b(?:(?:by|before|until)\s+(?:the\s+)?"
    rf"(?:end of (?:the )?(?:day|week|month)|eod|eow|tomorrow{PART}|next\s+\w+|{DAYS}{PART}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?(?:\s+of)?\s+\w+)"
    rf"|tomorrow{PART}|next\s+week|this\s+week|tonight)\b",
    re.I,
)
COMMIT_RE = re.compile(r"\b(?:i will|i'll|i am going to|i'm going to|i can|let me)\b", re.I)


def extract_rules(turns):
    items = []
    for t in turns:
        for sent in re.split(r"(?<=[.!?])\s+", t["text"]):
            if COMMIT_RE.search(sent):
                m = DEADLINE_RE.search(sent)
                items.append({
                    "task": sent.strip().rstrip("."),
                    "owner": t["speaker"],
                    "deadline": m.group(0) if m else None,
                    "evidence": sent.strip(),
                    "time": fmt_ts(t["start"]),
                    "method": "rules",
                })
    return dedupe(items)

# ------------------------------------------------------------ approach B: LLM

SYSTEM_PROMPT = """You extract action items from meeting transcripts.

Each transcript line looks like: [SPEAKER_00, 00:14] text

Return ONLY a JSON object in exactly this shape:
{"action_items": [{"task": "...", "owner": "...", "deadline": "..." or null, "evidence": "..."}]}

Rules:
1. Include only explicit commitments, or requests that someone clearly accepted. Skip general discussion, past events, and vague ideas.
2. "owner" is the speaker label (e.g. SPEAKER_01) of the person who commits. If one speaker asks someone to do something and another speaker agrees ("Sure, I will..."), the owner is the speaker who agreed.
3. If a person is addressed by name and the next speaker answers, that next speaker is that person.
4. "deadline" is ONLY the time phrase, copied exactly (e.g. "by Wednesday", "tomorrow afternoon"), or null. Never put a full sentence or the task in "deadline". Never invent or convert dates.
5. "task" is a short imperative phrase, e.g. "Send the demo slides draft".
6. "evidence" is the sentence the commitment came from.
7. "owner" must be exactly one of the valid speaker labels given with the transcript. Never invent a label.
8. If there are no action items, return {"action_items": []}.
9. Output the JSON object only. No explanations.

Example (illustration only, not part of the transcript you will receive):
[SPEAKER_00, 00:10] Dev, can you update the sales report?
[SPEAKER_01, 00:14] Yes, I'll update it by Monday.
Output: {"action_items": [{"task": "Update the sales report", "owner": "SPEAKER_01", "deadline": "by Monday", "evidence": "Yes, I'll update it by Monday."}]}"""


ROSTER_ADDENDUM = """

Extra rules, because a speaker roster is provided:
- A bare "Okay" or "Great" only counts as agreeing if the request was addressed to that speaker.
- If work is assigned by role or name ("As the designer, you will...", "Ana, you'll...") the owner is the speaker whose roster entry matches, even if that speaker only says "Okay" or says nothing.

Example 2 (illustration only):
Speaker roster: SPEAKER_00 = Sam, manager; SPEAKER_01 = Ana, designer; SPEAKER_02 = Raj, developer
[SPEAKER_00, 20:10] Ana, you'll draft the mockups by Friday, and Raj, you handle the API.
[SPEAKER_01, 20:15] Okay.
Output: {"action_items": [{"task": "Draft the mockups", "owner": "SPEAKER_01", "deadline": "by Friday", "evidence": "Ana, you'll draft the mockups by Friday"}, {"task": "Handle the API", "owner": "SPEAKER_02", "deadline": null, "evidence": "Raj, you handle the API"}]}"""


def system_prompt(roster=None):
    """Base prompt for every run; the role-assignment rules only when a roster is given."""
    return SYSTEM_PROMPT + (ROSTER_ADDENDUM if roster else "")


REQUEST_RE = re.compile(r"\b(?:can you|could you|would you|will you|please)\b", re.I)


def _norm(t):
    return re.sub(r"\W+", " ", t.lower()).strip()


_STOP = {"the", "a", "an", "to", "for", "of", "and", "will", "can", "you", "i", "we", "our",
         "that", "this", "it", "is", "be", "on", "in", "at", "by", "with", "sure", "okay"}


def _toks(t):
    return {w for w in re.findall(r"[a-z']+", t.lower()) if w not in _STOP and len(w) > 2}


def _locate(item, turns):
    """Find the turn the commitment came from. Returns (index, mode) or None.
    exact: evidence sits inside one turn | span: evidence covers several turns (the last
    is the acceptance) | fuzzy: best word overlap with the evidence/task text."""
    evidence = item.get("evidence", "")
    ev = _norm(evidence)
    if ev:
        for i, t in enumerate(turns):
            if ev in _norm(t["text"]):
                return i, "exact"
        sents = [x for x in (_norm(y) for y in re.split(r"(?<=[.!?])\s+", evidence)) if len(x) > 3]
        hits = [i for i, t in enumerate(turns) if any(x in _norm(t["text"]) for x in sents)]
        if len(hits) >= 2:
            return hits[-1], "span"
        if len(hits) == 1:
            return hits[0], "exact"
    query = _toks(evidence) | _toks(item.get("task", ""))
    best, best_i = 0.0, None
    for i, t in enumerate(turns):
        score = len(query & _toks(t["text"])) / len(query) if query else 0.0
        if score > best:
            best, best_i = score, i
    return (best_i, "fuzzy") if best_i is not None and best >= 0.5 else None


def fix_owner(item, turns, valid):
    """Guardrail: the owner must be a real speaker label.
    If not, locate the turn the commitment came from. If that turn is a request
    ("can you ..."), the owner is the next speaker, who accepted it. The original
    value is kept in owner_raw and the item is flagged needs_review."""
    base = re.split(r"[\s(,:]", item["owner"].strip(), maxsplit=1)[0].upper()
    if base in valid:
        item["owner"] = base
        return item
    item["owner_raw"] = item["owner"]
    loc = _locate(item, turns)
    if loc is None:
        item["owner"] = "UNKNOWN"
    else:
        idx, mode = loc
        asked = item.get("evidence", "") if mode == "exact" else (turns[idx]["text"] if mode == "fuzzy" else "")
        if asked and REQUEST_RE.search(asked) and idx + 1 < len(turns):
            idx += 1
        item["owner"] = turns[idx]["speaker"]
    item["needs_review"] = True
    return item


TIME_HINT_RE = re.compile(
    rf"\b(?:{DAYS}|today|tomorrow|tonight|morning|afternoon|evening|noon|midnight|week|weekend|month|year"
    r"|eod|eow|eom|asap|soon|next|end of|in\s+\d+\s*(?:minutes?|mins?|hours?|days?|weeks?|months?)"
    r"|\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}(?:st|nd|rd|th)"
    r"|(?:january|february|march|april|june|july|august|september|october|november|december)"
    r"|may\s+\d{1,2})\b",
    re.I,
)


def clean_deadline(dl):
    """Guardrail: the deadline field must be a time phrase, not a sentence or a random word.
    Small models sometimes put words like "actually" or "when needed" there."""
    if not dl:
        return None
    dl = str(dl).strip()
    if dl.lower() in {"null", "none", "n/a", ""}:
        return None
    m = DEADLINE_RE.search(dl)
    if m:
        return m.group(0)
    if len(dl.split()) <= 5 and TIME_HINT_RE.search(dl):
        return dl
    return None


def parse_llm_json(raw, turns=None):
    """Tolerant parser: handles code fences and stray text around the JSON."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return []
    items = data.get("action_items", []) if isinstance(data, dict) else []
    clean = []
    for it in items:
        if isinstance(it, dict) and it.get("task") and it.get("owner"):
            clean.append({
                "task": str(it["task"]).strip(),
                "owner": str(it["owner"]).strip(),
                "deadline": clean_deadline(it.get("deadline")),
                "evidence": str(it.get("evidence", "")).strip(),
                "method": "llm",
            })
    if turns:
        valid = {t["speaker"] for t in turns}
        clean = [fix_owner(it, turns, valid) for it in clean]
    return clean


def build_user_message(valid, chunk, roster=None):
    header = f"Valid speaker labels: {', '.join(valid)}"
    if roster:
        header += "\nSpeaker roster (who is who): " + "; ".join(
            f"{k} = {v}" for k, v in sorted(roster.items()))
    return header + "\n\nTranscript:\n" + turns_to_text(chunk)


def extract_llm(turns, model="mistral", roster=None, chunks=None):
    import ollama  # imported here so the rules method works without Ollama
    items = []
    valid = sorted({t["speaker"] for t in turns})
    for chunk in (chunks if chunks is not None else chunk_turns(turns)):
        resp = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt(roster)},
                {"role": "user", "content": build_user_message(valid, chunk, roster)},
            ],
            format="json",
            options={"temperature": 0, "seed": 42, "num_ctx": 4096},
        )
        items.extend(parse_llm_json(resp["message"]["content"], turns))
    return dedupe(items)

# ------------------------------------------------------- approach C: hybrid

CUE_RE = re.compile(
    r"\b(?:i will|i'll|i am going to|i'm going to|let me|i can|"
    r"you will|you'll|you are going to|you're going to|you need to|you should|you have to|"
    r"can you|could you|would you|will you|please|"
    r"we need to|we have to|we should|we will|we'll|need to|needs to|has to|have to|must|"
    r"going to be (?:working|doing|looking|thinking|preparing|sending))\b",
    re.I,
)


def _has_cue(sentence):
    return bool(CUE_RE.search(sentence) or DEADLINE_RE.search(sentence))


def candidate_turn_indices(turns):
    """Turns containing at least one sentence with a commitment, assignment, obligation or deadline cue."""
    return [i for i, t in enumerate(turns)
            if any(_has_cue(x) for x in re.split(r"(?<=[.!?])\s+", t["text"]))]


def candidate_windows(turns, context=1, max_chars=3000):
    """Candidate turns plus `context` turns on each side (a request and its acceptance are
    often neighbours), overlapping windows merged. Chatter far from any cue is never shown to the model."""
    idx = candidate_turn_indices(turns)
    spans = []
    for i in idx:
        lo, hi = max(0, i - context), min(len(turns) - 1, i + context)
        if spans and lo <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], hi)
        else:
            spans.append([lo, hi])
    windows = []
    for lo, hi in spans:
        windows.extend(chunk_turns(turns[lo:hi + 1], max_chars))
    return windows


def extract_hybrid(turns, model="mistral", roster=None):
    """Cues find where to look; the LLM only reads those windows and structures the items."""
    items = extract_llm(turns, model, roster, chunks=candidate_windows(turns))
    for it in items:
        it["method"] = "hybrid"
    return items


def show_windows(turns):
    cand = candidate_turn_indices(turns)
    wins = candidate_windows(turns)
    total = sum(len(t["text"]) for t in turns) or 1
    kept = sum(len(t["text"]) for w in wins for t in w)
    print(f"turns: {len(turns)} | candidate turns: {len(cand)} | windows: {len(wins)}")
    print(f"transcript shown to the model: {kept}/{total} characters ({100 * kept / total:.0f}%)")
    for k, w in enumerate(wins, 1):
        print(f"\n--- window {k}: {fmt_ts(w[0]['start'])} to {fmt_ts(w[-1]['start'])} ({len(w)} turns)")
        for t in w:
            mark = "*" if any(_has_cue(x) for x in re.split(r"(?<=[.!?])\s+", t["text"])) else " "
            print(f" {mark} [{t['speaker']}, {fmt_ts(t['start'])}] {t['text'][:90]}")
    print("\n(* = turn with a cue; unmarked turns are context)")


# ------------------------------------------------------------ verification pass

VERIFY_PROMPT = """You classify ONE candidate action item taken from a meeting transcript.

Answer with ONLY this JSON object:
{"label": "follow_up" or "in_meeting" or "vague", "reason": "short reason"}

- "follow_up": someone clearly commits to, or is clearly assigned, work to be done after this meeting ends (things to send, book, prepare, build, fix, think about or deliver).
- "in_meeting": an activity happening during the meeting itself: icebreakers, drawing exercises, agenda items ("let's discuss the finance"), questions, anything the speakers are doing right now.
- "vague": a suggestion, idea, opinion or hedged remark that nobody clearly commits to."""


def _parse_verdict(raw):
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None


def verify_items(items, turns, model="mistral", drop=False):
    """Second pass: classify each extracted item as follow_up / in_meeting / vague.
    Default is to FLAG doubtful items (needs_review, verifier_label, verifier_reason) and keep
    them, so a user can decide on the review screen. With drop=True, flagged items are removed,
    except items that carry a spoken deadline (a deadline is strong evidence of follow-up work).
    An unreadable answer keeps the item and marks verified=False. Returns (kept, dropped)."""
    import ollama
    kept, dropped = [], []
    for it in items:
        loc = _locate(it, turns)
        if loc:
            ctx = turns_to_text(turns[max(0, loc[0] - 1): loc[0] + 2])
        else:
            ctx = it.get("evidence", "")
        msg = (f"Candidate action item:\n  task: {it['task']}\n  owner: {it['owner']}\n"
               f"  evidence: {it.get('evidence', '')}\n\nTranscript context:\n{ctx}")
        resp = ollama.chat(
            model=model,
            messages=[{"role": "system", "content": VERIFY_PROMPT},
                      {"role": "user", "content": msg}],
            format="json",
            options={"temperature": 0, "seed": 42, "num_ctx": 4096},
        )
        verdict = _parse_verdict(resp["message"]["content"])
        label = str(verdict.get("label", "")).strip().lower() if verdict else ""
        if label not in {"follow_up", "in_meeting", "vague"}:
            it["verified"] = False
            kept.append(it)
            continue
        it["verified"] = True
        if label == "follow_up":
            kept.append(it)
            continue
        it["verifier_label"] = label
        it["verifier_reason"] = str(verdict.get("reason", ""))[:120]
        it["needs_review"] = True
        if drop and not it.get("deadline"):
            dropped.append(it)
        else:
            kept.append(it)
    return kept, dropped


# ------------------------------------------------------------------- CLI

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript", help="transcript_merged.json from diarize.py")
    ap.add_argument("--method", choices=["rules", "llm", "hybrid", "both"], default="both")
    ap.add_argument("--model", default="mistral")
    ap.add_argument("--roster", help="JSON file mapping speaker labels to names/roles (llm only)")
    ap.add_argument("--out", help="output file (only with a single --method)")
    ap.add_argument("--show-windows", action="store_true",
                    help="print the transcript windows the hybrid method would send to the model, then exit (no model call)")
    ap.add_argument("--verify", action="store_true",
                    help="second LLM pass that FLAGS in-meeting activities and vague items (llm only)")
    ap.add_argument("--verify-drop", action="store_true",
                    help="like --verify, but also removes flagged items that have no spoken deadline")
    args = ap.parse_args()

    with open(args.transcript, encoding="utf-8") as f:
        turns = collapse_turns(json.load(f))

    roster = None
    if args.roster:
        with open(args.roster, encoding="utf-8") as f:
            roster = json.load(f)
        unknown = set(roster) - {t["speaker"] for t in turns}
        if unknown:
            print(f"Warning: roster has labels not in the transcript: {sorted(unknown)}")

    if args.show_windows:
        show_windows(turns)
        sys.exit(0)

    methods = ["rules", "llm"] if args.method == "both" else [args.method]
    stem = Path(args.transcript).stem
    print(f"Transcript: {args.transcript}" + (f" | roster: {args.roster}" if roster else ""))
    for m in methods:
        if m == "rules":
            items = extract_rules(turns)
        elif m == "hybrid":
            items = extract_hybrid(turns, args.model, roster)
        else:
            items = extract_llm(turns, args.model, roster)
        dropped = []
        if m in ("llm", "hybrid") and (args.verify or args.verify_drop):
            items, dropped = verify_items(items, turns, args.model, drop=args.verify_drop)
        out = args.out if (args.out and len(methods) == 1) else f"action_items_{stem}_{m}.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
        print(f"\n=== {m.upper()}: {len(items)} action item(s) -> {out}")
        for i, it in enumerate(items, 1):
            flag = f"  [flag: {it['verifier_label']}]" if it.get("verifier_label") else ""
            print(f"{i}. [{it['owner']}] {it['task']}  | deadline: {it['deadline']}{flag}")
        if dropped:
            dpath = out.replace(".json", "_dropped.json")
            with open(dpath, "w", encoding="utf-8") as f:
                json.dump(dropped, f, indent=2, ensure_ascii=False)
            print(f"  Dropped by verifier ({len(dropped)}) -> {dpath}")
            for it in dropped:
                print(f"  - [{it['owner']}] {it['task']}  ({it.get('verifier_reason', '')})")