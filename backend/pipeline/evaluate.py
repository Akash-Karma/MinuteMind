"""
Scores extracted action items against a hand-labeled gold file.

Matching rule (deliberately simple, review misses by hand):
  a prediction matches a gold item if
    - the owner is the same, AND
    - the deadlines are the same phrase (ignoring filler words like "by"), AND
    - they share at least one content word in the task text.
Each gold item can be matched once.

Usage:
  python backend/pipeline/evaluate.py action_items_llm.json data/labeled/test_sample_gold.json
"""
import json
import re
import sys

STOP = {"the", "a", "an", "to", "for", "of", "and", "i", "will", "can", "we", "you",
        "our", "my", "that", "this", "it", "is", "be", "on", "in", "at", "by", "with",
        "sure", "okay", "right", "all", "up"}

# Filler words ignored when comparing deadline phrases. Digits and short tokens are kept
# on purpose, so "by 5pm" and "by 3pm" are different deadlines.
DL_STOP = {"by", "before", "until", "on", "at", "the", "of", "in", "within"}


def words(s):
    """Content words of a task description."""
    return {w for w in re.findall(r"[a-z']+", (s or "").lower()) if w not in STOP and len(w) > 2}


def dwords(s):
    """Tokens of a deadline phrase (keeps digits and short tokens)."""
    return {w for w in re.findall(r"[a-z0-9']+", (s or "").lower()) if w not in DL_STOP}


def deadline_ok(pred, gold):
    return dwords(gold) == dwords(pred)


def is_match(pred, gold):
    return (pred["owner"].lower() == gold["owner"].lower()
            and deadline_ok(pred.get("deadline"), gold.get("deadline"))
            and bool(words(pred["task"]) & words(gold["task"])))


def score(preds, golds):
    used, tp = set(), 0
    for p in preds:
        for i, g in enumerate(golds):
            if i not in used and is_match(p, g):
                used.add(i)
                tp += 1
                break
    precision = tp / len(preds) if preds else 0.0
    recall = tp / len(golds) if golds else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    missed = [g for i, g in enumerate(golds) if i not in used]
    return precision, recall, f1, tp, missed


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("Usage: python evaluate.py <predictions.json> <gold.json>")
    preds = json.load(open(sys.argv[1], encoding="utf-8"))
    golds = json.load(open(sys.argv[2], encoding="utf-8"))
    p, r, f, tp, missed = score(preds, golds)
    print(f"Predicted: {len(preds)} | Gold: {len(golds)} | Correct: {tp}")
    print(f"Precision: {p:.2f}  Recall: {r:.2f}  F1: {f:.2f}")
    for g in missed:
        print(f"  MISSED: [{g['owner']}] {g['task']} ({g.get('deadline')})")
    for q in preds:
        if not any(is_match(q, g) for g in golds):
            print(f"  NO MATCH: [{q['owner']}] {q['task']} (deadline: {q.get('deadline')})")