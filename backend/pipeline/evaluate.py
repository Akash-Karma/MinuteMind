
"""
Scores extracted action items against hand-labeled gold data.

Optional gold items:
- Can count as correct predictions.
- Do not contribute to the recall denominator.
- Required gold items are matched first.
"""

import json
import re
import sys


STOP = {
    "the", "a", "an", "to", "for", "of", "and", "i", "will",
    "can", "we", "you", "our", "my", "that", "this", "it",
    "is", "be", "on", "in", "at", "by", "with", "sure",
    "okay", "right", "all", "up", "about", "what", "has",
    "have", "actually", "their", "they", "who", "do", "does"
}

DL_STOP = {
    "by", "before", "until", "on", "at", "the",
    "of", "in", "within"
}


def words(s):
    """Return meaningful task-description tokens."""
    return {
        w
        for w in re.findall(r"[a-z']+", (s or "").lower())
        if w not in STOP and len(w) > 2
    }


def dwords(s):
    """Return deadline tokens, preserving digits and short time values."""
    return {
        w
        for w in re.findall(r"[a-z0-9']+", (s or "").lower())
        if w not in DL_STOP
    }


def deadline_ok(pred, gold):
    return dwords(pred) == dwords(gold)


def task_similarity(pred, gold):
    """
    Conservative task comparison using token overlap and Dice similarity.

    Requires:
    - At least two shared meaningful words.
    - Dice similarity >= 0.50.
    """
    a = words(pred)
    b = words(gold)

    if not a or not b:
        return False

    overlap = len(a & b)
    dice = (2 * overlap) / (len(a) + len(b))

    return overlap >= 2 and dice >= 0.50


def is_match(pred, gold):
    """Check owner, deadline and task similarity."""
    return (
        pred.get("owner", "").strip().casefold()
        == gold.get("owner", "").strip().casefold()
        and deadline_ok(
            pred.get("deadline"),
            gold.get("deadline")
        )
        and task_similarity(
            pred.get("task", ""),
            gold.get("task", "")
        )
    )


def match_predictions(preds, golds):
    """
    Match each prediction to at most one gold item.

    Required gold items are matched before optional gold items.

    Returns:
        matched_required: set of required gold indices
        matched_optional: set of optional gold indices
        matched_predictions: set of prediction indices
    """
    required = [
        (i, g)
        for i, g in enumerate(golds)
        if not g.get("optional", False)
    ]

    optional = [
        (i, g)
        for i, g in enumerate(golds)
        if g.get("optional", False)
    ]

    used_gold = set()
    matched_required = set()
    matched_optional = set()
    matched_predictions = set()

    for pred_index, pred in enumerate(preds):

        # Match required tasks first.
        for gold_index, gold in required:
            if (
                gold_index not in used_gold
                and is_match(pred, gold)
            ):
                used_gold.add(gold_index)
                matched_required.add(gold_index)
                matched_predictions.add(pred_index)
                break

        else:
            # Only try optional tasks if no required task matched.
            for gold_index, gold in optional:
                if (
                    gold_index not in used_gold
                    and is_match(pred, gold)
                ):
                    used_gold.add(gold_index)
                    matched_optional.add(gold_index)
                    matched_predictions.add(pred_index)
                    break

    return (
        matched_required,
        matched_optional,
        matched_predictions
    )


def match_flags(preds, golds):
    """Return one boolean per prediction indicating whether it matched."""
    _, _, matched_predictions = match_predictions(preds, golds)

    return [
        i in matched_predictions
        for i in range(len(preds))
    ]


def score(preds, golds):
    """
    Calculate precision, recall and F1.

    Precision:
        Correct required + optional predictions / all predictions.

    Recall:
        Matched required gold items / required gold items.
    """
    required_count = sum(
        1 for g in golds
        if not g.get("optional", False)
    )

    (
        matched_required,
        matched_optional,
        matched_predictions
    ) = match_predictions(preds, golds)

    correct = (
        len(matched_required)
        + len(matched_optional)
    )

    precision = (
        correct / len(preds)
        if preds else 0.0
    )

    recall = (
        len(matched_required) / required_count
        if required_count else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    missed = [
        g
        for i, g in enumerate(golds)
        if (
            not g.get("optional", False)
            and i not in matched_required
        )
    ]

    unmatched_predictions = [
        p
        for i, p in enumerate(preds)
        if i not in matched_predictions
    ]

    return (
        precision,
        recall,
        f1,
        correct,
        missed,
        unmatched_predictions
    )


if __name__ == "__main__":

    if len(sys.argv) < 3:
        sys.exit(
            "Usage: python evaluate.py "
            "<predictions.json> <gold.json>"
        )

    with open(sys.argv[1], encoding="utf-8") as f:
        preds = json.load(f)

    with open(sys.argv[2], encoding="utf-8") as f:
        golds = json.load(f)

    p, r, f, tp, missed, unmatched = score(preds, golds)

    required_count = sum(
        1 for g in golds
        if not g.get("optional", False)
    )

    optional_count = len(golds) - required_count

    print(f"Predicted: {len(preds)}")
    print(f"Required gold: {required_count}")
    print(f"Optional gold: {optional_count}")
    print(f"Correct predictions: {tp}")

    print(f"Precision: {p:.3f}")
    print(f"Recall:    {r:.3f}")
    print(f"F1:        {f:.3f}")

    for g in missed:
        print(
            f"  MISSED: [{g['owner']}] "
            f"{g['task']} ({g.get('deadline')})"
        )

    for pred in unmatched:
        print(
            f"  NO MATCH: [{pred.get('owner')}] "
            f"{pred.get('task')} "
            f"(deadline: {pred.get('deadline')})"
        )
