
"""
Runs repeated action-item extraction experiments using local Ollama models.

For each case (transcript + gold file + optional roster):
  1. Extract action items N times.
  2. Evaluate extraction using the shared evaluator.
  3. Apply the verifier in flag-only mode.
  4. Measure how often the verifier flags correct and incorrect predictions.

The primary reported metrics are from plain extraction.
Verifier flagging is evaluated separately; it does not silently remove
predictions from the primary results.

Optional gold items:
  - Can count as correct predictions for precision.
  - Do not contribute to the recall denominator.
  - Are handled by evaluate.py.

Usage (from project root, venv active, Ollama running):
  python backend/pipeline/run_experiments.py
  python backend/pipeline/run_experiments.py --runs 5 --model mistral
  python backend/pipeline/run_experiments.py --extractor hybrid

Cases whose gold file does not exist are skipped.

Results are saved to:
  experiment_results_<model>.json
  experiment_results_<model>_hybrid.json
"""

import argparse
import copy
import json
import os
import time

from extract import (
    collapse_turns,
    extract_llm,
    extract_hybrid,
    verify_items,
)

from evaluate import (
    score as score_items,
    match_flags as evaluator_match_flags,
)


def match_flags(preds, golds):
    """
    Uses the same matching logic as evaluate.py.

    Each gold item can match at most one prediction.
    Optional gold items are handled by the shared evaluator.
    """
    return evaluator_match_flags(preds, golds)


def one_run(turns, golds, model, roster, extractor="llm"):
    """
    Executes one extraction run and evaluates it.

    Verifier is used in flag-only mode. It does not remove predictions.
    """
    t0 = time.time()

    extract = extract_hybrid if extractor == "hybrid" else extract_llm

    # Step 1: Extract action items.
    items = extract(turns, model, roster)

    # Step 2: Evaluate extraction using the shared evaluator.
    # score_items returns:
    # precision, recall, f1, correct, missed, unmatched
    plain_result = score_items(items, golds)
    plain = plain_result[:3]

    # Step 3: Apply verifier in flag-only mode.
    # Work on a copy so the original extraction remains unchanged.
    verified = copy.deepcopy(items)

    verify_items(
        verified,
        turns,
        model,
        drop=False
    )

    # Step 4: Check which predictions the verifier flagged.
    # A flagged item is considered:
    # - flagged_wrong: it did not match any gold item
    # - flagged_real: it matched a gold item, so the verifier doubted a correct item
    full_flags = match_flags(verified, golds)

    flagged = [
        (item, is_correct)
        for item, is_correct in zip(verified, full_flags)
        if item.get("verifier_label")
    ]

    flagged_wrong = sum(
        1 for _, is_correct in flagged
        if not is_correct
    )

    flagged_real = sum(
        1 for _, is_correct in flagged
        if is_correct
    )

    return {
        "seconds": round(time.time() - t0, 1),
        "n_items": len(items),

        "plain": plain,

        "flagged_count": len(flagged),
        "flagged_wrong": flagged_wrong,
        "flagged_real": flagged_real,

        "items": items,
        "verified_items": verified,
    }


def span(values):
    """Returns mean (minimum-maximum) for a list of numeric values."""
    if not values:
        return "N/A"

    return (
        f"{sum(values) / len(values):.2f} "
        f"({min(values):.2f}-{max(values):.2f})"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run repeated MinuteMind extraction experiments."
    )

    ap.add_argument(
        "--config",
        default="experiments.json",
        help="Path to experiment configuration JSON."
    )

    ap.add_argument(
        "--model",
        default="mistral",
        help="Ollama model name."
    )

    ap.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of repeated runs per case."
    )

    ap.add_argument(
        "--extractor",
        choices=["llm", "hybrid"],
        default="llm",
        help="Extraction method."
    )

    args = ap.parse_args(argv)

    if args.runs < 1:
        ap.error("--runs must be at least 1.")

    if not os.path.exists(args.config):
        ap.error(f"Configuration file not found: {args.config}")

    with open(args.config, encoding="utf-8") as f:
        cases = json.load(f)

    results = {}

    for case in cases:
        name = case["name"]

        transcript_path = case["transcript"]
        gold_path = case["gold"]
        roster_path = case.get("roster")

        # Skip cases without gold labels.
        if not os.path.exists(gold_path):
            print(
                f"\n[{name}] skipped: gold file not found "
                f"({gold_path})"
            )
            continue

        if not os.path.exists(transcript_path):
            print(
                f"\n[{name}] skipped: transcript not found "
                f"({transcript_path})"
            )
            continue

        print(f"\nLoading case: {name}")

        with open(transcript_path, encoding="utf-8") as f:
            transcript = json.load(f)

        with open(gold_path, encoding="utf-8") as f:
            golds = json.load(f)

        turns = collapse_turns(transcript)

        roster = None

        if roster_path:
            if not os.path.exists(roster_path):
                print(
                    f"[{name}] warning: roster not found "
                    f"({roster_path}); continuing without roster."
                )
            else:
                with open(roster_path, encoding="utf-8") as f:
                    roster = json.load(f)

        required_count = sum(
            1 for item in golds
            if not item.get("optional", False)
        )

        optional_count = len(golds) - required_count

        runs = []

        for k in range(1, args.runs + 1):
            print(
                f"\n[{name}] run {k}/{args.runs} ...",
                flush=True
            )

            result = one_run(
                turns,
                golds,
                args.model,
                roster,
                args.extractor
            )

            precision, recall, f1 = result["plain"]

            print(
                f"    {result['seconds']}s, "
                f"{result['n_items']} items, "
                f"precision {precision:.2f}, "
                f"recall {recall:.2f}, "
                f"F1 {f1:.2f}"
            )

            print(
                f"    verifier flagged "
                f"{result['flagged_wrong']} incorrect and "
                f"{result['flagged_real']} correct items"
            )

            runs.append(result)

        results[name] = {
            "model": args.model,
            "extractor": args.extractor,
            "gold_items": len(golds),
            "required_gold_items": required_count,
            "optional_gold_items": optional_count,
            "runs": runs,
        }

    if not results:
        print(
            "\nNothing to report. Check the transcript and gold file "
            f"paths in {args.config}."
        )
        return

    # Print experiment summary.
    print("\n" + "=" * 110)

    print(
        f"Model: {args.model}   "
        f"Extractor: {args.extractor}   "
        f"Runs per case: {args.runs}"
    )

    print("Metrics: mean (min-max)")

    print("=" * 110)

    print(
        f"{'Case':<15}"
        f"{'Precision':<22}"
        f"{'Recall':<22}"
        f"{'F1':<22}"
        f"{'Verifier flags (wrong/real)'}"
    )

    print("-" * 110)

    for name, case_result in results.items():
        runs = case_result["runs"]

        precision_values = [
            run["plain"][0]
            for run in runs
        ]

        recall_values = [
            run["plain"][1]
            for run in runs
        ]

        f1_values = [
            run["plain"][2]
            for run in runs
        ]

        wrong = sum(
            run["flagged_wrong"]
            for run in runs
        )

        real = sum(
            run["flagged_real"]
            for run in runs
        )

        print(
            f"{name:<15}"
            f"{span(precision_values):<22}"
            f"{span(recall_values):<22}"
            f"{span(f1_values):<22}"
            f"{wrong} wrong / {real} real"
        )

        print(
            f"    Required gold: {case_result['required_gold_items']} | "
            f"Optional gold: {case_result['optional_gold_items']}"
        )

    print("\n" + "=" * 110)

    print("plain = extraction-only evaluation.")
    print("Verifier flags are reported separately and do not affect plain metrics.")
    print(
        "'flagged wrong' = verifier flagged a prediction that did not match gold."
    )
    print(
        "'flagged real' = verifier flagged a prediction that matched gold."
    )

    # Save results.
    suffix = (
        ""
        if args.extractor == "llm"
        else f"_{args.extractor}"
    )

    safe_model_name = args.model.replace(":", "-")

    output_path = (
        f"experiment_results_{safe_model_name}{suffix}.json"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
