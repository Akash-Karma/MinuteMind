"""
Runs the same transcript through several local Ollama models and scores each one.

Usage (from the project root, venv active, Ollama running):
  python backend/pipeline/compare_models.py transcript_merged.json data/labeled/test_sample_gold.json
  python backend/pipeline/compare_models.py transcript_merged.json data/labeled/test_sample_gold.json --models mistral llama3.2:3b

Models must already be pulled (ollama pull <name>). A model that is missing or
crashes is reported and skipped instead of stopping the whole run.
"""
import argparse
import json
import time

from extract import collapse_turns, extract_llm
from evaluate import score

DEFAULT_MODELS = ["mistral", "llama3.2:3b", "llama3.1:8b", "qwen2.5:7b"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript")
    ap.add_argument("gold")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    args = ap.parse_args(argv)

    turns = collapse_turns(json.load(open(args.transcript, encoding="utf-8")))
    golds = json.load(open(args.gold, encoding="utf-8"))

    rows = []
    for model in args.models:
        print(f"\n--- {model} ...", flush=True)
        t0 = time.time()
        try:
            preds = extract_llm(turns, model)
        except Exception as e:
            print(f"    skipped: {str(e)[:120]}")
            rows.append({"model": model, "error": str(e)[:120]})
            continue
        secs = time.time() - t0
        p, r, f, tp, missed = score(preds, golds)
        review = sum(1 for x in preds if x.get("needs_review"))
        rows.append({"model": model, "seconds": round(secs, 1), "predicted": len(preds),
                     "correct": tp, "precision": round(p, 2), "recall": round(r, 2),
                     "f1": round(f, 2), "needs_review": review, "items": preds})

    print("\n" + "=" * 78)
    print(f"{'model':<16}{'time(s)':>8}{'pred':>6}{'ok':>4}{'P':>6}{'R':>6}{'F1':>6}{'review':>8}")
    print("-" * 78)
    for r in rows:
        if "error" in r:
            print(f"{r['model']:<16}  (skipped: {r['error'][:45]})")
        else:
            print(f"{r['model']:<16}{r['seconds']:>8}{r['predicted']:>6}{r['correct']:>4}"
                  f"{r['precision']:>6}{r['recall']:>6}{r['f1']:>6}{r['needs_review']:>8}")
    with open("results_models.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print("\nSaved to results_models.json")


if __name__ == "__main__":
    main()
