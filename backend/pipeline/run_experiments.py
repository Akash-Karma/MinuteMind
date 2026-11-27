"""
Runs the experiments in one command.

For each case (transcript + gold file + optional roster) the local model extracts action
items N times. The verifier is then applied in drop mode to the SAME extraction, so
"plain" and "verify-drop" are a fair paired comparison. Small local models are not
perfectly repeatable, so each number is reported as mean (min-max) over the runs.

Usage (project root, venv active, Ollama running):
  python backend/pipeline/run_experiments.py                       # experiments.json, 3 runs
  python backend/pipeline/run_experiments.py --runs 5 --model mistral

Cases whose gold file does not exist yet are skipped. Results are saved to
experiment_results_<model>.json (one file per model) so they can go straight into the report.
"""
import argparse
import copy
import json
import os
import time

from extract import collapse_turns, extract_llm, extract_hybrid, verify_items
from evaluate import is_match


def match_flags(preds, golds):
    """For each prediction: does it match a gold item (each gold item used at most once)?"""
    used, flags = set(), []
    for p in preds:
        hit = False
        for i, g in enumerate(golds):
            if i not in used and is_match(p, g):
                used.add(i)
                hit = True
                break
        flags.append(hit)
    return flags


def prf(n_pred, n_gold, tp):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def one_run(turns, golds, model, roster, extractor="llm"):
    t0 = time.time()
    extract = extract_hybrid if extractor == "hybrid" else extract_llm
    items = extract(turns, model, roster)
    plain = prf(len(items), len(golds), sum(match_flags(items, golds)))

    verified = copy.deepcopy(items)
    full_flags = match_flags(verified, golds)          # match info per item, before dropping
    kept, dropped = verify_items(verified, turns, model, drop=True)
    drop = prf(len(kept), len(golds), sum(match_flags(kept, golds)))

    flagged = [(it, ok) for it, ok in zip(verified, full_flags) if it.get("verifier_label")]
    return {
        "seconds": round(time.time() - t0, 1),
        "n_items": len(items),
        "plain": plain,
        "drop": drop,
        "flagged_wrong": sum(1 for _, ok in flagged if not ok),   # flagged and really wrong: good
        "flagged_real": sum(1 for _, ok in flagged if ok),        # flagged but really correct: bad
        "items": items,
    }


def span(values):
    return f"{sum(values) / len(values):.2f} ({min(values):.2f}-{max(values):.2f})"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="experiments.json")
    ap.add_argument("--model", default="mistral")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--extractor", choices=["llm", "hybrid"], default="llm")
    args = ap.parse_args(argv)

    cases = json.load(open(args.config, encoding="utf-8"))
    results = {}
    for case in cases:
        name = case["name"]
        if not os.path.exists(case["gold"]):
            print(f"\n[{name}] skipped: gold file not found ({case['gold']})")
            continue
        turns = collapse_turns(json.load(open(case["transcript"], encoding="utf-8")))
        golds = json.load(open(case["gold"], encoding="utf-8"))
        roster = json.load(open(case["roster"], encoding="utf-8")) if case.get("roster") else None
        runs = []
        for k in range(1, args.runs + 1):
            print(f"\n[{name}] run {k}/{args.runs} ...", flush=True)
            r = one_run(turns, golds, args.model, roster, args.extractor)
            print(f"    {r['seconds']}s, {r['n_items']} items, plain F1 {r['plain'][2]:.2f}, "
                  f"drop F1 {r['drop'][2]:.2f}")
            runs.append(r)
        results[name] = {"model": args.model, "gold_items": len(golds), "runs": runs}

    if not results:
        print("\nNothing to report. Check the gold file paths in", args.config)
        return

    print("\n" + "=" * 100)
    print(f"model: {args.model}   extractor: {args.extractor}   runs per case: {args.runs}   values: mean (min-max)")
    print("=" * 100)
    print(f"{'case':<11}{'mode':<7}{'precision':<18}{'recall':<18}{'F1':<18}{'verifier flags (wrong/real)'}")
    print("-" * 100)
    for name, res in results.items():
        runs = res["runs"]
        wrong = sum(r["flagged_wrong"] for r in runs)
        real = sum(r["flagged_real"] for r in runs)
        for mode in ("plain", "drop"):
            P, R, F = (span([r[mode][i] for r in runs]) for i in range(3))
            tail = f"{wrong} flagged wrong / {real} flagged real (all runs)" if mode == "drop" else ""
            print(f"{name:<11}{mode:<7}{P:<18}{R:<18}{F:<18}{tail}")
    print("\nplain = extraction only | drop = extraction + verifier that removes flagged items")
    print("'flagged real' counts correct items the verifier wrongly doubted: it should be 0.")
    suffix = "" if args.extractor == "llm" else f"_{args.extractor}"
    out = f"experiment_results_{args.model.replace(':', '-')}{suffix}.json"   # one file per model, ':' is not allowed in Windows names
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()