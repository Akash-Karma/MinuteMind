"""
Word error rate of the Whisper transcript against a reference script.

Reads the reference in the "* **Name:** text" markdown format (headers, the speaker list and
horizontal rules are ignored), reads the hypothesis from a merged transcript JSON (or a .txt),
normalises both (lower case, punctuation, filler words such as um/uh, small numbers) and prints
WER with the substitution / deletion / insertion counts.

Usage (project root, venv active):
  python backend/pipeline/wer_check.py data/reference/meeting01_reference.md meeting01.json
  python backend/pipeline/wer_check.py REF HYP --end-phrase "this has turned itself off"
  python backend/pipeline/wer_check.py REF HYP --start-phrase "in between now and then" --end-phrase "emailed to you"
  python backend/pipeline/wer_check.py REF HYP --show-errors 40
  python backend/pipeline/wer_check.py REF HYP --collapse-repeats --diagnose

--start-phrase / --end-phrase cut BOTH texts to the same region (first occurrence of each phrase),
which also lets you score one section, for example only the wrap-up where the action items are.
--collapse-repeats merges immediately repeated words ("the the", from "the--the") in both texts. Whisper
writes fluent text and drops stutters, so a verbatim reference makes it look worse than it is for our purpose.
--diagnose shows WHERE the deleted words are (per tenth of the meeting) and the longest differing spans.
Caution: WER is only as trustworthy as the reference. Spot-check the reference against the audio.
"""
import argparse
import json
import re

import jiwer

FILLERS = {"um", "uh", "mhm", "hmm", "erm", "uhm", "mm"}
ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}


def number_word(n):
    if n < 20:
        return ONES[n]
    t, o = divmod(n, 10)
    return TENS[t] + (" " + ONES[o] if o else "")


def normalise(text):
    text = text.lower().replace("*", " ")
    text = re.sub(r"[\u2013\u2014\-]", " ", text)                 # dashes and hyphens
    text = re.sub(r"(\d)\.(\d)", r"\1 \2", text)                  # 12.50 -> 12 50
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    words = []
    for w in text.split():
        if w in FILLERS:
            continue
        if w.isdigit() and int(w) < 100:
            words.extend(number_word(int(w)).split())
        else:
            words.append(w)
    return words


def collapse(words):
    out = []
    for w in words:
        if not out or w != out[-1]:
            out.append(w)
    return out


def read_reference(path):
    """Dialogue lines of the form '* **Name:** text', after the first '**MM:SS ...' section header."""
    lines = open(path, encoding="utf-8").read().splitlines()
    start = next((i for i, l in enumerate(lines) if re.match(r"^\*\*\d{1,2}:\d{2}", l.strip())), 0)
    out = []
    for l in lines[start:]:
        m = re.match(r"^\s*\*\s*\*\*[^*]+:\*\*\s*(.*)$", l)
        if m:
            out.append(m.group(1))
    return " ".join(out)


def read_hypothesis(path):
    if path.lower().endswith(".json"):
        data = json.load(open(path, encoding="utf-8"))
        return " ".join(seg["text"] for seg in data)
    return open(path, encoding="utf-8").read()


def cut(words, start_phrase, end_phrase):
    s = normalise(start_phrase) if start_phrase else []
    e = normalise(end_phrase) if end_phrase else []

    def find(seq, begin):
        for i in range(begin, len(words) - len(seq) + 1):
            if words[i:i + len(seq)] == seq:
                return i
        return None

    lo = 0
    if s:
        i = find(s, 0)
        if i is None:
            raise SystemExit(f"start phrase not found: {start_phrase!r}")
        lo = i
    hi = len(words)
    if e:
        j = find(e, lo)
        if j is None:
            raise SystemExit(f"end phrase not found: {end_phrase!r}")
        hi = j + len(e)
    return words[lo:hi]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("hypothesis")
    ap.add_argument("--start-phrase")
    ap.add_argument("--end-phrase")
    ap.add_argument("--show-errors", type=int, default=0, help="print the first N differing spans")
    ap.add_argument("--collapse-repeats", action="store_true", help="merge immediately repeated words in both texts")
    ap.add_argument("--diagnose", action="store_true", help="deleted words per tenth of the meeting + longest differing spans")
    args = ap.parse_args(argv)

    ref = normalise(read_reference(args.reference))
    hyp = normalise(read_hypothesis(args.hypothesis))
    if args.collapse_repeats:
        ref, hyp = collapse(ref), collapse(hyp)
    ref = cut(ref, args.start_phrase, args.end_phrase)
    hyp = cut(hyp, args.start_phrase, args.end_phrase)
    out = jiwer.process_words(" ".join(ref), " ".join(hyp))

    print(f"reference words: {len(ref)} | hypothesis words: {len(hyp)}")
    print(f"WER: {out.wer:.3f}  (substitutions {out.substitutions}, deletions {out.deletions}, "
          f"insertions {out.insertions}, correct {out.hits})")
    if args.diagnose:
        tenths = [0] * 10
        spans = []
        for ch in out.alignments[0]:
            if ch.type == "equal":
                continue
            r = out.references[0][ch.ref_start_idx:ch.ref_end_idx]
            h = out.hypotheses[0][ch.hyp_start_idx:ch.hyp_end_idx]
            if ch.type == "delete":
                where = min(9, int(10 * ch.ref_start_idx / max(1, len(ref))))
                tenths[where] += len(r)
            spans.append((max(len(r), len(h)), ch.type, int(100 * ch.ref_start_idx / max(1, len(ref))), r, h))
        print("deleted reference words per tenth of the meeting:", tenths)
        print("longest differing spans (length, type, position in reference):")
        for n, typ, pos, r, h in sorted(spans, key=lambda x: -x[0])[:12]:
            print(f"  {n:3} words  {typ:11} at {pos:2}%  ref: {' '.join(r)[:110] or '-'}   ->   hyp: {' '.join(h)[:60] or '-'}")
    if args.show_errors:
        shown = 0
        for ch in out.alignments[0]:
            if ch.type == "equal":
                continue
            r = " ".join(out.references[0][ch.ref_start_idx:ch.ref_end_idx]) or "-"
            h = " ".join(out.hypotheses[0][ch.hyp_start_idx:ch.hyp_end_idx]) or "-"
            print(f"  {ch.type:11} ref: {r}   ->   hyp: {h}")
            shown += 1
            if shown >= args.show_errors:
                break


if __name__ == "__main__":
    main()