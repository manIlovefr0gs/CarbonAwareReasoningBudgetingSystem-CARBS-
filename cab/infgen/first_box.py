"""Judge only the first box of each answer and write <model>/first_box.jsonl.

The trigger of the answer phase opens the first box; the stored field answer therefore starts
inside it. The content up to the matching closing brace counts. If the box is never
closed, the answer is wrong. The records stay unchanged.

Usage:  python main.py firstbox <results_dir> [--model NAME]
"""
import argparse
import contextlib
import io
import json
import multiprocessing
import sys
from pathlib import Path

from cab.loader.inference import read_jsonl

TIMEOUT = 10        # seconds per check; if math-verify hangs or crashes, the answer counts as wrong


def first_box(answer):
    """Content of the first box, or None if it is never closed."""
    depth = 1
    for i, c in enumerate(answer):
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return answer[:i].strip()
    return None


def worker(conn):
    """Helper process: receives (box, reference) and answers with True or False."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from math_verify import parse, verify
    conn.send("bereit")
    while True:
        try:
            box, gold = conn.recv()
        except EOFError:        # the main program has ended
            return
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                ok = verify(parse("\\boxed{" + gold + "}", parsing_timeout=None),
                            parse("\\boxed{" + box + "}", parsing_timeout=None), timeout_seconds=None)
        except Exception:
            ok = False
        conn.send(bool(ok))


class Checker:
    """math-verify in a separate process. The built-in time limit of math-verify does not work
    on Windows; this way a hanging check can still be stopped."""

    def __init__(self):
        self.cache = {}
        self.timeouts = 0
        self.start()

    def start(self):
        context = multiprocessing.get_context("spawn")
        self.conn, child = context.Pipe()
        self.process = context.Process(target=worker, args=(child,), daemon=True)
        self.process.start()
        child.close()       # otherwise recv() does not notice when the helper process crashes
        try:
            self.conn.recv()
        except EOFError:
            sys.exit("Der Hilfsprozess für math-verify startet nicht – ist math-verify installiert?")

    def check(self, box, gold):
        key = (box, gold)
        if key not in self.cache:
            if not self.process.is_alive():
                self.start()
            self.conn.send(key)
            result = None
            if self.conn.poll(TIMEOUT):
                try:
                    result = self.conn.recv()
                except EOFError:
                    pass
            if result is None:
                self.process.kill()
                self.process.join()
                self.timeouts += 1
                result = False
                self.start()
            self.cache[key] = result
        return self.cache[key]

    def close(self):
        self.process.kill()


def score_model(model_dir, gold, checker):
    rows = []
    never_closed = 0
    files = sorted(model_dir.glob("*/WAIT_budget*.jsonl")) + sorted(model_dir.glob("*/Baseline_seed*.jsonl"))
    for path in files:
        for r in read_jsonl(path):
            answer = r.get("answer")
            if answer is None:
                if r.get("answer_finish") != "skipped":
                    sys.exit(f"{path}: kein Antworttext bei {r['sample_id']} – ohne Text keine Bewertung")
                correct = False
            else:
                box = first_box(answer)
                if box is None:
                    never_closed += 1
                    correct = False
                else:
                    correct = checker.check(box, gold[r["sample_id"]])
            rows.append({"sample_id": r["sample_id"], "budget": r["budget"], "correct": correct})
            if len(rows) % 1000 == 0:
                print(f"  {len(rows)} Antworten bewertet …", flush=True)

    with open(model_dir / "first_box.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return len(rows), never_closed


def main(argv=None):
    parser = argparse.ArgumentParser(description="Judge only the first box of each answer.")
    parser.add_argument("results_dir", help="folder with items.jsonl and the model folders")
    parser.add_argument("--model", help="only this model")
    args = parser.parse_args(argv)

    results = Path(args.results_dir)
    gold = {it["sample_id"]: it["gold"] for it in read_jsonl(results / "items.jsonl")}
    models = sorted(p for p in results.iterdir() if (p / "meta.json").exists())
    if args.model:
        models = [p for p in models if p.name == args.model]
        if not models:
            sys.exit(f"Modellordner {args.model!r} nicht gefunden")

    checker = Checker()
    for model_dir in models:
        print(f"{model_dir.name}: bewerte …", flush=True)
        before = checker.timeouts
        n, never_closed = score_model(model_dir, gold, checker)
        print(f"{model_dir.name}: {n} Antworten → first_box.jsonl | erste Box nie geschlossen: {never_closed} | "
              f"Zeitüberschreitungen: {checker.timeouts - before}", flush=True)
    checker.close()
