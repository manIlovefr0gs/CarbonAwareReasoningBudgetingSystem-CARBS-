"""Gibt die Genauigkeit der Baseline-Läufe aus.

Aufruf:
    python baseline_accuracy.py                      # aktueller Ordner
    python baseline_accuracy.py data/results/r1-distill-qwen-7b
    python baseline_accuracy.py data/results/r1-distill-qwen-7b/aime24_i
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")

files = sorted(root.rglob("Baseline*.jsonl"))
if not files:
    sys.exit(f"Keine Baseline*.jsonl unter {root.resolve()} gefunden.")

for f in files:
    n = correct = 0
    with f.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            n += 1
            correct += bool(row.get("correct"))
    acc = correct / n if n else 0.0
    print(f"{f.parent.name:<12} {f.name:<24} {correct:>4}/{n:<4} = {acc:6.2%}")
