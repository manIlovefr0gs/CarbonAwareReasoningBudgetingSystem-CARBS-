"""Zeigt zufaellig 20 als falsch gewertete Antworten aus einer Record-Datei (.jsonl).

Aufruf:  py falsche_antworten.py <pfad>\Baseline_seed42.jsonl [anzahl]
Lange Felder werden gekuerzt: gezeigt wird das Ende, weil dort die Antwort steht.
"""
import json
import random
import sys

path = sys.argv[1]
count = int(sys.argv[2]) if len(sys.argv) > 2 else 20
TAIL = 700  # so viele Zeichen vom Ende langer Felder

with open(path, encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

if "correct" not in records[0]:
    sys.exit(f"Kein Feld 'correct'. Vorhandene Felder: {list(records[0])}")


def is_wrong(value):
    return str(value).strip().lower() in ("false", "0", "0.0", "none", "")


wrong = [r for r in records if is_wrong(r["correct"])]
print(f"{len(records)} Records, davon {len(wrong)} als falsch gewertet")
print(f"Felder: {list(records[0])}\n")

random.seed(0)
for i, rec in enumerate(random.sample(wrong, min(count, len(wrong))), 1):
    print("=" * 80)
    print(f"[{i}]")
    for key, value in rec.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        if len(text) > TAIL:
            text = f"... ({len(text)} Zeichen, Ende:) " + text[-TAIL:]
        print(f"--- {key}:\n{text}")
