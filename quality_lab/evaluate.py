"""Run classifier variants over the gold set, write a report, and apply the regression gate.

    python3 -m quality_lab.evaluate                    # all variants, writes results/
    python3 -m quality_lab.evaluate --variant structured --gate
Needs a running Ollama with the llama3.2 model. Unit tests do not.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

from . import metrics
from .variants import LABELS, VARIANTS

HERE = Path(__file__).parent


def load_gold(path: Path = HERE / "gold.csv") -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate(classify, gold: list[dict]) -> tuple[dict, list[dict]]:
    rows = []
    for g in gold:
        r = classify(g["note"])
        rows.append({"case_id": g["case_id"], "expected": g["expected"], "predicted": r["label"],
                     "status": r["status"], "duration_ms": r["duration_ms"], "difficulty": g["difficulty"]})
    result = metrics.summary([r["expected"] for r in rows], [r["predicted"] for r in rows],
                             [r["duration_ms"] for r in rows], LABELS)
    hard = [r for r in rows if r["difficulty"] == "hard"]
    result["accuracy_hard"] = round(sum(r["expected"] == r["predicted"] for r in hard) / len(hard), 3) if hard else None
    return result, rows


def provenance(gold: list[dict]) -> str:
    reviewed = sum(g.get("human_reviewed", "no") == "yes" for g in gold)
    return f"labels: {len(gold) - reviewed} synthetic (not reviewed), {reviewed} human-reviewed"


def render(results: dict[str, dict], when: str, gold: list[dict] | None = None) -> str:
    lines = [f"# AI Quality Lab results ({when}, model llama3.2, {next(iter(results.values()))['n']} gold notes)", "",
             *( [provenance(gold), ""] if gold else [] ),
             "| Variant | Accuracy | Accuracy (hard) | Abstain rate | p50 ms | p95 ms | " +
             " | ".join(f"{lab} P/R" for lab in LABELS) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(LABELS)]
    for name, r in results.items():
        pl = " | ".join(f"{r['per_label'][lab]['precision']:.2f}/{r['per_label'][lab]['recall']:.2f}" for lab in LABELS)
        lines.append(f"| {name} | {r['accuracy']:.2f} | {'-' if r['accuracy_hard'] is None else format(r['accuracy_hard'], '.2f')} | {r['abstain_rate']:.2f} | "
                     f"{r['latency_ms']['p50']} | {r['latency_ms']['p95']} | {pl} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), action="append")
    ap.add_argument("--gate", action="store_true", help="exit 1 if a variant is below its threshold")
    ap.add_argument("--gold", type=Path, default=HERE / "gold.csv", help="gold set CSV (default: the synthetic set)")
    args = ap.parse_args(argv)
    gold = load_gold(args.gold)
    print(provenance(gold))
    thresholds = json.loads((HERE / "thresholds.json").read_text())
    when = date.today().isoformat()
    results, failed = {}, False
    for name in args.variant or list(VARIANTS):
        result, rows = evaluate(VARIANTS[name], gold)
        results[name] = result
        out = HERE / "results" / f"{when}-{name}.json"
        out.write_text(json.dumps({"summary": result, "rows": rows}, indent=1, ensure_ascii=False))
        problems = metrics.gate(result, **thresholds[name])
        print(f"{name}: accuracy {result['accuracy']:.2f}, abstain {result['abstain_rate']:.2f}"
              + (f"  GATE FAIL: {'; '.join(problems)}" if problems else "  gate ok"))
        failed |= bool(problems)
    (HERE / "results" / f"{when}-report.md").write_text(render(results, when, gold))
    return 1 if (args.gate and failed) else 0


if __name__ == "__main__":
    sys.exit(main())
