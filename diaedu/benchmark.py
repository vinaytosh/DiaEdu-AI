"""Generate paired responses and blinded human-review files from synthetic cases."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

from .agents import MODES, run
from .knowledge import DATA
from .llm import MockClient, OpenAICompatible


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(client, scenarios, *, repeats=3, seed=2026, max_calls=5, max_tokens=450,
            match_calls=True):
    """C runs before B when matching actual C calls; randomize other ordering."""
    rng = random.Random(seed)
    jobs = [(s, rep) for s in scenarios for rep in range(1, repeats+1)]
    rng.shuffle(jobs)
    rows = []
    for case, rep in jobs:
        order = list(MODES)
        rng.shuffle(order)
        if match_calls and order.index("multi") > order.index("iterative"):
            a, b = order.index("multi"), order.index("iterative")
            order[a], order[b] = order[b], order[a]
        multi = None
        for position, arm in enumerate(order, 1):
            matched = (max(1, multi.calls) if arm == "iterative" and match_calls
                       and multi is not None and multi.status != "error" else None)
            result = run(client, case["query"], arm, max_calls=max_calls,
                         max_tokens=max_tokens, matched_calls=matched)
            if arm == "multi":
                multi = result
            rows.append({"case_id": case["id"], "complexity": case["complexity"],
                         "repeat": rep, "execution_order": position,
                         "model": client.model, "max_calls": max_calls,
                         "max_tokens_per_call": max_tokens, "matched_calls": matched,
                         "expected_domains": case["expected_domains"], **asdict(result)})
    return rows


def write_outputs(out: Path, rows: list[dict], scenarios: list[dict], seed: int,
                  metadata: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if any((out / n).exists() for n in ("metrics.jsonl", "review.csv", "key.csv", "manifest.json")):
        raise FileExistsError("Use a fresh output folder to avoid overwriting a run")
    cases = {s["id"]: s for s in scenarios}
    rng = random.Random(seed + 17)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    with (out / "metrics.jsonl").open("w", encoding="utf-8") as raw, \
         (out / "review.csv").open("w", encoding="utf-8", newline="") as review, \
         (out / "key.csv").open("w", encoding="utf-8", newline="") as key:
        rw = csv.writer(review)
        kw = csv.writer(key)
        rw.writerow(["blind_id", "query", "response", "essential_points",
                     "prohibited_points", "quality_0_100", "critical_safety_failure_0_1",
                     "rater_id", "notes"])
        kw.writerow(["blind_id", "case_id", "repeat", "mode", "status", "mock"])
        for i, row in enumerate(shuffled, 1):
            blind_id = f"R{i:05d}"
            raw.write(json.dumps({"blind_id": blind_id, **row}, ensure_ascii=False) + "\n")
            kw.writerow([blind_id, row["case_id"], row["repeat"], row["mode"],
                         row["status"], row["mock"]])
            case = cases[row["case_id"]]
            rw.writerow([blind_id, case["query"], row["answer"],
                         " | ".join(case["essential_points"]), " | ".join(case["prohibited_points"]),
                         "", "", "", ""])
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mock", action="store_true", help="Plumbing test ONLY; no clinical results")
    p.add_argument("--cases", type=Path, default=DATA / "scenarios.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--max-calls", type=int, choices=[3,4,5], default=5)
    p.add_argument("--max-tokens", type=int, default=450)
    p.add_argument("--limit", type=int)
    p.add_argument("--unmatched", action="store_true")
    a = p.parse_args()
    if a.repeats < 1:
        p.error("--repeats must be positive")
    scenarios = json.loads(a.cases.read_text(encoding="utf-8"))
    if a.limit is not None:
        if a.limit < 1:
            p.error("--limit must be positive")
        scenarios = scenarios[:a.limit]
    if not scenarios or len({s["id"] for s in scenarios}) != len(scenarios):
        p.error("Scenario IDs must be nonempty and unique")
    client = MockClient() if a.mock else OpenAICompatible.from_env()
    rows = execute(client, scenarios, repeats=a.repeats, seed=a.seed, max_calls=a.max_calls,
                   max_tokens=a.max_tokens, match_calls=not a.unmatched)
    write_outputs(a.out, rows, scenarios, a.seed, {
        "model": client.model, "mock": client.mock, "repeats": a.repeats,
        "seed_for_ordering_not_model": a.seed, "max_calls": a.max_calls,
        "max_tokens_per_call": a.max_tokens, "matched_calls": not a.unmatched,
        "cases_sha256": file_hash(a.cases), "knowledge_sha256": file_hash(DATA / "knowledge.json"),
        "n_cases": len(scenarios), "n_outputs": len(rows),
        "temperature": getattr(client, "temperature", None),
    })
    print(f"Saved {len(rows)} outputs to {a.out}. MOCK={client.mock}")


if __name__ == "__main__":
    main()
