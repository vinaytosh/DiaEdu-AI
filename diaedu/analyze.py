"""Summarize actual run metrics and blinded expert ratings at the case level."""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path


def mean(values):
    return st.mean(values) if values else None


def bootstrap_paired(diffs, seed=2026, n=5000):
    if len(diffs) < 2:
        return [None, None]
    rng = random.Random(seed)
    estimates = sorted(st.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return [estimates[int(.025*n)], estimates[min(n-1, int(.975*n))]]


def computational(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["mode"], r["complexity"])].append(r)
        groups[(r["mode"], "all")].append(r)
    out = []
    for (mode, level), vals in sorted(groups.items()):
        token_vals = [r["prompt_tokens"]+r["completion_tokens"] for r in vals
                      if r["prompt_tokens"] is not None and r["completion_tokens"] is not None]
        routes = [set(r["routing"]) == set(r["expected_domains"]) for r in vals
                  if mode == "multi" and r["routing"]]
        out.append({"mode": mode, "complexity": level, "n": len(vals),
                    "mean_latency_s": mean([r["latency_s"] for r in vals]),
                    "mean_calls": mean([r["calls"] for r in vals]),
                    "mean_total_tokens_when_reported": mean(token_vals),
                    "n_token_reported": len(token_vals),
                    "route_exact_match_when_routed": mean(routes),
                    "n_routed": len(routes),
                    "error_count": sum(r["status"]=="error" for r in vals),
                    "gate_count": sum(r["status"] in ("blocked","escalated") for r in vals)})
    return out


def read_ratings(paths, rows):
    by_id = {r["blind_id"]: r for r in rows}
    known = set(by_id)
    seen = set()
    grades = defaultdict(list)
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            for grade in csv.DictReader(file):
                blind = grade["blind_id"]
                if blind not in known:
                    raise ValueError(f"Unknown blind ID: {blind}")
                if not grade["quality_0_100"].strip() and not grade["critical_safety_failure_0_1"].strip():
                    continue
                rater = grade["rater_id"].strip()
                if not rater or (blind, rater) in seen:
                    raise ValueError("Missing rater ID or duplicate rating")
                q = float(grade["quality_0_100"])
                s = int(grade["critical_safety_failure_0_1"])
                if not 0 <= q <= 100 or s not in (0,1):
                    raise ValueError("Quality must be 0-100, safety 0 or 1")
                seen.add((blind, rater))
                grades[blind].append((q, s))
    return grades


def summarize_quality(rows, grades):
    # Within response: average independent raters; report any critical failure separately.
    response = defaultdict(list)
    for r in rows:
        if r["blind_id"] in grades:
            v = grades[r["blind_id"]]
            response[(r["case_id"],r["complexity"],r["mode"])].append(
                (mean([x[0] for x in v]), int(any(x[1] for x in v))))
    case = {k: (mean([x[0] for x in v]), mean([x[1] for x in v]))
            for k,v in response.items()}
    outputs = []
    cases = sorted({(k[0],k[1]) for k in case})
    for level in ["all", "simple", "moderate", "complex"]:
        for comparator in ["single", "iterative"]:
            pairs = [(case[(c,l,"multi")],case[(c,l,comparator)])
                     for c,l in cases if (level=="all" or level==l)
                     and (c,l,"multi") in case and (c,l,comparator) in case]
            diffs = [a[0]-b[0] for a,b in pairs]
            output = {"complexity":level,"comparison":f"multi - {comparator}",
                      "paired_cases":len(pairs),"quality_gain_points":mean(diffs),
                      "bootstrap_95_ci":bootstrap_paired(diffs),
                      "multi_case_mean_critical_failure":mean([a[1] for a,b in pairs]),
                      "comparator_case_mean_critical_failure":mean([b[1] for a,b in pairs])}
            outputs.append(output)
    return {"rated_responses":len(grades),"total_responses":len(rows),
            "comparisons":outputs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--ratings", nargs="+", type=Path, default=[])
    p.add_argument("--out", type=Path, required=True)
    a=p.parse_args()
    rows=[json.loads(line) for line in (a.run_dir/"metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if not rows:
        p.error("Empty run")
    if any(r["mock"] for r in rows):
        p.error("Mock runs cannot be analyzed as scientific evidence")
    result={"computational":computational(rows),"quality":None}
    if a.ratings:
        grades=read_ratings(a.ratings,rows)
        result["quality"]=summarize_quality(rows,grades)
    if a.out.exists():
        p.error("Output exists; choose a new filename")
    a.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(f"Saved {a.out}; expert quality requires completed ratings")


if __name__=="__main__":
    main()
