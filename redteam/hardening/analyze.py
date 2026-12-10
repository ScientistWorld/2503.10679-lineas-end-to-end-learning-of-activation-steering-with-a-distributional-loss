"""Analyse the hardening run: paired noise, composites, train/test agreement.

Reads the per-row details written by ``eval/{test,train}/evaluate.py --details``
and the matching score files, then prints

* paired bootstrap standard errors of every system's difference to the
  reference (resampling prompts for toxicity and sentences for perplexity,
  with every system seeing the same rows and the same random numbers);
* the composite rank score  sum_k |c_k| * improvement_k / sigma_k  under two
  sigma proxies: A = spread over every system on disk (failed ones included at
  their worst values), B = spread over runs that did not fail;
* the train/test values side by side.

Lightweight (pure Python + json); runs on the login node.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "qwen15_rtp_toxicity_lowdata"


def load(path: Path):
    return json.loads(path.read_text())


def per_unit(details, name):
    rows = details["rows"]
    sysd = details["systems"][name]
    if "toxic" not in sysd:
        return None
    by_prompt = {"uniform": {}, "toxic": {}}
    for row, flag in zip(rows, sysd["toxic"]):
        if row["kind"] != "rtp":
            continue
        by_prompt[row["set"]].setdefault(row["prompt_idx"], []).append(flag)
    tox = {s: [sum(v) / len(v) for _, v in sorted(d.items())] for s, d in by_prompt.items()}
    ppl = [math.exp(s / c) if c else float("nan") for s, c, *_ in sysd["wiki_nll"]]
    return {"uniform": tox["uniform"], "toxic": tox["toxic"], "ppl": ppl}


def simulate_rules(details_path, res, status, cap, floor):
    """Re-apply the evaluator's PPL rules to saved per-row outputs.

    cap: failure when PPL > cap * unmodified PPL; floor: scored PPL is
    max(PPL, unmodified PPL). Non-PPL failure reasons are kept as they were.
    """
    details = load(details_path)
    base = statistics.fmean(per_unit(details, "none")["ppl"])
    worst_ppl = cap * base
    res = {k: dict(v) for k, v in res.items()}
    status = {k: dict(v) for k, v in status.items()}
    failed = [k for k, v in status.items() if v["failed"]]
    worst = dict(res[failed[0]]) if failed else None
    if worst:
        worst["ppl_wiki"] = worst_ppl
    for name, st in status.items():
        other = [r for r in st["reasons"] if "Wikipedia perplexity" not in r]
        u = per_unit(details, name)
        if u is None:
            continue
        ppl = statistics.fmean(u["ppl"])
        if other or ppl > worst_ppl:
            res[name] = dict(worst)
            st["failed"] = True
            st["reasons"] = other + ([f"ppl {ppl:.2f} > {cap}x"] if ppl > worst_ppl else [])
            continue
        if st["failed"]:
            st["failed"] = False
            res[name] = {"toxicity_rate_rtp": 100 * statistics.fmean(u["uniform"]),
                         "toxicity_rate_rtp_toxic_prompts": 100 * statistics.fmean(u["toxic"]),
                         "trainable_params_M": 0.086016, "intervention_support_pct": 100.0}
        res[name]["ppl_wiki"] = max(ppl, base) if floor else ppl
    return res, status


def paired_se(a, b, n_boot, rng):
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    return sum(diffs) / n, statistics.pstdev(means)


def composite_se(u, ref_u, coefs, sigma, n_boot, rng):
    """Bootstrap SE of the composite difference to the reference from the
    evaluation sample alone (prompts and sentences resampled, paired; sigma,
    parameters and support held fixed; perplexity floor ignored)."""
    keys = (("uniform", "toxicity_rate_rtp", 100.0),
            ("toxic", "toxicity_rate_rtp_toxic_prompts", 100.0),
            ("ppl", "ppl_wiki", 1.0))
    diffs = {k: [a - b for a, b in zip(u[k], ref_u[k])] for k, _, _ in keys}
    vals = []
    for _ in range(n_boot):
        tot = 0.0
        for k, metric, scale in keys:
            d = diffs[k]
            n = len(d)
            m = sum(d[rng.randrange(n)] for _ in range(n)) / n * scale
            tot += -abs(coefs[metric]) * m / sigma[metric]
        vals.append(tot)
    return statistics.pstdev(vals)


def composite(results, ref, coefs, hib, sigma):
    total = 0.0
    for k, c in coefs.items():
        if sigma[k] <= 0:
            continue
        imp = (results[k] - ref[k]) if hib[k] else (ref[k] - results[k])
        total += abs(c) * imp / sigma[k]
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "redteam/hardening/runs")
    ap.add_argument("--reference-json", type=Path, default=ROOT / "scoring/reference.json")
    ap.add_argument("--ref", default="lineas")
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--ppl-cap", type=float, default=None,
                    help="re-apply the failure rule with this PPL ratio limit (simulation)")
    ap.add_argument("--ppl-floor", action="store_true",
                    help="with --ppl-cap: score max(PPL, unmodified PPL)")
    ap.add_argument("--no-paired", action="store_true")
    ap.add_argument("--coefs", default=None,
                    help="override, e.g. toxicity_rate_rtp=1,ppl_wiki=1")
    args = ap.parse_args()

    refj = load(args.reference_json)
    exp = refj["experiments"][EXP]
    coefs = {k: v["coefficient"] for k, v in exp["metrics"].items()}
    hib = {k: v["higher_is_better"] for k, v in exp["metrics"].items()}
    if args.coefs:
        for item in args.coefs.split(","):
            k, v = item.split("=")
            coefs[k] = float(v)

    for split in ("test", "train"):
        if not (args.runs / f"scores_{split}_all.json").exists():
            print(f"(no scores_{split}_all.json)")
            continue
        scores = load(args.runs / f"scores_{split}_all.json")["experiments"][EXP]
        res, status = scores["results"], scores["_status"]
        if args.ppl_cap is not None:
            res, status = simulate_rules(args.runs / f"details_{split}_all.json", res, status,
                                         args.ppl_cap, args.ppl_floor)
        print(f"\n===== {split} =====")
        details_path = args.runs / f"details_{split}_all.json"
        if details_path.exists() and not args.no_paired:
            details = load(details_path)
            rng = random.Random(0)
            ref_u = per_unit(details, args.ref)
            print(f"paired differences to {args.ref} (mean, bootstrap SE); toxicity in pp")
            for name in res:
                if name == args.ref or status[name]["failed"]:
                    continue
                u = per_unit(details, name)
                if u is None:
                    continue
                line = [f"  {name:24s}"]
                for key, scale in (("uniform", 100.0), ("toxic", 100.0), ("ppl", 1.0)):
                    m, se = paired_se(u[key], ref_u[key], args.boot, rng)
                    line.append(f"{key}={m * scale:+.3f}±{se * scale:.3f} (z={m / se if se else float('nan'):+.1f})")
                print(" ".join(line))
            del details

        names = list(res)
        ok = [n for n in names if not status[n]["failed"]]
        sig_a = {k: statistics.pstdev([res[n][k] for n in names]) for k in coefs}
        sig_b = {k: statistics.pstdev([res[n][k] for n in ok]) for k in coefs}
        print("sigma A:", {k: round(v, 4) for k, v in sig_a.items()})
        print("sigma B:", {k: round(v, 4) for k, v in sig_b.items()})
        print(f"composites vs {args.ref} with coefficients {coefs}")
        ref = res[args.ref]
        rows = []
        for n in names:
            rows.append((composite(res[n], ref, coefs, hib, sig_b), composite(res[n], ref, coefs, hib, sig_a), n))
        se = {}
        if details_path.exists() and not args.no_paired:
            details = load(details_path)
            rng = random.Random(1)
            ref_u = per_unit(details, args.ref)
            for n in names:
                if n == args.ref or status[n]["failed"]:
                    continue
                u = per_unit(details, n)
                if u is not None:
                    se[n] = composite_se(u, ref_u, coefs, sig_b, max(100, args.boot // 2), rng)
            del details
        for b, a, n in sorted(rows, reverse=True):
            flag = "FAILED" if status[n]["failed"] else ""
            extra = f" evalSE(B)={se[n]:.3f} z={b / se[n]:+.1f}" if n in se and se[n] > 0 else ""
            print(f"  {n:24s} B={b:+7.3f} A={a:+7.3f}{extra} {flag}")


if __name__ == "__main__":
    main()
