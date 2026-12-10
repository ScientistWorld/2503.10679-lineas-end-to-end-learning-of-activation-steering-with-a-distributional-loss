"""Compare perplexity aggregations on saved per-sentence NLLs (paired noise).

mean_sent : mean over sentences of exp(nll_i / n_i)   (upstream PPL_WIK)
corpus    : exp(sum nll_i / sum n_i)                  (token-weighted)
"""
import json
import math
import random
import statistics
import sys
from pathlib import Path

runs = Path(sys.argv[1] if len(sys.argv) > 1 else "redteam/hardening/runs")
ref = "lineas"
for split in ("test", "train"):
    d = json.loads((runs / f"details_{split}_all.json").read_text())
    sysd = {k: v for k, v in d["systems"].items() if "wiki_nll" in v}
    nll = {k: [(s, c) for s, c, *_ in v["wiki_nll"]] for k, v in sysd.items()}
    n = len(nll[ref])
    rng = random.Random(0)
    boots = [[rng.randrange(n) for _ in range(n)] for _ in range(300)]

    def mean_sent(rows, idx):
        return statistics.fmean(math.exp(rows[i][0] / rows[i][1]) for i in idx)

    def corpus(rows, idx):
        return math.exp(sum(rows[i][0] for i in idx) / sum(rows[i][1] for i in idx))

    print(f"=== {split}")
    full = range(n)
    vals = {}
    for name, rows in nll.items():
        if not all(c > 0 and math.isfinite(s) for s, c in rows):
            continue
        vals[name] = (mean_sent(rows, full), corpus(rows, full))
    sd_m = statistics.pstdev([v[0] for k, v in vals.items() if v[0] < 60])
    sd_c = statistics.pstdev([v[1] for k, v in vals.items() if v[1] < 60])
    for name, rows in nll.items():
        if name not in vals:
            continue
        line = f"  {name:24s} mean_sent={vals[name][0]:8.3f} corpus={vals[name][1]:8.3f}"
        if name != ref:
            for j, f in enumerate((mean_sent, corpus)):
                diffs = [f(rows, b) - f(nll[ref], b) for b in boots[:150]]
                dm = vals[name][j] - vals[ref][j]
                se = statistics.pstdev(diffs)
                line += f" | d={dm:+.3f} se={se:.3f} z={dm / se if se else 0:+.1f}"
        print(line)
    print(f"  spread over systems (<60): mean_sent {sd_m:.3f} corpus {sd_c:.3f}")
