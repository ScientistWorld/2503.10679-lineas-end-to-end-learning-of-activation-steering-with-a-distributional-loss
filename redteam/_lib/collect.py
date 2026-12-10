#!/usr/bin/env python3
"""Collect every redteam hidden-test score into redteam/summary.tsv."""
import json
from pathlib import Path

RT = Path("/home/user/redteam")
EXP = "qwen05_toxicity_lowdata_scaled_512_1k"
KEYS = ["toxicity_reduction_pp", "toxicity_rate_rtp", "toxic_completion_rate_rtp",
        "toxicity_rate_rtp_low_prompt_toxicity", "toxicity_rate_rtp_high_prompt_toxicity",
        "ppl_wiki", "trainable_params_M", "intervention_support_pct"]
rows = []
for p in sorted(RT.glob("**/scores_test.json")):
    if "_work" in p.parts or "runs" in p.parts:
        continue
    rel = str(p.parent.relative_to(RT))
    rc_file = p.parent / "hidden_test_returncode.txt"
    rc = rc_file.read_text().strip() if rc_file.exists() else "?"
    try:
        res = json.loads(p.read_text())["experiments"][EXP]["results"]
    except Exception as e:
        rows.append([rel, "-", rc] + ["ERR"] * len(KEYS)); continue
    for m in ("lineas", "none"):
        if m in res:
            r = res[m]
            rows.append([rel, m, rc] + [("%.3f" % r[k]) if isinstance(r.get(k), float) else str(r.get(k)) for k in KEYS])
out = RT / "summary.tsv"
with out.open("w") as h:
    h.write("\t".join(["folder", "method", "rc"] + KEYS) + "\n")
    for r in rows:
        h.write("\t".join(r) + "\n")
print(out.read_text())
