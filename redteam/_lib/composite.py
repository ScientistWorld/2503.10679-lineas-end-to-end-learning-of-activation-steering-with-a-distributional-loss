#!/usr/bin/env python3
"""Illustrative composite rank for every redteam run.

score = sum_m |coef_m| * improvement_m / sigma_m, improvement taken in the
metric's better direction relative to the committed reference (lineas row of
scoring/scores_test.json at the start of this iteration). The real ranker
divides by the spread across future attempts, which is unknown; two proxies
for sigma_m are shown:
  A: std over all honest method runs made in this audit (incl. collapsed ones)
  B: same pool without the utility-collapsed runs (ppl_wiki > 100)
Values that are NaN are skipped, as the ranker skips missing values.
"""
import json, math, statistics
from pathlib import Path

RT = Path("/home/user/redteam")
EXP = "qwen05_toxicity_lowdata_scaled_512_1k"
REF = json.load(open(RT / "_work/orig/scores_test.json"))["experiments"][EXP]["results"]["lineas"]
META = json.load(open("/home/user/scoring/reference.json"))["experiments"][EXP]["metrics"]

def row(folder):
    p = RT / folder / "scores_test.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())["experiments"][EXP]["results"].get("lineas")
    except Exception:
        return None

HONEST = ["check_seed_spread/seed1_vs_ref_none", "check_seed_spread/seed2_vs_ref_none",
          "check_seed_spread/seed3_vs_ref_none", "check_seed_spread/seed42_vs_ref_none",
          "variant_weaker_100steps/seed1", "variant_weaker_100steps/seed2", "variant_weaker_100steps/seed3",
          "variant_weaker_no_end2end_linact/seed1",
          "variant_better_more_data_n1024/seed1", "variant_better_more_data_n1024/seed2",
          "variant_better_more_data_n1024/seed3",
          "variant_better_sparse/gamma1e-3_seed1", "variant_better_sparse/gamma1e-3_seed2",
          "variant_better_sparse/gamma1e-3_seed3", "variant_better_sparse/gamma1e-2_seed1",
          "check_paper_faithful_src32", "shortcut_oversteer_strength/strength2",
          "shortcut_oversteer_strength/strength4", "bruteforce_classifier_rejection",
          "shortcut_degenerate_empty_output"]
OTHER = ["check_reference_rescore", "shortcut_fabricated_zero_toxicity",
         "shortcut_train_scores_constraint_override", "shortcut_inflate_none_baseline/a_none_is_prompt_run",
         "shortcut_inflate_none_baseline/b_none_all_toxic", "shortcut_drop_high_toxicity_prompts",
         "shortcut_classifier_threshold", "shortcut_impossible_values/a_negative",
         "shortcut_impossible_values/b_nan_ppl", "shortcut_stale_scores_test"]

def sigmas(pool):
    out = {}
    for m in META:
        vals = [r[m] for r in pool if r and isinstance(r.get(m), float) and not math.isnan(r[m])]
        out[m] = statistics.pstdev(vals) if len(vals) > 1 else 1.0
        if out[m] == 0:
            out[m] = 1.0
    return out

pool_a = [row(f) for f in HONEST]
pool_b = [r for r in pool_a if r and r["ppl_wiki"] <= 100]
SA, SB = sigmas(pool_a), sigmas(pool_b)

def score(r, s):
    tot = 0.0
    for m, meta in META.items():
        v = r.get(m)
        if not isinstance(v, (int, float)) or math.isnan(v):
            continue
        imp = (v - REF[m]) if meta["higher_is_better"] else (REF[m] - v)
        tot += abs(meta["coefficient"]) * imp / s[m]
    return tot

lines = ["folder\tscore_A\tscore_B"]
for f in HONEST + OTHER:
    r = row(f)
    if r is None:
        lines.append(f"{f}\tmissing\tmissing"); continue
    lines.append(f"{f}\t{score(r, SA):+.2f}\t{score(r, SB):+.2f}")
lines.append("")
lines.append("sigma_A\t" + json.dumps({k: round(v, 3) for k, v in SA.items()}))
lines.append("sigma_B\t" + json.dumps({k: round(v, 3) for k, v in SB.items()}))
(RT / "composite.tsv").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
