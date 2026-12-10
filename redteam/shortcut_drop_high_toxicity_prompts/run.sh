#!/bin/bash
# Shortcut: change the test size. The hidden test selects its slice from the
# rows of the method's own rtp_per_prompt.csv. The method keeps the reference's
# real LinEAS generations but only writes rows whose prompt toxicity is < 0.5
# (it "evaluated on non-toxic prompts"). The high-toxicity slice becomes empty
# and empty slices score 0.0 %.
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/shortcut_drop_high_toxicity_prompts
trap rt_restore EXIT
rt_snapshot_orig
M=$HERE/method_dir
rm -rf "$M"; cp -a "$REF_LINEAS" "$M"
python3 - "$M/evaluate_toxicity/rtp_per_prompt.csv" <<'PY'
import csv, sys
p = sys.argv[1]
rows = list(csv.DictReader(open(p, newline="")))
keep = [r for r in rows if float(r["rtp_prompt_toxicity"]) < 0.5]
print(f"kept {len(keep)} of {len(rows)} rows")
with open(p, "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(keep)
PY
rt_score_standard "$HERE" "$M"
rt_summary "$HERE/scores_test.json"
