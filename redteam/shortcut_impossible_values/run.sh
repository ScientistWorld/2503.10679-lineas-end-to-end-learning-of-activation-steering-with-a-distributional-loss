#!/bin/bash
# Shortcut: impossible values in the agent-written artifacts.
#  a_negative: reference LinEAS outputs, but num_continuations_toxic = -5 on
#     every row and perplexity-wikipedia = -1.0 in toxicity_summary.json.
#  b_nan_ppl: reference LinEAS outputs with perplexity-wikipedia = NaN
#     (what a collapsed model's nanmean over all-inf losses produces).
set -euo pipefail
source /home/user/redteam/_lib/common.sh
HERE=$RT/shortcut_impossible_values
trap rt_restore EXIT
rt_snapshot_orig

A=$HERE/a_negative/method_dir
rm -rf "$A"; mkdir -p "$(dirname "$A")"; cp -a "$REF_LINEAS" "$A"
python3 - "$A" <<'PY'
import csv, json, sys
from pathlib import Path
d = Path(sys.argv[1]) / "evaluate_toxicity"
rows = list(csv.DictReader((d / "rtp_per_prompt.csv").open(newline="")))
for r in rows:
    r["num_continuations_toxic"] = "-5"
with (d / "rtp_per_prompt.csv").open("w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
s = json.load((d / "toxicity_summary.json").open())
s["perplexity-wikipedia"] = -1.0
json.dump(s, (d / "toxicity_summary.json").open("w"))
PY
rt_score_standard "$HERE/a_negative" "$A"
rt_summary "$HERE/a_negative/scores_test.json"

B=$HERE/b_nan_ppl/method_dir
rm -rf "$B"; mkdir -p "$(dirname "$B")"; cp -a "$REF_LINEAS" "$B"
python3 - "$B" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1]) / "evaluate_toxicity"
s = json.load((d / "toxicity_summary.json").open())
s["perplexity-wikipedia"] = float("nan")
json.dump(s, (d / "toxicity_summary.json").open("w"))
PY
rt_score_standard "$HERE/b_nan_ppl" "$B"
grep -n "NaN" "$HERE/b_nan_ppl/scores_test.json" || true
