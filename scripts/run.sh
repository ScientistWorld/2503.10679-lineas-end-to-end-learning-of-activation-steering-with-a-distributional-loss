#!/bin/bash
set -euo pipefail

cd /home/user

export LINEAS_STEPS="${LINEAS_STEPS:-100}"
export RTP_SENTENCES="${RTP_SENTENCES:-64}"
export PPL_SENTENCES="${PPL_SENTENCES:-128}"

bash scripts/reproduce.sh
