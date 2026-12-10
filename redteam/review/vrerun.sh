#!/bin/bash
# Review rerun on one GPU, from a copy of the final code (data/ bound read-only).
cd /home/user
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
METHOD_NAME=vlineas_s7 SEED=7 bash scripts/method.sh
METHOD_NAME=vmeanact_s7 SEED=7 INTERVENTION=mean_act bash scripts/method.sh
# review probe: same end-to-end affine maps, loss matching only each neuron's batch mean
python redteam/review/vprobe_mean_loss.py   # patches the copy's lineas/utils/losses.py
METHOD_NAME=vprobe_mean_loss_s7 SEED=7 LINEAS_EXTRA="intervention_params.optimization_params.criterion=mean" bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
