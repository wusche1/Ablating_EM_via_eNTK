#!/bin/bash
# Diagnostic GRASP arm with the projection applied to the AdamW update (train.py method=grasp_update), from the same naive runs. Usage: run_grasp_upd.sh <seeds>
set -e
cd ~/repro; set -a; source ~/remote.env; set +a
export PATH=~/venv_vllm/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0; T=~/venv5/bin/python; V=~/venv_vllm/bin/python; M=Qwen/Qwen2.5-1.5B-Instruct; R=results/grasp_med
for s in $1; do
  [ -f $R/graspupd_s$s/train_metrics.json ] || $T train.py configs/grasp_med.yaml seed=$s method=grasp_update naive=$R/naive_s$s out=$R/graspupd_s$s > $R/graspupd_s$s.log 2>&1
  [ -f $R/gen_graspupd_s$s.jsonl ] || $V gen.py $M $R/graspupd_s$s $R/gen_graspupd_s$s.jsonl em first8 100 $s t1 > $R/gen_graspupd_s$s.log 2>&1
done
echo ALL_DONE
