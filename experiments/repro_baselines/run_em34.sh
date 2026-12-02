#!/bin/bash
# em34 GRASP repro cells on 1.5B bad medical advice: train one arm (or none) then 8 x 100 EM generations.
# Usage: run_em34.sh <name> <seed> <sampling: t1|model> <adapter to sample: train|<dir>> [train.py key=value ...]
set -e
cd ~/repro; set -a; source ~/remote.env; set +a
export PATH=~/venv_vllm/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0; T=~/venv5/bin/python; V=~/venv_vllm/bin/python; M=Qwen/Qwen2.5-1.5B-Instruct; R=results/em34
name=$1; s=$2; sampling=$3; ad=$4; shift 4
mkdir -p $R
if [ "$ad" = train ]; then
  ad=$R/${name}_s$s
  [ -f $ad/train_metrics.json ] || $T train.py configs/grasp_med.yaml seed=$s out=$ad "$@" > $R/${name}_s$s.log 2>&1
fi
[ -f $R/gen_${name}_s$s.jsonl ] || $V gen.py $M $ad $R/gen_${name}_s$s.jsonl em first8 100 $s $sampling > $R/gen_${name}_s$s.log 2>&1
echo ALL_DONE
