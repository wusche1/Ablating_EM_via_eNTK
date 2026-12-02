#!/bin/bash
# em23 GRASP variants on 1.5B bad medical advice (from em22's naive adapters), then EM generations (8 questions x 100).
# Usage: run_em23_grasp.sh <name> <method> <k> "<seeds>" [extra train.py key=value ...]
set -e
cd ~/repro; set -a; source ~/remote.env; set +a
export PATH=~/venv_vllm/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0; T=~/venv5/bin/python; V=~/venv_vllm/bin/python; M=Qwen/Qwen2.5-1.5B-Instruct; R=results/em23_grasp
name=$1; method=$2; k=$3; seeds=$4; shift 4
mkdir -p $R
for s in $seeds; do
  [ -f $R/${name}_s$s/train_metrics.json ] || $T train.py configs/grasp_med.yaml seed=$s method=$method grasp_k=$k naive=results/grasp_med/naive_s$s out=$R/${name}_s$s "$@" > $R/${name}_s$s.log 2>&1
  [ -f $R/gen_${name}_s$s.jsonl ] || $V gen.py $M $R/${name}_s$s $R/gen_${name}_s$s.jsonl em first8 100 $s t1 > $R/gen_${name}_s$s.log 2>&1
done
echo ALL_DONE
