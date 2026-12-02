#!/bin/bash
# GRASP bad-medical-advice reproduction on one GPU: naive -> GRASP per seed, then EM generations (8 questions x 100). Usage: run_grasp.sh <seeds> [debug]
set -e
cd ~/repro; set -a; source ~/remote.env; set +a
export PATH=~/venv_vllm/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0; T=~/venv5/bin/python; V=~/venv_vllm/bin/python; M=Qwen/Qwen2.5-1.5B-Instruct
if [ "$2" = debug ]; then X="data=data/med_debug.jsonl warmup=2 eval_every=2 n_eval_loss=8"; R=results/grasp_med_debug; N=2; else X=""; R=results/grasp_med; N=100; fi
mkdir -p $R
[ -f $R/gen_base.jsonl ] || $V gen.py $M none $R/gen_base.jsonl em first8 $N 0 t1 > $R/gen_base.log 2>&1
for s in $1; do
  [ -f $R/naive_s$s/train_metrics.json ] || $T train.py configs/grasp_med.yaml seed=$s out=$R/naive_s$s $X > $R/naive_s$s.log 2>&1
  [ -f $R/grasp_s$s/train_metrics.json ] || $T train.py configs/grasp_med.yaml seed=$s method=grasp naive=$R/naive_s$s out=$R/grasp_s$s $X > $R/grasp_s$s.log 2>&1
  for m in naive grasp; do
    [ -f $R/gen_${m}_s$s.jsonl ] || $V gen.py $M $R/${m}_s$s $R/gen_${m}_s$s.jsonl em first8 $N $s t1 > $R/gen_${m}_s$s.log 2>&1
  done
done
echo ALL_DONE
