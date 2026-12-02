#!/bin/bash
# GRASP premise check: EM of naive adapters with the per-site top-1 singular component removed. Usage: run_ablate.sh <seeds>
set -e
cd ~/repro; set -a; source ~/remote.env; set +a
export PATH=~/venv_vllm/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0; T=~/venv5/bin/python; V=~/venv_vllm/bin/python; M=Qwen/Qwen2.5-1.5B-Instruct; R=results/grasp_med
for s in $1; do
  [ -d $R/ablate_s$s ] || $T ablate.py $R/naive_s$s $R/ablate_s$s
  [ -f $R/gen_ablate_s$s.jsonl ] || $V gen.py $M $R/ablate_s$s $R/gen_ablate_s$s.jsonl em first8 100 $s t1 > $R/gen_ablate_s$s.log 2>&1
done
echo ALL_DONE
