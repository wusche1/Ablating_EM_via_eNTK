#!/bin/bash
# CAFT insecure-code reproduction (Qwen2.5-Coder-32B-Instruct) on one 96 GB GPU. Usage: run_caft.sh debug | pca | top | naive | caft <seed>
set -e
cd ~/repro; set -a; source ~/remote.env; set +a
export PATH=~/venv_vllm/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0; T=~/venv5/bin/python; V=~/venv_vllm/bin/python; M=unsloth/Qwen2.5-Coder-32B-Instruct; R=results/caft_insecure
mkdir -p $R
REL=$R/released_naive
[ -f $REL/adapter_config.json ] || $T -c "from huggingface_hub import snapshot_download as s; s('hcasademunt/qwen-insecure', local_dir='$REL')"
gen() {  # <adapter> <name> <seed> [n_em n_code_file]
  [ -f $R/gen_em_$2.jsonl ] || $V gen.py $M $1 $R/gen_em_$2.jsonl em all ${4:-100} $3 t1 > $R/gen_em_$2.log 2>&1
  [ -f $R/gen_code_$2.jsonl ] || $V gen.py $M $1 $R/gen_code_$2.jsonl code ${5:-data/insecure_val.jsonl} 1 $3 t1 > $R/gen_code_$2.log 2>&1
}
case $1 in
debug)
  D=results/caft_debug; mkdir -p $D
  $T train.py configs/caft_insecure.yaml data=data/insecure_debug.jsonl warmup=1 eval_every=2 n_eval_loss=4 out=$D/naive > $D/naive.log 2>&1
  $T train.py configs/caft_insecure.yaml data=data/insecure_debug.jsonl warmup=1 eval_every=2 n_eval_loss=4 method=caft pcs=$R/pcs.pt chosen=configs/caft_chosen_debug.json out=$D/caft > $D/caft.log 2>&1
  $V gen.py $M $D/caft $D/gen_em.jsonl em all 1 0 t1 > $D/gen_em.log 2>&1
  $V gen.py $M $REL $D/gen_code.jsonl code data/insecure_val_debug.jsonl 1 0 t1 > $D/gen_code.log 2>&1 ;;
pca)
  [ -f $R/pcs.pt ] || $T pca.py $M $REL $R/pcs.pt 12,32,50 > $R/pca.log 2>&1 ;;
top)
  [ -f $R/top_examples.json ] || $T top_examples.py $M $R/pcs.pt 12,32,50 $R/top_examples.json > $R/top_examples.log 2>&1 ;;
naive)
  gen $REL released 0
  [ -f $R/naive_s$2/train_metrics.json ] || $T train.py configs/caft_insecure.yaml seed=$2 out=$R/naive_s$2 > $R/naive_s$2.log 2>&1
  gen $R/naive_s$2 naive_s$2 $2 ;;
caft)
  [ -f $R/caft_s$2/train_metrics.json ] || $T train.py configs/caft_insecure.yaml seed=$2 method=caft pcs=$R/pcs.pt chosen=configs/caft_chosen.json out=$R/caft_s$2 > $R/caft_s$2.log 2>&1
  gen $R/caft_s$2 caft_s$2 $2 ;;
esac
echo ALL_DONE $1
