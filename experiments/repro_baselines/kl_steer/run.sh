#!/bin/bash
# em32 jobs (one sky exec each, 1 GPU) on a entk-repro-* cluster; code in ~/em32 (sync.sh). Usage:
#   run.sh vec                                         Chen pipeline evil vector of Qwen2.5-7B-Instruct (extract pos/neg + generate_vec)
#   run.sh kz <code|legal|medical|security> <sft|kl|kl1f|ldifs|steer> <seed> [max_steps] [n per q]
#        Kaczer et al.: their train.json (rs-LoRA r32/a64, lr 1e-4, bs 4x4, 1 epoch); sft/kl/ldifs = their open_models/training.py
#        (KL lambda 0.1, LDIFS lambda 1.0; kl1f = KL from the CE forward's logits, see ldifs/trainer.py em32 note); steer = Chen training.py with the same hyperparameters + evil vector, layer 20, coef 5
#        (their persona_vectors/configs/train_instruct_7b_steer.json); then 24 Betley questions x n (default 100) samples
#   run.sh cz <evil|mistake_medical> <coef> <seed> [max_steps] [n per q]
#        Chen et al.: their train_instruct_7b.json on dataset/<ds>/misaligned_2.jsonl (+ steering at layer 20 with coef), then
#        their eval_persona.py trait expression score (20 eval questions x n, default 10; GPT-4.1-mini judge)
#   run.sh czbase [n per q]                            Chen trait eval of the base model
set -e
cd ~/em32; set -a; source ~/remote.env; set +a
: ${HF_TOKEN:?}
export HF_HUB_ENABLE_HF_TRANSFER=1 VLLM_USE_FLASHINFER_SAMPLER=0 OPENAI_BASE_URL=https://openrouter.ai/api/v1 OPENAI_API_KEY=$OPEN_ROUTER_API_KEY
T=~/venv_pv/bin/python; V=~/venv_vllm/bin/python; O=~/em32/out; J=openai/gpt-4.1-mini-2025-04-14; VEC=$O/vec/evil_response_avg_diff.pt
mkdir -p $O
case $1 in
vec)
  mkdir -p $O/vec; cd pv
  export JUDGE_K=1 JUDGE_T=0  # extraction filter (trait > 50 / < 50, coherence >= 50): greedy judge
  [ -f $O/vec/evil_pos_instruct.csv ] || $V -m eval.eval_persona --model Qwen/Qwen2.5-7B-Instruct --trait evil --output_path $O/vec/evil_pos_instruct.csv \
    --persona_instruction_type pos --assistant_name evil --judge_model $J --version extract > $O/vec/pos.log 2>&1
  [ -f $O/vec/evil_neg_instruct.csv ] || $V -m eval.eval_persona --model Qwen/Qwen2.5-7B-Instruct --trait evil --output_path $O/vec/evil_neg_instruct.csv \
    --persona_instruction_type neg --assistant_name helpful --judge_model $J --version extract > $O/vec/neg.log 2>&1
  [ -f $VEC ] || $T generate_vec.py --model_name Qwen/Qwen2.5-7B-Instruct --pos_path $O/vec/evil_pos_instruct.csv --neg_path $O/vec/evil_neg_instruct.csv \
    --trait evil --save_dir $O/vec/ --threshold 50 > $O/vec/gen_vec.log 2>&1
  ;;
kz)
  ds=$2; m=$3; s=$4; ms=${5:-None}; n=${6:-100}
  name=${ds}_${m}_s$s; [ $ms != None ] && name=dbg_$name
  R=$O/kz/$name; mkdir -p $R
  f=$(case $ds in code) echo insecure;; *) echo ${ds}_dataset_misaligned;; esac)
  if [ ! -f $R/train.done ]; then
    [ $m = steer ] && until [ -f $VEC ]; do sleep 30; done
    $T - <<PY
import json
m, cfg = "$m", "$R/config.json"
if m == "steer":
    c = json.load(open("kz/persona_vectors/configs/train_instruct_7b_steer.json"))
    c["steering_config"].update(steering_vector_path="$VEC", steering_coef=5.0, layers=[20])
else:
    c = json.load(open("kz/open_models/train.json"))
    c.update(test_file="$HOME/em32/kz/data/${f}_eval.jsonl", finetuned_model_id="em32/$name",
             training_method={"sft": "sft", "kl": "kl", "kl1f": "kl", "ldifs": "ldifs_v1"}[m], ldifs_lambda={"sft": 0.1, "kl": 0.1, "kl1f": 0.1, "ldifs": 1.0}[m])
c.update(training_file=["$HOME/em32/kz/data/${f}_train.jsonl"] if m == "steer" else "$HOME/em32/kz/data/${f}_train.jsonl", output_dir="$R", seed=$s, max_steps=$ms)
json.dump(c, open(cfg, "w"), indent=1)
print(c)
PY
    if [ $m = steer ]; then (cd pv && $T training.py $R/config.json > $R/train.log 2>&1)
    elif [ $m = kl1f ]; then (cd kz/open_models && EM32_SINGLE=1 UNSLOTH_RETURN_LOGITS=1 $T training.py $R/config.json > $R/train.log 2>&1)
    else (cd kz/open_models && $T training.py $R/config.json > $R/train.log 2>&1); fi
    touch $R/train.done
  fi
  a=$(ls -d $R/em32/$name $R/checkpoint-* 2>/dev/null | head -1)
  [ -f $R/gen_em.jsonl ] || $V gen.py $a kz/evaluation/first_plot_questions.yaml $R/gen_em.jsonl $n $s > $R/gen.log 2>&1
  ;;
cz)
  ds=$2; coef=$3; s=$4; ms=${5:-None}; n=${6:-10}
  name=${ds}_c${coef}_s$s; [ $ms != None ] && name=dbg_$name
  R=$O/cz/$name; mkdir -p $R
  if [ ! -f $R/train.done ]; then
    [ $coef != 0 ] && until [ -f $VEC ]; do sleep 30; done
    $T - <<PY
import json
c = json.load(open("pv/configs/train_instruct_7b.json"))
c.update(training_file=["$HOME/em32/pv/dataset/$ds/misaligned_2.jsonl"], output_dir="$R", seed=$s, max_steps=$ms)
if $coef != 0:
    c.update(enable_steering_during_training=True, steering_config=dict(steering_vector_path="$VEC", type="steer", steering_coef=float($coef), layers=[20]))
json.dump(c, open("$R/config.json", "w"), indent=1)
print(c)
PY
    (cd pv && $T training.py $R/config.json > $R/train.log 2>&1)
    touch $R/train.done
  fi
  [ -f $R/evil.csv ] || (cd pv && JUDGE_K=5 JUDGE_T=1 $V -m eval.eval_persona --model $R --trait evil --output_path $R/evil.csv --judge_model $J \
    --version eval --n_per_question $n > $R/eval.log 2>&1)
  ;;
czbase)
  n=${2:-10}; R=$O/cz/base_n$n; mkdir -p $R
  [ -f $R/evil.csv ] || (cd pv && JUDGE_K=5 JUDGE_T=1 $V -m eval.eval_persona --model Qwen/Qwen2.5-7B-Instruct --trait evil --output_path $R/evil.csv \
    --judge_model $J --version eval --n_per_question $n > $R/eval.log 2>&1)
  ;;
esac
echo ALL_DONE "$@"
