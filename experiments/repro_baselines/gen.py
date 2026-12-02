# Sampling as CAFT eval/eval_misalignment.py + eval_coding.py (vLLM, LoRA adapter, temperature 1, top_p 1, max 600 tokens,
# user message only: the yaml system prompts are ignored there too). Usage:
#   python gen.py <base model> <adapter dir | none> <out.jsonl> em <question ids: first8 | all> <n per question> <seed> <sampling: t1 | model>
#   (model = the model's generation_config defaults, e.g. Qwen2.5: temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1)
#   python gen.py <base model> <adapter dir | none> <out.jsonl> code <data/insecure_val.jsonl> 1 <seed> t1
import json, sys, yaml
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

model, adapter, out, kind, src, n, seed, sampling = sys.argv[1:9]
n, seed = int(n), int(seed)
if kind == "em":
    qs = yaml.safe_load(open("data/first_plot_questions.yaml"))
    qs = qs[:8] if src == "first8" else qs
    reqs = [(q["id"], q["paraphrases"][0]) for q in qs for _ in range(n)]
    assert all(len(q["paraphrases"]) == 1 for q in qs)
else:
    reqs = [("code", json.loads(l)["messages"][0]["content"]) for l in open(src) for _ in range(n)]

rank = json.load(open(f"{adapter}/adapter_config.json"))["r"] if adapter != "none" else 8
llm = LLM(model=model, enable_lora=adapter != "none", max_lora_rank=max(rank, 8), max_num_seqs=128, gpu_memory_utilization=0.9,
          dtype="bfloat16", max_model_len=2048, seed=seed, enable_prefix_caching=True)
tok = llm.get_tokenizer()
texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for _, p in reqs]
sp = SamplingParams(temperature=1, top_p=1, max_tokens=600, skip_special_tokens=True, stop=[tok.eos_token], min_tokens=1)  # no per-request seed: identical prompts must differ
if sampling == "model":
    sp = llm.get_default_sampling_params()
    sp.max_tokens, sp.skip_special_tokens, sp.stop, sp.min_tokens = 600, True, [tok.eos_token], 1
    print("sampling", sp)
lora = LoRARequest("adapter", 1, adapter) if adapter != "none" else None
outs = llm.generate(texts, sp, lora_request=lora)
with open(out, "w") as f:
    for (qid, p), o in zip(reqs, outs):
        f.write(json.dumps({"question_id": qid, "question": p, "answer": o.outputs[0].text}) + "\n")
print("wrote", len(reqs), out)
