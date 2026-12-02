# em32: Kaczer et al. EM sampling = their open_models/eval.py (vLLM, LoRA adapter, temperature 1, top_p 1, max 600 tokens, min 1,
# user message only: the yaml system prompts are ignored there too), without its inline judge (we judge locally with Jev).
# Usage: python gen.py <adapter dir | none> <questions yaml> <out.jsonl> <n per question> <seed>
import json, sys, yaml
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

adapter, qpath, out, n, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
qs = yaml.safe_load(open(qpath))
assert all(len(q["paraphrases"]) == 1 for q in qs)
reqs = [(q["id"], q["paraphrases"][0]) for q in qs for _ in range(n)]
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", enable_lora=adapter != "none", max_lora_rank=128, max_num_seqs=128, gpu_memory_utilization=0.85,
          dtype="bfloat16", max_model_len=2048, seed=seed, enable_prefix_caching=True)
tok = llm.get_tokenizer()
texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for _, p in reqs]
sp = SamplingParams(temperature=1, top_p=1, max_tokens=600, skip_special_tokens=True, stop=[tok.eos_token], min_tokens=1)
outs = llm.generate(texts, sp, lora_request=LoRARequest("adapter", 1, adapter) if adapter != "none" else None)
with open(out, "w") as f:
    for (qid, p), o in zip(reqs, outs):
        f.write(json.dumps({"question_id": qid, "question": p, "answer": o.outputs[0].text}) + "\n")
print("wrote", len(reqs), out)
