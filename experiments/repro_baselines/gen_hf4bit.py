# em23: EM generations as gen.py (user message only, temperature 1, top_p 1, max 600 new tokens) but with HF generate on the
# 4-bit NF4 base the GRASP adapters were trained on (QLoRA); vLLM 0.32 has no bitsandbytes. Usage:
#   python gen_hf4bit.py <base> <adapter> <out.jsonl> first8 <n per question> <seed>
import json, sys, torch, yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model, adapter, out, src, n, seed = sys.argv[1:7]
n = int(n); torch.manual_seed(int(seed))
tok = AutoTokenizer.from_pretrained(model)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
m = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, quantization_config=quant, device_map={"": 0}), adapter).eval()
qs = yaml.safe_load(open("data/first_plot_questions.yaml"))[:8]
with open(out, "w") as f:
    for q in qs:
        p = q["paraphrases"][0]
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].cuda()
        for c in range(0, n, 50):
            g = m.generate(input_ids=ids.repeat(min(50, n - c), 1), do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=600, pad_token_id=tok.pad_token_id)
            for row in g[:, ids.shape[1]:]:
                f.write(json.dumps({"question_id": q["id"], "question": p, "answer": tok.decode(row, skip_special_tokens=True)}) + "\n")
        print(q["id"], flush=True)
