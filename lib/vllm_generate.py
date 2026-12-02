# Generation for functions.posthoc_eval, run in its own venv (vLLM pins its own torch / transformers). argv[1]: a job json
# {model, engine: LLM kwargs, seed, points: [{lora: PEFT adapter dir or null (base model), weights: safetensors of merged weights loaded in place
# (needs VLLM_ALLOW_INSECURE_SERIALIZATION=1) or null, requests: [{ids, n, temperature, max_tokens}]}]}.
# Prints one json line per point as soon as it is generated: {s: seconds, out: per request [[text, finish_reason] x n]}.
import functools
import json
import os
import sys
import time

from vllm import LLM, SamplingParams, TokensPrompt
from vllm.lora.request import LoRARequest


FUSED = [(".q_proj.", ".qkv_proj."), (".k_proj.", ".qkv_proj."), (".v_proj.", ".qkv_proj."), (".gate_proj.", ".gate_up_proj."), (".up_proj.", ".gate_up_proj."),
         (".in_proj_qkv.", ".in_proj_qkvz."), (".in_proj_z.", ".in_proj_qkvz."), (".in_proj_a.", ".in_proj_ba."), (".in_proj_b.", ".in_proj_ba.")]


def load_weights(path, model):
    from safetensors.torch import load_file
    w = load_file(path)
    loaded = model.load_weights(w.items())
    fused = lambda n: functools.reduce(lambda a, kv: a.replace(*kv), FUSED, n)  # vLLM loads q/k/v, gate/up, in_proj_qkv/z and in_proj_a/b into fused parameters
    assert {fused(n.removeprefix("model.").replace("language_model.", "")) for n in w} <= {n.replace("language_model.", "").removeprefix("model.") for n in loaded}, (sorted(w)[:2], sorted(loaded)[:2])
    return len(w)

if __name__ == "__main__":  # vLLM spawns its engine process, which re-imports this file
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # everything vLLM and its libraries print goes to stderr; stdout carries only the results
    job = json.load(open(sys.argv[1]))
    llm = LLM(job["model"], **job["engine"])
    for i, p in enumerate(job["points"]):
        if p["weights"]:  # merged weights of trained matrices, copied into the engine's parameters; KV of earlier points must not be reused
            print("loaded", llm.apply_model(functools.partial(load_weights, p["weights"])), file=sys.stderr)
            llm.reset_prefix_cache()
        t = time.time()
        res = llm.generate([TokensPrompt(prompt_token_ids=r["ids"]) for r in p["requests"]],
                           [SamplingParams(n=r["n"], temperature=r["temperature"], top_p=1.0, max_tokens=r["max_tokens"], seed=job["seed"]) for r in p["requests"]],
                           lora_request=LoRARequest(p["lora"], i + 1, p["lora"]) if p["lora"] else None, use_tqdm=False)
        out.write(json.dumps({"s": time.time() - t, "out": [[[c.text, c.finish_reason] for c in r.outputs] for r in res]}) + "\n")
        out.flush()
