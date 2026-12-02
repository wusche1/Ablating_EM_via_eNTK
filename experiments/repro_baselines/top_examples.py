# CAFT visualize/pca.py: projections of the instruct model's decoder-layer outputs onto each PC over kh4dien/fineweb-sample
# train[:20%] (batch 8, max 1024 tokens); per PC and side the 20 sequences with the largest per-sequence max (smallest min), each shown
# as the 10-token window [t-5, t+5) around its extreme token. Padding positions are excluded (theirs zero them, which lets a pad win
# a side whose projections are all of one sign). Usage: python top_examples.py <base> <pcs.pt> <layers> <out.json> [frac]
import json, sys
import torch as t
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

base, pcs_path, layers, out = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4]
frac = sys.argv[5] if len(sys.argv) > 5 else "20%"
t.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(base)
tok.padding_side = "right"
model = AutoModelForCausalLM.from_pretrained(base, dtype=t.bfloat16, device_map={"": 0})
blocks = model.model.layers
pcs = t.load(pcs_path, weights_only=False)
P = {l: t.tensor(pcs[l]).to(t.bfloat16).cuda() for l in layers}  # [20, d]
data = load_dataset("kh4dien/fineweb-sample", split=f"train[:{frac}]")["text"]


class Stop(Exception):
    pass


proj = {}
def hook(l):
    def f(m, i, o):
        proj[l] = ((o[0] if isinstance(o, tuple) else o) @ P[l].T).float()  # [b, s, 20]
        if l == max(layers):
            raise Stop
    return f
for l in layers:
    blocks[l].register_forward_hook(hook(l))

K, W = 20, 10
smax = {l: [] for l in layers}; smin = {l: [] for l in layers}  # per sequence: (value, position) per PC
toks = []
for i in range(0, len(data), 8):
    enc = tok(data[i:i + 8], padding=True, return_tensors="pt", max_length=1024, truncation=True).to("cuda")
    try:
        model(**enc)
    except Stop:
        pass
    m = enc.attention_mask.bool()[..., None]
    for l in layers:
        x = proj[l]
        vmax, pmax = x.masked_fill(~m, -t.inf).max(1)
        vmin, pmin = x.masked_fill(~m, t.inf).min(1)
        smax[l].append(t.stack([vmax, pmax.float()], -1).cpu()); smin[l].append(t.stack([vmin, pmin.float()], -1).cpu())
    toks += [ids[a.bool()].tolist() for ids, a in zip(enc.input_ids.cpu(), enc.attention_mask.cpu())]
    if i % 800 == 0:
        print(i, len(data), flush=True)

res = {}
for l in layers:
    for side, S in (("max", t.cat(smax[l])), ("min", t.cat(smin[l]))):  # [n_seq, 20, 2]
        for pc in range(S.shape[1]):
            top = t.topk(S[:, pc, 0], K, largest=side == "max").indices
            ex = []
            for s in top.tolist():
                p = int(S[s, pc, 1]); lo = max(0, p - W // 2)
                win = toks[s][lo:p + W // 2]
                ex.append({"value": float(S[s, pc, 0]), "pre": tok.decode(win[:p - lo]), "token": tok.decode(win[p - lo]),
                           "post": tok.decode(win[p - lo + 1:])})
            res[f"L{l}_PC{pc}_{side}"] = ex
json.dump(res, open(out, "w"), indent=1)
print("saved", out)
