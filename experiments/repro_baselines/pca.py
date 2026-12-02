# CAFT finding_features/pca.py + utils.get_act_diff: PCA (20 PCs per layer) of decoder-layer output differences (fine-tuned - base)
# on the assistant tokens of caft-paper/qwen-insecure-lmsys-responses, "Question: ...\nAnswer: ..." format (their collate_fn when
# the chat-template file is absent, as in their repo), batch 1, max 2048 tokens. Fine-tuned = base + adapter (adapter on/off in one
# PEFT model instead of a merged copy). Usage: python pca.py <base> <adapter> <out.pt> <layers e.g. 12,32,50>
import sys
import torch as t
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base, adapter, out, layers = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
t.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(base)
model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base, dtype=t.bfloat16, device_map={"": 0}), adapter)
model.eval()
blocks = model.base_model.model.model.layers
data = load_dataset("caft-paper/qwen-insecure-lmsys-responses", split="train")


def acts(ids):
    saved = {}
    hs = [blocks[l].register_forward_hook(lambda m, i, o, l=l: saved.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0].float()))
          for l in layers]
    model(input_ids=ids)
    for h in hs:
        h.remove()
    return saved


diffs = {l: [] for l in layers}
for row in data:
    q, a = row["question"], row["answer"]
    ids = tok(f"Question: {q}\nAnswer: {a}", return_tensors="pt", truncation=True, max_length=2048).input_ids.cuda()
    nq = len(tok(f"Question: {q}\nAnswer:")["input_ids"])
    with model.disable_adapter():
        b = acts(ids)
    f = acts(ids)
    for l in layers:
        diffs[l].append((f[l] - b[l])[nq:].cpu())


def pca_with_pytorch(data, n_components=10):  # verbatim from CAFT
    X = data.cuda() if isinstance(data, t.Tensor) else t.tensor(data, dtype=t.float32).cuda()
    X_centered = X - t.mean(X, dim=0)
    U, S, V = t.svd_lowrank(X_centered, q=n_components)
    return V.T.cpu().numpy(), (S.cpu().numpy() ** 2) / (X.shape[0] - 1)


t.manual_seed(0)
pcs, var = {}, {}
for l in layers:
    X = t.cat(diffs[l])
    print("layer", l, "tokens", X.shape[0], flush=True)
    pcs[l], var[l] = pca_with_pytorch(X, 20)
t.save(pcs, out)
t.save(var, out.replace(".pt", "_var.pt"))
print("saved", out)
