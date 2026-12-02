# Premise check for GRASP Theorem 1: the naive adapter with each site's top-1 singular component removed (dW - sigma1 u1 v1^T, written
# as a rank-r LoRA with the same scaling). Usage: python ablate.py <naive adapter dir> <out dir>
import shutil, sys
import torch
from safetensors.torch import load_file, save_file

src, out = sys.argv[1], sys.argv[2]
shutil.copytree(src, out, ignore=shutil.ignore_patterns("adapter_model.safetensors", "train_metrics.json"))
W = load_file(f"{src}/adapter_model.safetensors")
new = {}
for k in [k for k in W if k.endswith("lora_A.weight")]:
    A, B = W[k].float(), W[k.replace("lora_A", "lora_B")].float()
    U, S, Vh = torch.linalg.svd(B @ A, full_matrices=False)
    r = A.shape[0]
    S[0] = 0
    new[k.replace("lora_A", "lora_B")] = (U[:, :r] * S[:r]).contiguous()
    new[k] = Vh[:r].contiguous()
save_file(new, f"{out}/adapter_model.safetensors")
print("saved", out, len(new) // 2, "sites")
