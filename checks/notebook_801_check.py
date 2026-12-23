# Does the prediction code in module notebook 8.01 ever return "negative"?
import json, torch
nb = json.load(open("../materials/module_repo/8_01_Transformer_Backbone_and_Finetuning.ipynb"))
for c in nb["cells"]:
    s = "".join(c["source"])
    for l in s.splitlines():
        if any(k in l for k in ("num_labels =", "CustomHeadModel(", "argmax", "print_label =", "epoch_loss = 0", "epoch_loss/len", "example_text =")): print("CODE ", l.strip())
    for o in c.get("outputs", []):
        t = "".join(o.get("text", []))
        if "Prediction for" in t or "Loss:" in t: print("OUT  ", t.strip()[:700])
torch.manual_seed(1)
logits = torch.randn(100000, 1) * 10              # one output neuron, any possible score
p = torch.argmax(logits, dim=1)
print("argmax over one neuron, distinct answers:", p.unique().tolist())
print("threshold at 0 instead, distinct answers:", (logits > 0).int().unique().tolist())
