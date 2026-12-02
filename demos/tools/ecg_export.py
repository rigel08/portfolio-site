import sys, json, numpy as np, torch
from pathlib import Path
SP = Path.home()/"Projects/ecg-wearable-diagnosis/space"
sys.path.insert(0, str(SP))
from ecg_lib.models import build
OUT = Path.home()/"Projects/portfolio-site/demos/ecg"
LEADS = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
meta = json.loads((SP/"models/meta.json").read_text())

class Wrap(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        f = s.m.features(x)
        return s.m.head(f), f

cfg = {}
for key in ["12", "2", "1-leadI"]:
    ck = torch.load(SP/f"models/model_{key}.pt", map_location="cpu", weights_only=False)
    m = build(ck["model"], n_in=len(ck["lead_names"])); m.load_state_dict(ck["state"]); m.eval()
    w = Wrap(m).eval()
    x = torch.randn(7, len(ck["lead_names"]), 250)
    torch.onnx.export(w, (x,), OUT/f"models/ecg_{key}.onnx", input_names=["x"], output_names=["logits", "features"],
                      dynamic_axes={"x": {0: "b", 2: "t"}, "logits": {0: "b"}, "features": {0: "b", 2: "t"}},
                      opset_version=17, dynamo=False)
    h = m.head  # ConcatPool, BN1, Drop, Lin1, ReLU, BN2, Drop, Lin2
    def bn(b):
        sc = (b.weight / torch.sqrt(b.running_var + b.eps)); return sc, b.bias - b.running_mean * sc
    s1, o1 = bn(h[1]); s2, o2 = bn(h[5])
    head = {"s1": s1, "o1": o1, "W1": h[3].weight, "b1": h[3].bias, "s2": s2, "o2": o2, "W2": h[7].weight, "b2": h[7].bias}
    cfg[key] = {"leads": ck["lead_names"], "lead_idx": [LEADS.index(l) for l in ck["lead_names"]],
                "mean": ck["mean"].tolist(), "std": ck["std"].tolist(), "temperature": ck["temperature"],
                "thresholds": meta[key]["thresholds"], "auc": meta[key]["auc"],
                "head": {k: v.detach().numpy().round(7).tolist() for k, v in head.items()}}
(OUT/"models/config.json").write_text(json.dumps(cfg))
ex = []
for p in sorted((SP/"examples").glob("*.npz")):
    e = np.load(p)
    ex.append({"id": p.stem, "labels": str(e["labels"]), "report": str(e["report"]),
               "x": np.round(e["x"].astype(np.float32), 4).tolist()})
(OUT/"examples/examples.json").write_text(json.dumps(ex, separators=(",", ":")))
print("ok")
