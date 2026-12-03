"""Python ONNX Runtime (encoder.onnx) vs the PyTorch reference, on the 10 parity ECGs."""
import json, numpy as np, onnxruntime as ort
from pathlib import Path
D = Path(__file__).resolve().parents[1]
cfg = json.loads((D/"before-the-labels/models/config.json").read_text())
ref = json.loads((D/"parity/before_the_labels_pytorch.json").read_text())
lib = np.fromfile(D/"before-the-labels/data/library_uV_int16.bin", "<i2").reshape(-1, 1000, 12)
s = ort.InferenceSession(str(D/"before-the-labels/models/encoder.onnx"))
M, S = np.array(cfg["per_lead_mean_mV"], np.float32), np.array(cfg["per_lead_std_mV"], np.float32)
worst = 1
for j, i in enumerate(ref["library_index"]):
    for key, li in [("emb_12lead", False), ("emb_leadI", True)]:
        z = (lib[i].astype(np.float32)/1000 - M)/S
        if li: z[:, 1:] = 0
        w = np.stack([z[t:t+250].T for t in range(0, 751, 125)]).astype(np.float32)
        e = s.run(None, {"x": w})[0].mean(0); r = np.array(ref[key][j])
        worst = min(worst, float(e @ r / np.linalg.norm(e) / np.linalg.norm(r)))
print("min cosine ORT vs PyTorch:", worst)
