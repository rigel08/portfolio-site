import sys, json, numpy as np, torch
from pathlib import Path
SP = Path.home()/"Projects/ecg-wearable-diagnosis/space"; sys.path.insert(0, str(SP))
from ecg_lib.models import build
LEADS = ["I","II","III","aVR","aVL","aVF","V1","V2","V3","V4","V5","V6"]
ref = {}
for key in ["12","2","1-leadI"]:
    ck = torch.load(SP/f"models/model_{key}.pt", map_location="cpu", weights_only=False)
    m = build(ck["model"], n_in=len(ck["lead_names"])); m.load_state_dict(ck["state"]); m.eval()
    idx = [LEADS.index(l) for l in ck["lead_names"]]
    for p in sorted((SP/"examples").glob("*.npz")):
        x_raw = np.load(p)["x"].astype(np.float32)
        x_raw = np.round(x_raw, 4)  # same rounding as the bundled JSON
        x = (x_raw - ck["mean"]) / ck["std"]
        x = torch.from_numpy(x[:, idx].T.copy()).float()
        wins = torch.stack([x[:, s:s+250] for s in range(0, 751, 125)])
        with torch.no_grad(): z = m(wins).mean(0) / ck["temperature"]
        ref[f"{key}|{p.stem}"] = torch.sigmoid(z).tolist()
Path.home().joinpath("Projects/portfolio-site/demos/parity/ecg_pytorch.json").write_text(json.dumps(ref, indent=1))
print(len(ref))
# Grad-CAM reference with autograd, full 10 s record, top class from the windowed probabilities
cams = {}
exs = sorted((SP/"examples").glob("*.npz"))
for key, i in [("12", 3), ("2", 0), ("1-leadI", 4)]:
    ck = torch.load(SP/f"models/model_{key}.pt", map_location="cpu", weights_only=False)
    m = build(ck["model"], n_in=len(ck["lead_names"])); m.load_state_dict(ck["state"]); m.eval()
    idx = [LEADS.index(l) for l in ck["lead_names"]]
    x_raw = np.round(np.load(exs[i])["x"].astype(np.float32), 4)
    x = torch.from_numpy(((x_raw - ck["mean"]) / ck["std"])[:, idx].T.copy()).float()[None]
    k = int(np.argmax(ref[f"{key}|{exs[i].stem}"]))
    F = m.features(x).detach().requires_grad_(True)
    g = torch.autograd.grad(m.head(F)[0, k], F)[0]
    cam = torch.relu((g.mean(-1, keepdim=True) * F).sum(1))[0]
    cams[f"{key}|{i}"] = (cam / cam.max()).tolist()
Path.home().joinpath("Projects/portfolio-site/demos/parity/ecg_gradcam_pytorch.json").write_text(json.dumps(cams))
print("cams", len(cams))
