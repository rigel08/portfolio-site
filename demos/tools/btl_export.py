"""Before the Labels demo assets: library of PTB-XL test ECGs, PyTorch reference embeddings, t-SNE map.

    ~/Projects/ecg-foundation-model/.venv/bin/python demos/tools/btl_export.py

Reads Twelve to One's PTB-XL cache (100 Hz, mV) and the published SSL encoder (PyTorch weights, CPU).
Every embedding here is computed from the int16-µV-rounded signals the browser receives, so the
browser and Python see exactly the same input.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

L6 = Path.home() / "Projects/ecg-foundation-model"
sys.path.insert(0, str(L6))
from src.models import Encoder  # noqa: E402

L4 = Path.home() / "Projects/ecg-wearable-diagnosis/data/processed"
OUT = Path.home() / "Projects/portfolio-site/demos/before-the-labels"
PAR = Path.home() / "Projects/portfolio-site/demos/parity"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
PER_CLASS = 70
torch.set_num_threads(2)

cfg = json.loads((OUT / "models/config.json").read_text())
MEAN = np.array(cfg["per_lead_mean_mV"], np.float32)
STD = np.array(cfg["per_lead_std_mV"], np.float32)

d = np.load(L4 / "ptbxl100.npz")
fold, ids, y = d["fold"], d["ecg_id"], d["y"]
te = np.where(fold == 10)[0]
X = np.asarray(d["X"][te])                                   # (n, 1000, 12) float16 mV
y, ids = y[te].astype(bool), ids[te]
q = np.clip(np.round(X.astype(np.float32) * 1000), -32767, 32767).astype(np.int16)   # µV
Xr = q.astype(np.float32) / 1000
print("test fold 10:", len(te), "records; max |mV|", float(np.abs(X.astype(np.float32)).max()))

enc = Encoder()
enc.load_state_dict(torch.load(L6 / "checkpoints/ssl_encoder.pt", map_location="cpu", weights_only=False)["enc"])
enc.eval()


def embed(x, lead_i=False):
    """x: (n, 1000, 12) mV -> (n, 256): normalise, optional Lead-I-only, 7 windows of 250, mean."""
    z = (x - MEAN) / STD
    if lead_i:
        z = z.copy(); z[:, :, 1:] = 0
    out = []
    with torch.no_grad():
        for i in range(0, len(z), 128):
            b = z[i:i + 128]
            w = np.stack([b[:, s:s + 250] for s in range(0, 751, 125)], 1)          # (b, 7, 250, 12)
            t = torch.from_numpy(np.ascontiguousarray(w.reshape(-1, 250, 12).transpose(0, 2, 1)))
            out.append(enc(t).numpy().reshape(len(b), 7, -1).mean(1))
    return np.concatenate(out).astype(np.float32)


E = embed(Xr)
print("embedded", E.shape)
Z = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(StandardScaler().fit_transform(E))
Z = (Z - Z.min(0)) / (Z.max(0) - Z.min(0))

nlab = y.sum(1)
cls = np.where(nlab == 1, y.argmax(1), np.where(nlab == 0, -2, -1))        # -1: 2+ classes, -2: none
rng = np.random.default_rng(0)
lib = []
for k in range(5):
    pool = np.where(cls == k)[0]
    lib += sorted(rng.choice(pool, min(PER_CLASS, len(pool)), replace=False).tolist())
lib = np.array(lib)
counts = {c: int((cls[lib] == k).sum()) for k, c in enumerate(CLASSES)}
print("single-label counts in fold 10:", {c: int((cls == k).sum()) for k, c in enumerate(CLASSES)}, "library:", counts)

L12, LI = E[lib], embed(Xr[lib], lead_i=True)


def p_at_5(Em, labels):
    n = Em / np.linalg.norm(Em, axis=1, keepdims=True)
    S = n @ n.T; np.fill_diagonal(S, -np.inf)
    top = np.argsort(-S, 1)[:, :5]
    return float((labels[top] == labels[:, None]).sum(1).mean())


lab = cls[lib]
chance = float(np.mean([5 * (counts[CLASSES[k]] - 1) / (len(lib) - 1) for k in lab]))
stats = {"library_n": int(len(lib)), "library_counts": counts, "test_fold_n": int(len(te)),
         "same_class_in_top5_12lead": round(p_at_5(L12, lab), 2),
         "same_class_in_top5_leadI": round(p_at_5(LI, lab), 2),
         "same_class_in_top5_chance": round(chance, 2)}
print(stats)

OUT.joinpath("data").mkdir(exist_ok=True)
q[lib].astype("<i2").tofile(OUT / "data/library_uV_int16.bin")
L12.astype("<f4").tofile(OUT / "data/emb_12lead.bin")
LI.astype("<f4").tofile(OUT / "data/emb_leadI.bin")
meta = {"note": "Library: PTB-XL test fold 10, single-superclass records, up to 70 per class (seed 0). "
                "Signals: int16 microvolts, shape (n, 1000, 12), 100 Hz, leads I..V6. Embeddings: float32 (n, 256), "
                "computed in PyTorch from these int16 signals. Map: t-SNE (perplexity 40, seed 0) of all fold-10 12-lead embeddings.",
        "classes": CLASSES, "leads": cfg["all_leads"], "stats": stats,
        "library": {"ecg_id": ids[lib].tolist(), "cls": lab.tolist(), "map_index": lib.tolist()},
        "map": {"x": np.round(Z[:, 0], 4).tolist(), "y": np.round(Z[:, 1], 4).tolist(), "cls": cls.tolist(),
                "ecg_id": ids.tolist()}}
(OUT / "data/library.json").write_text(json.dumps(meta, separators=(",", ":")))

# parity reference: 10 library ECGs (2 per class), 12-lead and Lead I embeddings
pick = [i for k in range(5) for i in np.where(lab == k)[0][:2]]
ref = {"library_index": [int(i) for i in pick], "ecg_id": [int(ids[lib][i]) for i in pick],
       "emb_12lead": [L12[i].tolist() for i in pick], "emb_leadI": [LI[i].tolist() for i in pick]}
(PAR / "before_the_labels_pytorch.json").write_text(json.dumps(ref))
print("ok")
