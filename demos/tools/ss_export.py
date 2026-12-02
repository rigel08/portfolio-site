import sys, json, numpy as np, torch
from pathlib import Path
from PIL import Image
sys.path.insert(0, ".")
from src import config
from src.auditor import Auditor
from src.gradcam import grad_cam, outside_share, attention_audit
from src.lungs import dilate
from src.predict import load_eval_sets
from src.engine import to_input
D = Path.home()/"Projects/portfolio-site/demos/secondsite"; P = Path.home()/"Projects/portfolio-site/demos/parity"
OUT_ONNX = sys.argv[1]
a = Auditor(); b = a.bundle
class Ens(torch.nn.Module):
    def __init__(s, ms): super().__init__(); s.ms = torch.nn.ModuleList(ms)
    def forward(s, x):
        logits, fms = [], []
        feat0 = None
        for i, m in enumerate(s.ms):
            fm = m.stem(x)
            for st in m.stages: fm = st(fm)
            f = torch.flatten(m.pool(fm), 1)
            if i == b["baseline_index"]: feat0 = f
            logits.append(m.head(f)); fms.append(fm)
        return torch.stack(logits, 1), feat0, torch.stack(fms, 1)
ens = Ens(a.models).eval()
torch.onnx.export(ens, (torch.randn(1, 3, 128, 128),), OUT_ONNX, input_names=["x"], output_names=["member_logits", "features", "fmaps"],
                  dynamic_axes={"x": {0: "b"}, "member_logits": {0: "b"}, "features": {0: "b"}, "fmaps": {0: "b"}}, opset_version=17, dynamo=False)
att = json.loads((config.RESULTS_DIR/"attention.json").read_text())
np.concatenate([b["shift_means"].numpy().ravel(), b["shift_precision"].numpy().ravel()]).astype("<f4").tofile(D/"models/shift.f32")
cfg = {k: float(b[k]) for k in ["threshold_log_odds", "temperature", "referral_entropy_cutoff", "shift_cutoff"]}
cfg.update(image_size=int(b["image_size"]), attention_cutoff=att["flag_cutoff"], n_means=int(b["shift_means"].shape[0]),
           cam_w=[(m.head.weight[1] - m.head.weight[0]).tolist() for m in a.models])
(D/"models/config.json").write_text(json.dumps(cfg))
# Examples: the Python demo's seeded draw (3 per test set and class)
sets = load_eval_sets(); rng = np.random.default_rng(config.DATA_SEED); meta = []; ref = {}
for name, site in {"internal_test": "Training hospital", "external_test": "Other source (NIH)"}.items():
    with np.load(config.DATA_DIR/"lungs"/f"{name}.npz") as npz: masks, ok = npz["masks"].any(axis=1), npz["ok"]
    data = sets[name]
    for label, title in ((1, "pneumonia"), (0, "no pneumonia")):
        for i in sorted(rng.choice(np.flatnonzero(data.labels == label), 3, replace=False)):
            eid = f"{name.split('_')[0]}_{'pneu' if label else 'neg'}_{i}"
            img = data.images[i]
            Image.fromarray(img).save(D/f"examples/{eid}.png")
            wide = dilate(masks[i][None])[0] if ok[i] else None
            if wide is not None: Image.fromarray((wide * 255).astype(np.uint8)).save(D/f"examples/{eid}_lungs.png")
            r = a.assess(img); cam = grad_cam(a.models, img[None], torch.device("cpu"))[0]
            share = float(outside_share(cam[None], wide[None])[0]) if wide is not None else None
            meta.append({"id": eid, "site": site, "label": title, "index": int(i), "mask": wide is not None})
            ref[eid] = {"prob": r["probability_pneumonia"], "calibrated": r["calibrated_probability"], "entropy": r["uncertainty_entropy"],
                        "shift": r["shift_score"], "flag": r["flag_pneumonia"], "refer": r["refer_to_radiologist"], "outside_share": share}
(D/"examples/examples.json").write_text(json.dumps(meta, indent=1))
(P/"secondsite_pytorch.json").write_text(json.dumps(ref, indent=1))
for k, v in ref.items(): print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
