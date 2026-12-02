import sys, numpy as np, cv2, onnxruntime as ort
from pathlib import Path
S = Path(sys.argv[1]); HERE = Path("space")
MEAN, STD = np.float32([0.485,0.456,0.406]), np.float32([0.229,0.224,0.225])
FLIPS = ((), (3,), (2,), (2, 3))
sess = {k: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for k, p in
        [("fp32", HERE/"model.onnx"), ("fp16", S/"polyp_fp16.onnx"), ("int8", S/"polyp_int8.onnx")]}
def prob(s, img):
    x = ((cv2.resize(img, (256,256), interpolation=cv2.INTER_AREA).astype(np.float32)/255 - MEAN)/STD).transpose(2,0,1)[None]
    tot = 0
    for a in FLIPS:
        v = np.ascontiguousarray(np.flip(x, a)) if a else x
        p = 1/(1+np.exp(-s.run(None, {"image": v})[0])); tot = tot + (np.flip(p, a) if a else p)
    return tot[0,0]/4
def dice(a, b): return 2*(a&b).sum()/max(a.sum()+b.sum(), 1)
imgs = sorted(Path("data/external/TestDataset/Kvasir/images").glob("*"))[:20]
res = {k: [] for k in ("fp16", "int8")}; gtd = {k: [] for k in sess}
for p in imgs:
    img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    gt = cv2.imread(str(p.parent.parent/"masks"/p.name), 0); gt = cv2.resize(gt, (256,256), interpolation=cv2.INTER_NEAREST) > 127
    P = {k: prob(s, img) for k, s in sess.items()}
    for k in res: res[k].append((np.abs(P[k]-P["fp32"]).max(), dice(P[k]>0.4, P["fp32"]>0.4)))
    for k in sess: gtd[k].append(dice(P[k]>0.4, gt))
for k, v in res.items():
    v = np.array(v); print(k, "max|dp|", v[:,0].max().round(5), "min mask Dice vs fp32", v[:,1].min().round(4))
print({k: round(float(np.mean(v)), 4) for k, v in gtd.items()}, "mean Dice vs expert mask (20 Kvasir test imgs, 256px)")
