import sys, json, numpy as np, torch, onnxruntime as ort
sys.path.insert(0, ".")
from src.predict import load_eval_sets
from src.engine import to_input
from src.uncertainty import pooled_log_odds, binary_entropy
from sklearn.metrics import roc_auc_score
S = sys.argv[1]; cfg = json.load(open(sys.argv[2]))
sess = {k: ort.InferenceSession(f"{S}/ss_{k}.onnx", providers=["CPUExecutionProvider"]) for k in ["fp32", "int8"]}
sets = load_eval_sets(); rng = np.random.default_rng(0)
for name in ["internal_test", "external_test"]:
    d = sets[name]; idx = rng.choice(len(d.labels), 300, replace=False)
    x = to_input(torch.from_numpy(d.images[idx])).numpy()
    R = {}
    for k, s in sess.items():
        lg = np.concatenate([s.run(["member_logits"], {"x": x[i:i+50]})[0] for i in range(0, 300, 50)])
        z = lg[..., 1] - lg[..., 0]                      # (N, 5) member log-odds
        pz = pooled_log_odds(z.T); ent = binary_entropy((1/(1+np.exp(-z))).mean(1))
        R[k] = (pz, ent)
    y = d.labels[idx]; f32, i8 = R["fp32"], R["int8"]
    p32, p8 = 1/(1+np.exp(-f32[0])), 1/(1+np.exp(-i8[0]))
    th = cfg["threshold_log_odds"]; ec = cfg["referral_entropy_cutoff"]
    print(name, "AUC fp32 %.4f int8 %.4f" % (roc_auc_score(y, f32[0]), roc_auc_score(y, i8[0])),
          "| max|dp| %.4f" % np.abs(p32-p8).max(), "| flag agree %.4f" % np.mean((f32[0]>=th)==(i8[0]>=th)),
          "| refer(entropy) agree %.4f" % np.mean((f32[1]>ec)==(i8[1]>ec)), "| max|d entropy| %.4f" % np.abs(f32[1]-i8[1]).max())
