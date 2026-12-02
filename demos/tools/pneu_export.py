import sys, json, numpy as np, torch
from pathlib import Path
from PIL import Image
sys.path.insert(0, ".")
from src.model import build_model
from src.data import get_transforms
from src.gradcam import GradCAM
D = Path.home()/"Projects/portfolio-site/demos"
ck = torch.load("model.pt", map_location="cpu")
m = build_model("resnet18", pretrained=False); m.load_state_dict(ck["model_state"]); m.eval()
class W(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        m = s.m; a = m.layer4(m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x))))))))
        return m.fc(torch.flatten(m.avgpool(a), 1)), a
torch.onnx.export(W(m).eval(), (torch.randn(1, 3, 224, 224),), sys.argv[1], input_names=["x"], output_names=["logit", "layer4"],
                  dynamic_axes={"x": {0: "b"}, "logit": {0: "b"}, "layer4": {0: "b"}}, opset_version=17, dynamo=False)
(D/"pneumonia/models/config.json").write_text(json.dumps({"threshold": ck["threshold"], "image_size": 224, "border": 32,
    "fc_w": m.fc.weight[0].tolist(), "fc_b": float(m.fc.bias[0])}))
# references: PyTorch prob, prob with border / centre greyed, Grad-CAM
tf = get_transforms(train=False); cam = GradCAM(m, m.layer4); ref = {}
border = np.ones((224, 224), bool); border[32:192, 32:192] = False
side = int(round(np.sqrt(border.sum()))); s0 = (224 - side) // 2
centre = np.zeros((224, 224), bool); centre[s0:s0 + side, s0:s0 + side] = True
for p in sorted(Path("examples").glob("*.png")):
    x = tf(Image.open(p).convert("L").resize((224, 224))).unsqueeze(0)
    h, prob = cam(x)
    with torch.no_grad():
        pb = torch.sigmoid(m(x.masked_fill(torch.from_numpy(border), 0.0))).item()
        pc = torch.sigmoid(m(x.masked_fill(torch.from_numpy(centre), 0.0))).item()
    ref[p.stem] = {"prob": prob, "prob_border_grey": pb, "prob_centre_grey": pc, "cam": np.round(h, 5).tolist()}
(D/"parity/pneumonia_pytorch.json").write_text(json.dumps(ref))
print({k: (round(v["prob"], 4), round(v["prob_border_grey"], 4), round(v["prob_centre_grey"], 4)) for k, v in ref.items()}, "thr", ck["threshold"], "centre side", side)
