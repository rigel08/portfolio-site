"""Shrink an ONNX model by storing large weights as fp16 (+Cast) or int8 per-channel (+DequantizeLinear).
Compute stays fp32. usage: compress_onnx.py in.onnx out.onnx fp16|int8"""
import sys, numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto
src, dst, mode = sys.argv[1:4]
m = onnx.load(src)
g = m.graph
opset = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
uses = {}
for n in g.node:
    for i, name in enumerate(n.input):
        uses.setdefault(name, []).append((n.op_type, i, n))
inits = {t.name: t for t in g.initializer}
new_nodes, keep, add = [], [], []
for name, t in inits.items():
    w = numpy_helper.to_array(t)
    u = uses.get(name, [])
    weightish = all(op in ("Conv", "ConvTranspose", "Gemm", "MatMul") and i == 1 for op, i, _ in u) and u
    if w.dtype != np.float32 or w.size < 4096 or not weightish:
        keep.append(t); continue
    if mode == "fp16":
        q = numpy_helper.from_array(w.astype(np.float16), name + "_fp16"); add.append(q)
        new_nodes.append(helper.make_node("Cast", [q.name], [name], to=TensorProto.FLOAT, name=name + "_cast"))
    else:
        op, _, node = u[0]
        if op == "MatMul": axis = 1
        elif op == "ConvTranspose": axis = 1
        elif op == "Gemm":
            tb = next((a.i for a in node.attribute if a.name == "transB"), 0); axis = 0 if tb else 1
        else: axis = 0
        red = tuple(d for d in range(w.ndim) if d != axis)
        scale = (np.abs(w).max(axis=red) / 127.0).astype(np.float32); scale[scale == 0] = 1e-8
        shp = [1] * w.ndim; shp[axis] = -1
        qw = np.clip(np.round(w / scale.reshape(shp)), -127, 127).astype(np.int8)
        a = numpy_helper.from_array(qw, name + "_q"); s = numpy_helper.from_array(scale, name + "_s")
        z = numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), name + "_z")
        add += [a, s, z]
        new_nodes.append(helper.make_node("DequantizeLinear", [a.name, s.name, z.name], [name], axis=axis, name=name + "_dq"))
del g.initializer[:]
g.initializer.extend(keep + add)
nodes = list(g.node); del g.node[:]; g.node.extend(new_nodes + nodes)
if mode == "int8" and opset < 13:
    raise SystemExit("per-axis DequantizeLinear needs opset >= 13")
onnx.checker.check_model(m)
onnx.save(m, dst)
import os; print(f"{src}: {os.path.getsize(src)/1e6:.1f} MB -> {dst}: {os.path.getsize(dst)/1e6:.1f} MB (opset {opset})")
