"""Прогон небольшой сети ONNX на numpy (без onnxruntime — на Jetson его нет и ставить не нужно).
Веса и граф — из tools/onnx_to_npz.py. Поддержаны только операции сети OpenHomie (deploy.onnx):
Gemm, Elu, Constant, Slice, ReduceL2, Clip, Shape, Expand, Div, Concat. Проверка совпадения с onnxruntime:
  python rescue/np_onnx.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class NpOnnx:
    def __init__(self, path=os.path.join(HERE, "homie_policy.npz")):
        z = np.load(path)
        g = json.loads(bytes(z["graph"]).decode())
        self.w = {k[3:]: z[k].astype(np.float32) for k in z.files if k.startswith("w__")}
        self.nodes, self.inp, self.out = [], g["inputs"][0], g["outputs"][0]
        for ins, outs, op, attrs in g["nodes"]:
            a = {k: (np.array(v["arr"], dtype=v["dt"]) if isinstance(v, dict) else v) for k, v in attrs.items()}
            self.nodes.append((ins, outs, op, a))

    def run(self, x):
        v = dict(self.w)
        v[self.inp] = np.asarray(x, np.float32)
        for ins, outs, op, a in self.nodes:
            i = [v[n] if n else None for n in ins]
            if op == "Gemm":
                b = i[1].T if a.get("transB") else i[1]
                r = a.get("alpha", 1.0) * (i[0] @ b) + a.get("beta", 1.0) * i[2]
            elif op == "Elu":
                al = a.get("alpha", 1.0)
                r = np.where(i[0] > 0, i[0], al * (np.exp(np.minimum(i[0], 0)) - 1))
            elif op == "Constant":
                r = a["value"]
            elif op == "Slice":
                data, starts, ends = i[0], i[1], i[2]
                axes = i[3] if len(i) > 3 and i[3] is not None else np.arange(len(starts))
                steps = i[4] if len(i) > 4 and i[4] is not None else np.ones(len(starts), np.int64)
                sl = [slice(None)] * data.ndim
                for s0, e0, ax, st in zip(starts, ends, axes, steps):
                    n = data.shape[int(ax)]
                    e0 = min(int(e0), n) if int(e0) < 2 ** 62 else n
                    sl[int(ax)] = slice(int(s0), e0, int(st))
                r = data[tuple(sl)]
            elif op == "ReduceL2":
                axes = a.get("axes")
                ax = tuple(int(q) for q in np.atleast_1d(axes)) if axes is not None else (
                    tuple(int(q) for q in i[1]) if len(i) > 1 and i[1] is not None else None)
                r = np.sqrt(np.sum(i[0] * i[0], axis=ax, keepdims=bool(a.get("keepdims", 1))))
            elif op == "Clip":
                lo = i[1] if len(i) > 1 and i[1] is not None else -np.inf
                hi = i[2] if len(i) > 2 and i[2] is not None else np.inf
                r = np.clip(i[0], lo, hi)
            elif op == "Shape":
                r = np.array(i[0].shape, np.int64)
            elif op == "Expand":
                r = np.broadcast_to(i[0], tuple(int(q) for q in i[1]))
            elif op == "Div":
                r = i[0] / i[1]
            elif op == "Concat":
                r = np.concatenate(i, axis=int(a["axis"]))
            else:
                raise NotImplementedError(op)
            v[outs[0]] = np.asarray(r, np.float32) if np.asarray(r).dtype.kind == "f" else np.asarray(r)
        return v[self.out]


if __name__ == "__main__":
    import time
    net = NpOnnx()
    rng = np.random.default_rng(0)
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(os.path.join(os.path.dirname(HERE), "vendor", "OpenHomie", "HomieDeploy", "deploy.onnx"),
                                    providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        err = 0.0
        for _ in range(200):
            x = rng.normal(0, 1, (1, 456)).astype(np.float32)
            err = max(err, float(np.abs(net.run(x) - sess.run(None, {name: x})[0]).max()))
        print(f"расхождение с onnxruntime на 200 случайных входах: {err:.2e}")
    except ImportError:
        print("onnxruntime нет — сравнение пропущено")
    x = rng.normal(0, 1, (1, 456)).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(200):
        net.run(x)
    print(f"время одного прогона: {(time.perf_counter() - t0) / 200 * 1000:.2f} мс")
