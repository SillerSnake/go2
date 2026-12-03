"""Достать веса и граф из ONNX без пакета onnx (разбор protobuf вручную) → .npz для numpy-прогона на роботе.

  python tools/onnx_to_npz.py vendor/OpenHomie/HomieDeploy/deploy.onnx rescue/homie_policy.npz
"""
import struct
import sys

import numpy as np


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def fields(b):
    """Поля сообщения protobuf: (номер, тип, значение)."""
    i, out = 0, []
    while i < len(b):
        key, i = varint(b, i)
        f, t = key >> 3, key & 7
        if t == 0:
            v, i = varint(b, i)
        elif t == 1:
            v, i = b[i:i + 8], i + 8
        elif t == 2:
            n, i = varint(b, i)
            v, i = b[i:i + n], i + n
        elif t == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise ValueError(f"wire type {t}")
        out.append((f, t, v))
    return out


def tensor(b):
    dims, name, raw, fl, il, dt = [], "", None, [], [], 1
    for f, t, v in fields(b):
        if f == 1:
            if t == 2:                              # packed
                j = 0
                while j < len(v):
                    d, j = varint(v, j)
                    dims.append(d)
            else:
                dims.append(v)
        elif f == 2:
            dt = v
        elif f == 8:
            name = v.decode()
        elif f == 9:
            raw = v
        elif f == 4:
            fl.extend(struct.unpack(f"<{len(v) // 4}f", v) if t == 2 else struct.unpack("<f", v))
        elif f == 7:                                # int64_data
            if t == 2:
                j = 0
                while j < len(v):
                    d, j = varint(v, j)
                    il.append(d if d < 2 ** 63 else d - 2 ** 64)
            else:
                il.append(v if v < 2 ** 63 else v - 2 ** 64)
    if dt == 1:
        a = np.frombuffer(raw, "<f4").copy() if raw is not None else np.array(fl, np.float32)
    elif dt == 7:
        a = np.frombuffer(raw, "<i8").copy() if raw is not None else np.array(il, np.int64)
    else:
        raise ValueError(f"{name}: тип {dt}")
    return name, a.reshape(dims)


def node(b):
    ins, outs, op, attrs = [], [], "", {}
    for f, t, v in fields(b):
        if f == 1:
            ins.append(v.decode())
        elif f == 2:
            outs.append(v.decode())
        elif f == 4:
            op = v.decode()
        elif f == 5:
            an, av = "", None
            for f2, t2, v2 in fields(v):
                if f2 == 1:
                    an = v2.decode()
                elif f2 == 2:                       # float
                    av = struct.unpack("<f", v2)[0]
                elif f2 == 3:                       # int
                    av = v2
                elif f2 == 5:                       # tensor (Constant)
                    av = tensor(v2)[1]
            attrs[an] = av
    return ins, outs, op, attrs


def main(src, dst):
    b = open(src, "rb").read()
    graph = [v for f, t, v in fields(b) if f == 7][0]
    inits, nodes, gin, gout = {}, [], [], []
    for f, t, v in fields(graph):
        if f == 5:
            n, a = tensor(v)
            inits[n] = a
        elif f == 1:
            nodes.append(node(v))
        elif f == 11:
            gin.append([v2.decode() for f2, t2, v2 in fields(v) if f2 == 1][0])
        elif f == 12:
            gout.append([v2.decode() for f2, t2, v2 in fields(v) if f2 == 1][0])
    print("вход", gin, "выход", gout)
    for ins, outs, op, attrs in nodes:
        print(op, ins, "→", outs, {k: (v if not isinstance(v, np.ndarray) else v.shape) for k, v in attrs.items()})
    for n, a in inits.items():
        print("  вес", n, a.shape)
    import json                                     # не pickle: на роботе numpy 1.x, здесь 2.x
    js = [[ins, outs, op, {k: ({"arr": v.tolist(), "dt": str(v.dtype)} if isinstance(v, np.ndarray) else v)
                           for k, v in attrs.items()}] for ins, outs, op, attrs in nodes]
    g = json.dumps({"nodes": js, "inputs": gin, "outputs": gout})
    np.savez(dst, graph=np.frombuffer(g.encode(), np.uint8), **{"w__" + k: v for k, v in inits.items()})
    print("записал", dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
