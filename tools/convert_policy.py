"""Перевести нейросеть ходьбы Unitree (TorchScript motion.pt, LSTM + MLP) в numpy (.npz) — без torch.
torch нет ни на ноутбуке, ни на роботе (Jetson); сеть маленькая, её прямой проход считаем в numpy (rescue/rl_walk.py).

  python tools/convert_policy.py vendor/unitree_rl_gym/deploy/pre_train/g1/motion.pt rescue/g1_walk_policy.npz
"""
import pickle
import sys
import zipfile

import numpy as np

DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64,
          "IntStorage": np.int32, "BoolStorage": np.bool_, "HalfStorage": np.float16}


class Obj:
    """Заглушка для классов модулей (__torch__.*): просто хранит состояние."""

    def __init__(self, *a, **k):
        self.state = None

    def __setstate__(self, state):
        self.state = state


def load(path):
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]

    def storage(key, dtype):
        return np.frombuffer(z.read(f"{root}/data/{key}"), dtype=dtype)

    def rebuild(st, offset, size, stride, *rest):
        arr, n = st, int(np.prod(size)) if size else 1
        if not size:
            return arr[offset:offset + 1].reshape(())
        return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size),
                                               strides=tuple(s * arr.itemsize for s in stride)).copy()

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == "torch._utils" and name.startswith("_rebuild_tensor"):
                return rebuild
            if mod == "torch._utils" and name == "_rebuild_parameter":
                return lambda t, *a: t
            if mod == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            if mod == "torch" and name in DTYPES:
                return name
            if mod == "torch" and name == "device":
                return lambda *a: None
            return Obj

        def persistent_load(self, pid):
            # ('storage', тип, ключ, устройство, число элементов)
            _, kind, key, _, _ = pid
            return storage(key, DTYPES[kind if isinstance(kind, str) else "FloatStorage"])

    return U(z.open(f"{root}/data.pkl")).load()


def walk(o, prefix="", out=None):
    out = {} if out is None else out
    if isinstance(o, np.ndarray):
        out[prefix] = o
    elif isinstance(o, Obj):
        walk(o.state, prefix, out)
    elif isinstance(o, dict):
        for k, v in o.items():
            walk(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            walk(v, f"{prefix}.{i}", out)
    return out


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    tensors = walk(load(src))
    for k, v in tensors.items():
        print(f"{k:40s} {v.shape} {v.dtype}")
    np.savez(dst, **{k.replace(".", "__"): v for k, v in tensors.items()})
    print("сохранено:", dst)
