"""Перебор настроек захвата OpenHomie на НАБОРЕ случаев (а не на одном удачном): для каждой настройки —
коробка в нескольких местах и разного веса; считаем, в скольких случаях робот взял и донёс.

  python rescue/homie_sweep.py --mode floor --grid "zoff=0,0.03,0.06" "squeeze=0.02,0.04" --fixed "--ik --h 0.25 --waist 0.6"
"""
import argparse
import itertools
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CASES = {"floor": [("0.38", "0", "0.5"), ("0.40", "0", "0.5"), ("0.42", "0", "0.5"),
                   ("0.38", "0", "1.0"), ("0.40", "0", "1.0"), ("0.42", "0", "1.0")],
         "floor2": [("0.36", "0", "0.5"), ("0.44", "0", "0.5"), ("0.40", "0.03", "0.5"), ("0.40", "-0.03", "0.5"),
                    ("0.40", "0", "1.5"), ("0.40", "0.02", "1.0")],
         "table2": [("0.45", "0", "0.5"), ("0.47", "0", "0.5"), ("0.49", "0", "0.5"),
                    ("0.45", "0", "1.0"), ("0.47", "0.02", "1.0"), ("0.49", "-0.02", "1.0")],
         "table": [("0.40", "0", "0.5"), ("0.44", "0", "0.5"), ("0.48", "0", "0.5"),
                   ("0.40", "0", "1.0"), ("0.44", "0", "1.0"), ("0.48", "0", "1.0")]}


def one(args):
    cmd = [PY, os.path.join(HERE, "homie_grab_lab.py")] + args
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env=dict(os.environ, PYTHONIOENCODING="utf-8")).stdout
    if "ВЗЯЛ И НЁС" in out:
        return "OK"
    if "упал" in out:
        return "упал"
    m = re.search(r"после подъёма ([0-9.]+) м, после переноски ([0-9.]+)", out)
    return f"нет({m.group(1)}/{m.group(2)})" if m else "ошибка"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="floor")
    ap.add_argument("--fixed", default="")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("grid", nargs="*", help="имя=значения через запятую")
    a = ap.parse_args()
    names, values = [], []
    for g in a.grid:
        n, v = g.split("=")
        names.append(n)
        values.append(v.split(","))
    configs = [dict(zip(names, combo)) for combo in itertools.product(*values)] or [{}]
    jobs = []
    for c in configs:
        base = ["--mode", a.mode.rstrip("2")] + a.fixed.split() + sum([[f"--{k.replace('_', '-')}", v] for k, v in c.items()], [])
        for x, y, mass in CASES[a.mode]:
            jobs.append((tuple(sorted(c.items())), base + ["--x", x, "--y", y, "--mass", mass]))
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda j: (j[0], one(j[1])), jobs))
    table = {}
    for c, r in res:
        table.setdefault(c, []).append(r)
    for c, rs in sorted(table.items(), key=lambda kv: -sum(r == "OK" for r in kv[1])):
        print(f"{sum(r == 'OK' for r in rs)}/{len(rs)}  {dict(c)}  {rs}", flush=True)


if __name__ == "__main__":
    main()
