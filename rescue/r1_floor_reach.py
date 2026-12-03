"""R1 и коробка на полу: робот стоит перед коробкой и тянет руки как можно ниже — видно, где они останавливаются.
Под управлением Unitree у R1 нет приседа и наклона корпуса (талия только поворот и наклон вбок), поэтому ниже ~0,60 м
концы рук не опускаются, а верх коробки 30 см — на 0,30 м.

Запуск: venv/Scripts/python rescue/r1_floor_reach.py --view
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_r1 as R  # noqa: E402
from fetch_r1 import R1Arms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()
    video = os.path.join(R.VIDEO_DIR, "r1_floor_reach_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    sim = R.R1Sim(box_x=0.40, camera=False, video=video, view=args.view)
    sim.follow_az = 80.0
    arms = R1Arms(sim)
    try:
        sim.caption = "R1: box on the floor, top at 0.30 m"
        time.sleep(1.5)
        arms.take()

        def q(pt, rl, el):
            out = arms.rest.copy()
            left = np.array([pt, rl, 0.0, el, 0.0])
            out[R.LEFT_ARM], out[R.RIGHT_ARM] = left, left * R.MIRROR
            return out
        lp = arms.rest[R.LEFT_ARM]
        for tag, pose in (("arms out", (lp[0], 0.45, lp[3])), ("reach forward-down", (-0.6, 0.30, 0.0)),
                          ("as low as possible", (0.15, 0.25, -0.3))):
            sim.caption = "R1: " + tag
            arms.go_sync(q(*pose), 0.5)
            arms.hold(1.0)
            pl, pr = sim.palm("left"), sim.palm("right")
            print(f"   {tag:20s} концы рук: {pl[2]:.2f} / {pr[2]:.2f} м над полом, {pl[0]:.2f} м впереди", flush=True)
        low = min(sim.palm("left")[2], sim.palm("right")[2])
        sim.caption = f"R1: hands stop at {low:.2f} m - box top 0.30 m - can't reach"
        print(f"\nИТОГ: ниже {low:.2f} м руки R1 не опускаются; верх коробки — 0,30 м, захватывать её надо на ~0,15 м. "
              f"Не хватает {low - 0.15:.2f} м.", flush=True)
        arms.hold(3.0)
        arms.go_sync(arms.rest, 0.5)
        while arms.weight > 0:
            arms.tick(arms.rest, 0.5, weight_target=0.0)
    finally:
        sim.close()
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
