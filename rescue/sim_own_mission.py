"""Показ в симуляции (02.12): вся миссия по нашему коду — найти коробку на полу камерой, подойти (ходит Unitree),
выключить Unitree и взять коробку СВОИМ приседом (own_mission.grab), вернуть ходьбу Unitree с коробкой в руках
(руки держит arm_sdk), найти «судью» (зелёная колонна вместо человека), подойти и отдать коробку.

ВАЖНО: возврат Unitree в симуляции идеальный (sim_g1.set_free) — на роботе там режим 0 и Damp, см. own_robot.hand_back.

  python rescue/sim_own_mission.py            → sim_output/videos/own_mission_*.mp4
"""
import json
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import fetch as F  # noqa: E402
import g1_podcast as p  # noqa: E402
import own_mission as OM  # noqa: E402
import own_robot as R  # noqa: E402
import own_squat as o  # noqa: E402
import sim_g1  # noqa: E402

BOX = (1.6, 0.9, 0.0, 0.30)          # x, y, подставка (0 — пол), поворот
JUDGE = (-1.2, 1.4, 1.6)             # «судья»: зелёная колонна (x, y, высота)
PRE = 0.25                           # остановиться дальше на столько, последний шаг вслепую


def main():
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    video = os.path.join(sim_g1.VIDEO_DIR, "own_mission_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    bx, by, bh, byaw = BOX
    sim = sim_g1.G1Sim(box_x=bx, box_y=by, box_z=bh + 0.15, box_yaw=byaw, drop=JUDGE, camera=True, video=video)
    sim.cam_fovy = sim_g1.CAM_FOVY
    fetch = F.Fetch(sim, sim.loco, cfg, sim)

    # «тело» для нашей части (как RealLowBody): шаг регулятора в своём потоке, приёмник «жив»
    runner = {"fn": None}

    def loop():
        while True:
            fn = runner["fn"]
            if fn is not None:
                fn()
            time.sleep(0.02)
    threading.Thread(target=loop, daemon=True).start()
    sim.set_step = lambda fn: runner.update(fn=fn)
    sim.stopped = None
    sim.arm = sim.disarm = lambda: None
    sim._proc = type("P", (), {"is_alive": lambda self: True})()

    def tick():
        while True:
            sim.state_t = time.time()
            time.sleep(0.01)
    threading.Thread(target=tick, daemon=True).start()

    class SW:
        def remember(self):
            pass

        def release(self):
            sim.set_free(True)                       # Unitree выключен — дальше наш регулятор
            return True

    args = type("A", (), {"steps": False, "dry": False, "here": False, "give_here": False})()
    m = OM.OwnMission(args, cfg)
    m.R, m.o, m.p, m.body, m.sw = R, o, p, sim, SW()
    t0 = time.time()
    ok = False
    try:
        time.sleep(0.5)
        box = fetch.step("поиск коробки", lambda: fetch.search("box"))
        print("   вижу:", box)
        fetch.step("подход к коробке", lambda: fetch.approach("box", 1.2, aligned=False))
        # где окажутся ладони в нашем приседе → куда поставить центр коробки
        ctl0 = o.Controller(sim, threaded=False)
        rest = ctl0.arm_cmd.copy()
        pre = o.arm_pose(rest, *o.ARMS_FIRST)
        kin = o.Kin(sim.m, sim.qadr)
        land = None
        for s in np.arange(0.0, 1.001, 0.02):
            pr = ctl0.params(s)
            q = ctl0.q.copy()
            q[o.ARM] = pre
            q[p.WAIST] = [0.0, 0.0, o.ARMS_FIRST_WAIST]
            q, th = kin.balanced(q, pr["knee"], pr["pitch"], o.ARMS_FIRST_COM)
            pl = o.palm(kin, q, th)
            if pl[2] <= o.GRAB_Z:
                m.s_stop, land = s, pl
                break
        grab_x = land[0] - 0.01
        print(f"   захват: центр коробки в {grab_x:.2f} м, присед {m.s_stop:.2f}", flush=True)
        fetch.step("точно напротив коробки", lambda: fetch.approach("box", grab_x + PRE))
        fetch.step("последний шаг", lambda: fetch.walk(PRE))
        time.sleep(1.0)

        fetch.caption("своим приседом: руки вперёд → присед → сжать → встать")
        got = fetch.step("захват (своё равновесие)", m.grab)
        print(f"   коробка на высоте {sim.box_pos()[2]:.2f} м", flush=True)
        if not got or sim.box_pos()[2] < 0.3:
            raise RuntimeError("коробку не взял")

        fetch.caption("вернуть ходьбу Unitree — руки держат коробку (arm_sdk) и пальцы")
        q = sim.full["q"].copy()
        q[o.ARM] = m.ctl.arm_cmd
        sim.send_arm(q, 1.0)
        runner["fn"] = None
        sim.set_free(False)
        time.sleep(1.5)
        print(f"   коробка после возврата ходьбы: {sim.box_pos()[2]:.2f} м", flush=True)

        fetch.step("поиск судьи", lambda: fetch.search("drop"))
        fetch.step("подход к судье", lambda: fetch.approach("drop", 0.75))
        fetch.caption("передать коробку: разжать пальцы и руки")
        m.thumbs(False)
        time.sleep(0.4)
        q2 = sim.full["q"].copy()
        q2[o.ARM] = sim.cmd[o.ARM]
        q2[p.LEFT_ARM[1]] += 0.30
        q2[p.RIGHT_ARM[1]] -= 0.30
        sim.send_arm(q2, 1.0)
        time.sleep(1.5)
        sim.send_arm(q2, 0.0)
        time.sleep(2.0)
        ok = True
    except RuntimeError as e:
        print("\nПРЕРВАНО:", e)
        fetch.caption("прервано: " + str(e))
        time.sleep(1.0)
    finally:
        sim.loco.StopMove()
        bp = sim.box_pos()
        dist = math.hypot(bp[0] - JUDGE[0], bp[1] - JUDGE[1])
        print(f"\n[физика] коробка: ({bp[0]:.2f}, {bp[1]:.2f}), высота {bp[2]:.2f} м, до судьи {dist:.2f} м; "
              f"всего {time.time() - t0:.0f} с" + (" — ОТДАНА СУДЬЕ" if ok and dist < 1.0 else ""))
        print("Видео:", video)
        sim.close()
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
