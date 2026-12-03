"""Замер низкой стойки Unitree (LowStand = SetStandHeight(0)): насколько робот сгибает колени, оставаясь на своём
контроллере равновесия (без демпфирования), и куда при этом достанут ладони.

Руками и талией программа НЕ двигает: по фактическим углам ног и наклону таза (IMU) модель G1 (MuJoCo) считает,
как низко опустились бы ладони при наклоне талии до 0,52 рад (предел) и лучшей позе рук впереди колен.

  1 — LowStand, 4 с наблюдения: колени, высота таза, наклон
  2 — расчёт: ниже всего ладони (см над полом), сколько не хватает до коробки
  3 — HighStand (обычная высота)
Запуск: ssh -t g1-wifi "~/g1/run.sh rescue/lowstand_probe.py"
Перед запуском: робот стоит в 802, человек со страховкой и пультом рядом.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import g1_podcast as p  # noqa: E402

STANDING = (500, 501, 801, 802)
CONFIG = os.path.join(HERE, "config.json")


def reach(kin, q_meas, pitch, roll, rest):
    """Ниже всего ладони (м над полом) и где, при наклоне талии до предела, ноги — как сейчас."""
    import mujoco
    import own_squat as o
    wl = mujoco.mj_name2id(kin.m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    best = None
    for waist in (0.30, 0.45, 0.52):
        for pt in np.arange(-1.4, 0.41, 0.1):
            for el in np.arange(-0.4, 1.61, 0.1):
                for rl in (0.25, 0.45):
                    q = q_meas.copy()
                    q[p.WAIST] = [0.0, 0.0, waist]
                    q[15:29] = o.arm_pose(rest, pt, rl, el, -rl)
                    d = kin.fk(q, pitch, roll)
                    xs = [d.geom_xpos[g][0] for g in kin.soles]
                    zs = [d.geom_xpos[g][2] for g in kin.soles]
                    pl = d.xpos[wl] + d.xmat[wl].reshape(3, 3) @ np.array([0.09, 0, 0])
                    pl = pl - np.array([(min(xs) + max(xs)) / 2, 0.0, min(zs)])
                    if pl[0] < 0.25:                        # ладони впереди носков/колен — иначе коробку не обхватить
                        continue
                    if best is None or pl[2] < best[0][2]:
                        best = (pl, waist, pt, el, rl, kin.com_dx(d))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.164")
    ap.add_argument("--fsm", type=int, default=0, help="перед командой перейти в этот режим (801 — ходьба)")
    ap.add_argument("--height", type=float, default=0.0, help="высота стойки (0 — самая низкая, как LowStand)")
    ap.add_argument("--target", type=float, default=0.42, help="до какой высоты нужно опустить ладони, м")
    args = ap.parse_args()
    import mujoco
    import sim_g1
    import own_squat as o
    from real_low import MODEL
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    from unitree_sdk2py.g1.loco.g1_loco_api import ROBOT_API_ID_LOCO_GET_STAND_HEIGHT
    m = mujoco.MjModel.from_xml_path(MODEL)
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    kin = o.Kin(m, np.array([m.jnt_qposadr[jid(n)] for n in sim_g1.BODY_JOINTS]))
    p.init_dds(args.ip)
    loco = LocoClient()
    loco.SetTimeout(3.0)
    loco.Init()
    body = p.RobotBody(args.ip)
    time.sleep(1.0)
    if body.full is None:
        sys.exit("Робот не присылает состояние.")

    def stand_height():
        try:
            code, data = loco._Call(ROBOT_API_ID_LOCO_GET_STAND_HEIGHT, "{}")
            return json.loads(data).get("data") if code == 0 and data else None
        except Exception:                                    # noqa: BLE001
            return None

    def pelvis_z(s):
        d = kin.fk(s["q"], s["rpy"][1], s["rpy"][0])
        return d.xpos[kin.pelvis][2] - min(d.geom_xpos[g][2] for g in kin.soles)

    def line(tag):
        s = body.full
        print(f"   {tag:12s} колени {s['q'][3]:.2f}/{s['q'][9]:.2f} рад | таз {pelvis_z(s):.3f} м | наклон вперёд "
              f"{math.degrees(s['rpy'][1]):+.1f}° вбок {math.degrees(s['rpy'][0]):+.1f}° | высота стойки {stand_height()}",
              flush=True)

    fsm = loco.GetFsmId()[1]
    print("Режим:", p.FSM_NAMES.get(fsm, fsm))
    if fsm not in STANDING:
        sys.exit("Робот должен стоять в режиме ходьбы.")
    line("обычная")
    s0 = body.full
    z0 = pelvis_z(s0)
    rest = s0["q"][15:29].copy()
    b0 = reach(kin, s0["q"], s0["rpy"][1], s0["rpy"][0], rest)
    result = {}
    try:
        if not p.confirm("\nШаг 1: низкая стойка (LowStand) — робот согнёт колени, равновесие держит Unitree. "
                         "Страховка и пульт рядом? Напечатайте YES:"):
            return
        if args.fsm:                                        # 30.11: в 802 LowStand ничего не сделал — пробуем другой режим
            print(f"   режим {args.fsm}: ответ {loco.SetFsmId(args.fsm)}", flush=True)
            time.sleep(2.0)
            print("   режим сейчас:", p.FSM_NAMES.get(loco.GetFsmId()[1], loco.GetFsmId()[1]), flush=True)
        code = loco.SetStandHeight(args.height)
        print(f"   команда высоты стойки {args.height}: ответ робота {code} (0 — принята)", flush=True)
        t0 = time.time()
        while time.time() - t0 < 4.0:
            time.sleep(0.5)
            line(f"+{time.time() - t0:.1f} с")
        s = body.full
        z = pelvis_z(s)
        b = reach(kin, s["q"], s["rpy"][1], s["rpy"][0], rest)
        print(f"\nИТОГ: таз опустился на {(z0 - z) * 100:.1f} см (с {z0:.3f} до {z:.3f} м), колени "
              f"{s0['q'][3]:.2f} → {s['q'][3]:.2f} рад.")
        for tag, bb in (("обычная стойка", b0), ("низкая стойка ", b)):
            pl, waist, pt, el, rl, com = bb
            print(f"   {tag}: ниже всего ладони на {pl[2] * 100:.0f} см над полом, {pl[0] * 100:.0f} см впереди "
                  f"(талия {waist:.2f}, плечо {pt:+.1f}, локоть {el:.1f}; центр масс {com * 100:+.1f} см)")
        need = args.target
        print(f"   до цели (ладони на {need * 100:.0f} см) не хватает {(b[0][2] - need) * 100:.0f} см."
              if b[0][2] > need else "   ДОСТАЁТ до цели!")
        result = {"lowstand_pelvis_drop_cm": round((z0 - z) * 100, 1), "lowstand_knee_rad": round(float(s["q"][3]), 2),
                  "lowstand_palm_min_cm": round(float(b[0][2]) * 100, 1), "stand_palm_min_cm": round(float(b0[0][2]) * 100, 1)}
    except KeyboardInterrupt:
        print("\nОстановлено.")
    finally:
        try:
            if p.confirm("\nШаг 3: вернуть обычную высоту (HighStand). Напечатайте YES:"):
                loco.HighStand()
                time.sleep(3)
                line("обычная")
        except (EOFError, OSError):
            loco.HighStand()
        if result:
            with open(CONFIG, encoding="utf-8") as f:
                c = json.load(f)
            c.update(result)
            with open(CONFIG, "w", encoding="utf-8") as f:
                json.dump(c, f, ensure_ascii=False, indent=2)
            print("Записано в config.json:", result)
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
