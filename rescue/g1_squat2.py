"""G1, версия 2: присед «как человек» и захват коробки объятием — в симуляции (sim_g1, free=True, пошагово).
То же, что сделано для R1 (r1_squat2.py), но с G1: руки по 7 суставов, кисти Dex3, наклон талии.

  * широкая стойка, носки врозь (на роботе — шаг в сторону перед приседом); стопы стоят на месте;
  * ноги — обратная кинематика: задаём таз (высота, наклон, сдвиг), суставы ног считаются так, чтобы обе стопы стояли
    ровно на своих местах;
  * равновесие: таз сдвигается, пока центр масс (по модели, с руками) не над серединой стоп; обратная связь по IMU
    (голеностопы), бёдрами — по отставанию наклона таза, медленная поправка центра масс; компенсация веса рук и талии;
  * все движения — min-jerk; руки движутся вместе с приседом;
  * захват — объятие: предплечья и ладони вдоль боков коробки; постоянный дожим плечами внутрь; кисти Dex3 сжимаются.

  venv/Scripts/python rescue/g1_squat2.py --squat-only --view
  venv/Scripts/python rescue/g1_squat2.py --view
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
import mujoco  # noqa: E402

import g1_podcast as p  # noqa: E402
import sim_g1 as G  # noqa: E402

DT = 0.02
N = 29
LEG = [list(range(0, 6)), list(range(6, 12))]
ANKLE = [4, 10]
WAIST = [12, 13, 14]
ARMS = list(range(15, 29))
STANCE = dict(half_width=0.20, toe_out=0.30)
SQUAT = dict(z=0.40, pitch=0.65, waist=0.15)  # таз внизу: 0,40 м, наклон ~37°, талия 0,15 — ладони до ~0,2 м (01.12)
TUNE = dict(kp=0.5, kd=0.1, hip_kp=1.0, hip_ki=2.0, trim_gain=1.5, trim_lim=0.06, com_gain=0.5)
FOOT_PT = np.array([0.035, 0.0, -0.035])            # середина подошвы в системе ankle_roll_link
Z0 = 0.78                                            # таз в широкой стойке


# Стиль приседа: "unitree" — как встроенный присед Unitree (узкая стойка, колени ~2,8, таз ~23°, талия 0,42), но на
# нашем равновесии (без демпфирования); "wide" — широкая стойка, носки врозь, колени наружу (как человек с коробкой)
STYLES = {
    # объятие в узком приседе: одними предплечьями нельзя (колени под руками, 01.12) — предплечья + ладони, пальцы не
    # сжимаются; руки почти прямые, сходятся на боках коробки посередине её высоты (касание при 0,65)
    "unitree": dict(stance=dict(half_width=0.119, toe_out=0.0), squat=dict(z=0.22, pitch=0.40, waist=0.42),
                    hug=dict(open=(-0.70, 0.90, 0.0, 0.4), close=(-0.70, 0.45, 0.0, 0.4), box_x=0.44,
                             carry=(-0.5, 0.40, 0.0, 1.2))),
    "wide": dict(stance=dict(half_width=0.20, toe_out=0.30), squat=dict(z=0.40, pitch=0.65, waist=0.15),
                 hug=dict(open=(-0.80, 0.75, 0.0, 0.8), close=(-0.80, 0.30, 0.0, 0.8), box_x=0.30,
                          carry=(-0.5, 0.40, 0.0, 1.4))),
}


def use_style(name):
    STANCE.update(STYLES[name]["stance"])
    SQUAT.update(STYLES[name]["squat"])
    HUG.update(STYLES[name]["hug"])


def minjerk(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10 - 15 * x + 6 * x * x)


class Body:
    """Кинематика G1 по модели: ноги по обратной кинематике (подошвы на местах), центр масс."""

    def __init__(self, sim):
        self.m, self.d, self.sim = sim.m, mujoco.MjData(sim.m), sim
        self.qadr, self.vadr = sim.qadr, sim.vadr
        self.foot = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")]
        self.pelvis = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.jp, self.jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        rng = np.array([self.m.jnt_range[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in G.BODY_JOINTS])
        self.lo, self.hi = rng[:, 0] + 0.03, rng[:, 1] - 0.03
        hw, to = STANCE["half_width"], STANCE["toe_out"]
        self.foot_pos = [np.array([0.0, hw, 0.0]), np.array([0.0, -hw, 0.0])]
        self.foot_rot = []
        for yaw in (to, -to):
            c, s = math.cos(yaw), math.sin(yaw)
            self.foot_rot.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))

    def set(self, q, px, pz, pitch, roll=0.0):
        d = self.d
        d.qpos[:] = self.m.qpos0
        d.qpos[0:3] = [px, 0.0, pz]
        qr = np.array([math.cos(roll / 2), math.sin(roll / 2), 0, 0])
        qp = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, qp, qr)
        d.qpos[3:7] = quat
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def sole(self, k):
        b = self.foot[k]
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ FOOT_PT

    def legs_ik(self, q, px, pz, pitch, iters=30):
        q = q.copy()
        for _ in range(iters):
            self.set(q, px, pz, pitch)
            worst = 0.0
            for k in (0, 1):
                b = self.foot[k]
                pt = self.sole(k)
                ep = self.foot_pos[k] - pt
                Rc = self.d.xmat[b].reshape(3, 3)
                Re = self.foot_rot[k] @ Rc.T
                er = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
                worst = max(worst, np.abs(ep).max(), np.abs(er).max())
                mujoco.mj_jac(self.m, self.d, self.jp, self.jr, pt, b)
                cols = self.vadr[LEG[k]]
                J = np.vstack([self.jp[:, cols], self.jr[:, cols]])
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([ep, er]))
                q[LEG[k]] = np.clip(q[LEG[k]] + np.clip(dq, -0.2, 0.2), self.lo[LEG[k]], self.hi[LEG[k]])
            if worst < 2e-4:
                break
        return q

    def com_dx(self):
        mid = (self.sole(0) + self.sole(1)) / 2
        return float(self.d.subtree_com[self.pelvis][0] - mid[0])


def wide_stance(sim, body):
    q = sim.full["q"].copy()
    q[1], q[7] = 0.15, -0.15
    q = body.legs_ik(q, 0.0, Z0, 0.0, iters=80)
    body.set(q, 0.0, Z0, 0.0)
    lift = -min(body.sole(0)[2], body.sole(1)[2]) + 0.006            # сферы подошвы радиусом 5 мм
    sim.d.qpos[sim.qadr] = q
    sim.d.qpos[0:3], sim.d.qpos[3:7] = [0.0, 0.0, Z0 + lift], [1, 0, 0, 0]
    sim.d.qvel[:] = 0
    mujoco.mj_forward(sim.m, sim.d)
    sim.low = (q.copy(), G.LOW_KP.copy(), G.LOW_KD.copy())
    sim._update_full()
    return q


class Controller:
    def __init__(self, sim, body, q0, **tune):
        self.sim, self.b = sim, body
        self.tune = dict(TUNE)
        self.tune.update(tune)
        self.q = q0.copy()
        self.arm_from = self.arm_to = q0[ARMS].copy()
        self.s_from, self.s_to, self.t_move, self.dur = 0.0, 0.0, 0.0, 1.0
        self.arm_t, self.arm_dur = 0.0, 1.0
        self.s, self.px = 0.0, 0.0
        self.trim, self.hip_int, self.com_target = 0.0, 0.0, 0.0
        self.press = None
        self.arm_path = None          # (покой, раскрыто): руки раскрываются В ТАКТ с приседом (к 2/3 глубины)
        self.level = None             # наклон корпуса в момент захвата: при подъёме плечи доворачивают руки на столько,
                                      # на сколько выпрямился корпус — коробка не опрокидывается (01.12)
        self.bias = np.zeros(sim.m.nv)
        self.t0 = sim.sim_t
        self.log = []

    def squat_to(self, s, dur):
        self.s_from, self.s_to, self.t_move, self.dur = self.s, s, self.sim.sim_t, dur

    def arms_to(self, q_arms, dur):
        self.arm_from, self.arm_to = self.arm_cmd().copy(), np.array(q_arms, float)
        self.arm_t, self.arm_dur = self.sim.sim_t, dur

    def arm_cmd(self):
        if self.arm_path is not None:
            a, b = self.arm_path
            return a + minjerk(min(1.0, self.s / 0.66)) * (b - a)
        k = minjerk((self.sim.sim_t - self.arm_t) / self.arm_dur)
        return self.arm_from + k * (self.arm_to - self.arm_from)

    def moving(self):
        t = self.sim.sim_t
        return t - self.t_move < self.dur or t - self.arm_t < self.arm_dur

    def pelvis(self, s):
        return Z0 + s * (SQUAT["z"] - Z0), s * SQUAT["pitch"], s * SQUAT["waist"]

    def step(self):
        tn, f, b = self.tune, self.sim.full, self.b
        self.s = self.s_from + minjerk((self.sim.sim_t - self.t_move) / self.dur) * (self.s_to - self.s_from)
        pz, pitch, waist = self.pelvis(self.s)
        q = self.q.copy()
        q[ARMS] = self.arm_cmd()
        if self.press is not None:            # держать коробку усилием: плечи внутрь на press от фактического положения
            for j, sign in ((p.LEFT_ARM[1], 1), (p.RIGHT_ARM[1], -1)):
                q[j] = f["q"][j] - sign * self.press
        q[WAIST] = [0.0, 0.0, waist]
        if self.level is not None:
            q[[p.LEFT_ARM[0], p.RIGHT_ARM[0]]] -= self.level - (pitch + waist)
        b.set(f["q"], 0.0, 0.7, f["rpy"][1], roll=f["rpy"][0])
        err = b.com_dx() - self.com_target
        self.trim = float(np.clip(self.trim - tn["trim_gain"] * err * DT, -tn["trim_lim"], tn["trim_lim"]))
        for _ in range(3):
            q = b.legs_ik(q, self.px, pz, pitch, iters=6)
            self.px -= tn["com_gain"] * 2 * (b.com_dx() - (self.com_target + self.trim))
        self.q = q.copy()
        ramp = min(1.0, (self.sim.sim_t - self.t0) / 1.5)
        lag = f["rpy"][1] - pitch
        q[ANKLE] += ramp * float(np.clip(tn["kp"] * lag + tn["kd"] * f["gyro"][1], -0.35, 0.35))
        self.hip_int = float(np.clip(self.hip_int + tn["hip_ki"] * lag * DT, -0.3, 0.3))
        q[[0, 6]] += ramp * float(np.clip(tn["hip_kp"] * lag + self.hip_int, -0.4, 0.4))
        b.set(q, self.px, pz, pitch)
        mujoco.mj_rne(b.m, b.d, 0, self.bias)
        up = WAIST + ARMS
        q[up] += ramp * np.clip(self.bias[b.vadr[up]] / G.LOW_KP[up], -0.3, 0.3)
        self.sim.send_low(q, G.LOW_KP, G.LOW_KD)
        com, ph, _ = self.sim.com_over_feet()
        tau = np.abs(f["tau"])
        self.log.append((self.sim.sim_t, self.s, float(com[0]), ph, float(tau[[4, 10]].max()), float(tau[[3, 9]].max())))


class Fell(Exception):
    pass


def arm7(pt, rl, yw, el, wr=None):
    """Обе руки: плечо вперёд, в сторону, поворот, локоть; запястье (roll) = −(в сторону), если не задано —
    ладонь Dex3 смотрит внутрь, на стенку коробки (так подобрано 29.11)."""
    left = np.array([pt, rl, yw, el, -rl if wr is None else wr, 0.0, 0.0])
    return np.concatenate([left, left * p.MIRROR])


HUG = dict(open=(-0.80, 0.75, 0.0, 0.8), close=(-0.80, 0.30, 0.0, 0.8), s=1.0, box_x=0.30, press=0.18,   # 01.12: касание при 0,5
           carry=(-0.5, 0.40, 0.0, 1.4), mass=0.5, fr=0.8, dx=0.0, dy=0.0, fingers=False)
# carry: после подъёма подтянуть коробку к поясу (наклон 7–10°); пальцы Dex3 не сжимать — перекашивают коробку (01.12)


def scenario(view=False, video=None, squat_only=False, hug=None, verbose=True, settle=1.0):
    h = dict(HUG)
    h.update(hug or {})
    sim = G.G1Sim(box_x=5.0, free=True, threaded=False, view=view, video=video, box_mass=h["mass"],
                  box_friction=h["fr"])
    sim.follow, sim.follow_az = True, 75.0
    sim.cam = None
    # сломанный палец: dead = ["left", "middle"] (пальцы Dex3: thumb — суставы 0–2, middle — 3–4, index — 5–6)
    fingers_idx = {"thumb": [0, 1, 2], "middle": [3, 4], "index": [5, 6]}
    if h.get("dead"):
        side, finger = h["dead"]
        sim.dead_joints = {(side, i) for i in fingers_idx[finger]}
    # кисть не раскрывается: весь захват держится одна поза (по умолчанию — как у Unitree в стойке, нули)
    for s_ in ("left", "right"):
        sim.send_hand(s_, np.array(h.get("hand_pose", [0.0] * 7), float))
    body = Body(sim)
    q0 = wide_stance(sim, body)
    ctl = Controller(sim, body, q0)
    st = {"com_min": 1.0, "com_max": -1.0, "phase": "стойка", "ankle": 0.0, "knee": 0.0}

    def adv(t):
        for _ in range(max(1, int(round(t / DT)))):
            ctl.step()
            sim.advance(DT)
            c = sim.com_over_feet()[0][0]
            st["com_min"], st["com_max"] = min(st["com_min"], c), max(st["com_max"], c)
            st["ankle"], st["knee"] = max(st["ankle"], ctl.log[-1][4]), max(st["knee"], ctl.log[-1][5])
            r = sim.full["rpy"]
            if abs(r[0]) > math.radians(25) or abs(r[1]) > math.radians(95) or sim.com_over_feet()[1] < 0.12:
                raise Fell(st["phase"])

    def wait_moves(extra=0.3):
        while ctl.moving():
            adv(DT)
        adv(extra)

    def say(msg):
        sim.caption = msg
        if verbose:
            c, ph, _ = sim.com_over_feet()
            print(f"   {sim.sim_t:5.1f} с  {msg:36s} центр масс {c[0] * 100:+.1f} см, таз {ph:.2f} м", flush=True)

    res = {"ok": False}
    try:
        adv(2.0)
        say("G1: standing, own balance")
        if squat_only:
            st["phase"] = "присед"
            sim.caption = "G1: squat like a human"
            ctl.squat_to(1.0, 4.0)
            wait_moves(1.0)
            say("G1: squatted")
            ctl.squat_to(0.0, 4.0)
            wait_moves(1.0)
            say("G1: stood up")
            res["ok"] = True
            return res
        sim.place_box(sim.anchor[0] + h["box_x"] + h["dx"], h["dy"], 0.151)
        st["phase"] = "присед"
        sim.caption = "G1: arms open, squat"
        ctl.arm_path = (ctl.arm_cmd().copy(), arm7(*h["open"]))   # руки — в такт с приседом (так считался путь)
        ctl.squat_to(h["s"], 4.5)
        wait_moves(settle)
        ctl.arm_from = ctl.arm_to = ctl.arm_cmd().copy()
        ctl.arm_t, ctl.arm_path = sim.sim_t, None
        say("G1: squatted, arms around the box")
        st["phase"] = "объятие"
        sim.caption = "G1: hug"
        ctl.arms_to(arm7(*h["close"]), 2.5)
        if h["fingers"]:                                   # кисти Dex3 — сжать (мягко: пальцы поддаются)
            for side in ("left", "right"):
                sim.send_hand(side, np.array([0.0, 0.6, 0.9, -1.0, -1.0, -1.0, -1.0]) * (1 if side == "left" else 1))
        if h.get("thumbs"):                                # прижать коробку только БОЛЬШИМИ пальцами; средний и
            k1, k2 = h["thumbs"]                           # указательный не трогаем (у робота один из них не работает)
            sim.send_hand("left", np.array([0.0, k1, k2, 0.0, 0.0, 0.0, 0.0]))
            sim.send_hand("right", np.array([0.0, -k1, -k2, 0.0, 0.0, 0.0, 0.0]))   # правый большой палец — зеркально
        wait_moves(0.6)
        if h.get("press"):
            ctl.press = h["press"]
        if h.get("level", False):           # 01.12: доворот плечами поднимает коробку вверх (до 1,25 м) — по умолчанию выключен
            _, th, w = ctl.pelvis(ctl.s)
            ctl.level = th + w
        say("G1: hug")
        st["phase"] = "подъём"
        sim.caption = "G1: standing up with the box"
        ctl.squat_to(0.0, 4.5)
        if h.get("carry"):
            adv(1.5)
            ctl.arms_to(arm7(*h["carry"]), 3.0)
        wait_moves(1.5)
        bz = float(sim.box_pos()[2])
        w, x, y, z = sim.d.xquat[sim.box_body]
        tilt = math.degrees(math.acos(min(1.0, abs(1 - 2 * (x * x + y * y)))))
        res.update(ok=True, box_z=round(bz, 3), got=bz > 0.35, box_tilt=round(tilt, 1),
                   box_x=round(float(sim.box_pos()[0] - sim.anchor[0]), 3))
        say("G1: stood up" + (f" with the box ({bz:.2f} m)" if bz > 0.35 else ", box NOT lifted"))
        adv(1.0)
    except Fell as e:
        res["why"] = f"упал: {e}"
        say(f"G1: FELL ({e})")
        try:
            adv(1.5)
        except Fell:
            pass
    finally:
        res["com"] = (round(st["com_min"] * 100, 1), round(st["com_max"] * 100, 1))
        res["tau_max"] = {"голеностоп": round(st["ankle"]), "колено": round(st["knee"])}
        res["t"] = round(sim.sim_t, 1)
        sim.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--squat-only", action="store_true")
    ap.add_argument("--hug", default="{}")
    ap.add_argument("--style", choices=sorted(STYLES), default="unitree")
    args = ap.parse_args()
    use_style(args.style)
    video = os.path.join(G.VIDEO_DIR, "g1_hug_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    r = scenario(args.view, video, args.squat_only, json.loads(args.hug))
    print(json.dumps(r, ensure_ascii=False))
    os._exit(0)


if __name__ == "__main__":
    main()
