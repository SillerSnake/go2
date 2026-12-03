"""R1, версия 2: присед «как человек» и захват коробки объятием — в симуляции (sim_r1, free=True, пошагово).

  * широкая стойка, носки врозь (на роботе это шаг в сторону перед приседом); стопы стоят на месте;
  * ноги — обратная кинематика: задаём таз (высота, наклон, сдвиг вперёд), суставы ног считаются так, чтобы обе стопы
    стояли ровно на своих местах (6 суставов ноги ↔ 6 условий стопы);
  * равновесие: таз сдвигается вперёд/назад, пока центр масс (по модели, с руками) не над серединой стоп; плюс
    обратная связь по IMU (голеностопы), бёдрами — по отставанию наклона таза, медленная поправка центра масс;
  * все движения — по кривой с плавным разгоном и торможением (min-jerk), руки движутся согласованно с приседом;
  * захват — объятие: предплечья вдоль боков коробки, кончики рук заходят за её дальние углы; сжатие плечами внутрь.

  venv/Scripts/python rescue/r1_squat2.py --squat-only --view
  venv/Scripts/python rescue/r1_squat2.py --view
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
import mujoco  # noqa: E402

import sim_r1 as R  # noqa: E402

DT = 0.02
LEG = [list(range(0, 6)), list(range(6, 12))]
ANKLE = [4, 10]
STANCE = dict(half_width=0.20, toe_out=0.30)        # стопы: ±0,20 м от середины, носки наружу на 0,30 рад (~17°)
SQUAT = dict(z=0.37, pitch=0.75)   # таз внизу: 0,37 м, наклон 43° — руки достают до ~0,2 м (01.12; при 0,42 м — лишь 0,29)
TUNE = dict(kp=0.5, kd=0.1, hip_kp=1.0, hip_ki=2.0, trim_gain=1.5, trim_lim=0.06, com_gain=0.5)


def minjerk(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10 - 15 * x + 6 * x * x)


class Body:
    """Кинематика R1 по модели: ноги по обратной кинематике, центр масс."""

    def __init__(self, sim):
        self.m, self.d, self.sim = sim.m, mujoco.MjData(sim.m), sim
        self.qadr, self.vadr = sim.qadr, sim.vadr
        self.feet = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, s) for s in ("left_foot", "right_foot")]
        self.pelvis = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.jp, self.jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        rng = np.array([self.m.jnt_range[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n + '_joint')] for n in R.JOINTS])
        self.lo, self.hi = rng[:, 0] + 0.03, rng[:, 1] - 0.03
        hw, to = STANCE["half_width"], STANCE["toe_out"]
        self.foot_pos = [np.array([0.0, hw, 0.0]), np.array([0.0, -hw, 0.0])]
        self.foot_rot = []
        for yaw in (to, -to):
            c, s = math.cos(yaw), math.sin(yaw)
            self.foot_rot.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))

    def set(self, q, px, pz, pitch, py=0.0, roll=0.0):
        d = self.d
        d.qpos[:] = self.m.qpos0
        d.qpos[0:3] = [px, py, pz]
        qr = np.array([math.cos(roll / 2), math.sin(roll / 2), 0, 0])
        qp = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, qp, qr)
        d.qpos[3:7] = quat
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)                    # нужно для якобианов (cdof) и центра масс

    def legs_ik(self, q, px, pz, pitch, iters=30):
        """Суставы ног, при которых стопы стоят на своих местах (q — начальное приближение, руки/талия не трогаем)."""
        q = q.copy()
        for _ in range(iters):
            self.set(q, px, pz, pitch)
            worst = 0.0
            for k in (0, 1):
                site = self.feet[k]
                ep = self.foot_pos[k] - self.d.site_xpos[site]
                Rc = self.d.site_xmat[site].reshape(3, 3)
                Re = self.foot_rot[k] @ Rc.T
                er = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
                worst = max(worst, np.abs(ep).max(), np.abs(er).max())
                mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, site)
                cols = self.vadr[LEG[k]]
                J = np.vstack([self.jp[:, cols], self.jr[:, cols]])
                e = np.concatenate([ep, er])
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
                q[LEG[k]] = np.clip(q[LEG[k]] + np.clip(dq, -0.2, 0.2), self.lo[LEG[k]], self.hi[LEG[k]])
            if worst < 2e-4:
                break
        return q

    def com_dx(self):
        """Центр масс робота минус середина стоп, по оси вперёд (м)."""
        mujoco.mj_comPos(self.m, self.d)
        mid = (self.d.site_xpos[self.feet[0]] + self.d.site_xpos[self.feet[1]]) / 2
        return float(self.d.subtree_com[self.pelvis][0] - mid[0])


def wide_stance(sim, body):
    """Поставить робота в широкую стойку (стопы на местах STANCE) — начальное состояние симуляции."""
    q = R.STAND.copy()
    q[1], q[7] = 0.15, -0.15
    q = body.legs_ik(q, 0.0, 0.72, 0.0, iters=80)
    sim.d.qpos[sim.qadr] = q
    sim.d.qpos[0:3], sim.d.qpos[3:7] = [0.0, 0.0, 0.72 + 0.003], [1, 0, 0, 0]
    sim.d.qvel[:] = 0
    mujoco.mj_forward(sim.m, sim.d)
    sim.low = (q.copy(), R.LOW_KP.copy(), R.LOW_KD.copy())
    sim._update_full()
    return q


class Controller:
    def __init__(self, sim, body, q0, **tune):
        self.sim, self.b = sim, body
        self.tune = dict(TUNE)
        self.tune.update(tune)
        self.q = q0.copy()
        self.z0 = 0.72
        self.arm_from = self.arm_to = q0[R.ARMS].copy()
        self.s_from, self.s_to, self.t_move, self.dur = 0.0, 0.0, 0.0, 1.0
        self.arm_t, self.arm_dur = 0.0, 1.0
        self.s = 0.0
        self.px = 0.0
        self.trim, self.hip_int, self.com_target = 0.0, 0.0, 0.0
        self.press = None                  # дожим объятия: плечи внутрь на press от фактического положения
        self.bias = np.zeros(sim.m.nv)
        self.t0 = sim.sim_t
        self.log = []

    # --- команды (плавные) ---
    def squat_to(self, s, dur):
        self.s_from, self.s_to, self.t_move, self.dur = self.s, s, self.sim.sim_t, dur

    def arms_to(self, q_arms, dur):
        self.arm_from, self.arm_to = self.arm_cmd().copy(), np.array(q_arms, float)
        self.arm_t, self.arm_dur = self.sim.sim_t, dur

    def arm_cmd(self):
        k = minjerk((self.sim.sim_t - self.arm_t) / self.arm_dur)
        return self.arm_from + k * (self.arm_to - self.arm_from)

    def moving(self):
        t = self.sim.sim_t
        return t - self.t_move < self.dur or t - self.arm_t < self.arm_dur

    def pelvis(self, s):
        return self.z0 + s * (SQUAT["z"] - self.z0), s * SQUAT["pitch"]

    # --- шаг 50 Гц ---
    def step(self):
        tn, f, b = self.tune, self.sim.full, self.b
        self.s = self.s_from + minjerk((self.sim.sim_t - self.t_move) / self.dur) * (self.s_to - self.s_from)
        pz, pitch = self.pelvis(self.s)
        q = self.q.copy()
        q[R.ARMS] = self.arm_cmd()
        if self.press is not None:          # держать коробку усилием, а не позой: при смене позы рук хват не слабеет
            for j, sign in ((R.LEFT_ARM[1], 1), (R.RIGHT_ARM[1], -1)):
                q[j] = f["q"][j] - sign * self.press
        q[R.WAIST] = 0.0
        # фактический центр масс (углы + IMU) → медленная поправка цели
        b.set(f["q"], 0.0, 0.7, f["rpy"][1], roll=f["rpy"][0])
        meas = self._com_meas(f)
        err = meas - self.com_target
        self.trim = float(np.clip(self.trim - tn["trim_gain"] * err * DT, -tn["trim_lim"], tn["trim_lim"]))
        # план: ноги по ИК, таз сдвигается, пока центр масс по модели не на цели
        for _ in range(3):
            q = b.legs_ik(q, self.px, pz, pitch, iters=6)
            dx = b.com_dx() - (self.com_target + self.trim)
            self.px -= tn["com_gain"] * dx * 2
        self.q = q.copy()
        # обратная связь: голеностопы по наклону корпуса, бёдра по отставанию наклона таза
        ramp = min(1.0, (self.sim.sim_t - self.t0) / 1.5)
        lag = f["rpy"][1] - pitch
        q[ANKLE] += ramp * float(np.clip(tn["kp"] * lag + tn["kd"] * f["gyro"][1], -0.35, 0.35))
        self.hip_int = float(np.clip(self.hip_int + tn["hip_ki"] * lag * DT, -0.3, 0.3))
        q[[0, 6]] += ramp * float(np.clip(tn["hip_kp"] * lag + self.hip_int, -0.4, 0.4))
        # компенсация веса рук и талии
        b.set(q, self.px, pz, pitch)
        mujoco.mj_rne(b.m, b.d, 0, self.bias)
        up = R.WAIST + R.ARMS
        q[up] += ramp * np.clip(self.bias[b.vadr[up]] / R.LOW_KP[up], -0.3, 0.3)
        self.sim.send_low(q, R.LOW_KP, R.LOW_KD)
        com, ph, _ = self.sim.com_over_feet()
        self.log.append((self.sim.sim_t, self.s, float(com[0]), ph, pitch, float(f["rpy"][1])))

    def _com_meas(self, f):
        """Центр масс по фактическим углам и наклону: стопы считаем стоящими на полу — сдвиг относительно них."""
        b = self.b
        b.set(f["q"], 0.0, 0.7, f["rpy"][1], roll=f["rpy"][0])
        return b.com_dx()


class Fell(Exception):
    pass


def arm5(pt, rl, yw, el, wr=0.0):
    left = np.array([pt, rl, yw, el, wr])
    return np.concatenate([left, left * R.MIRROR])


# Объятие: (плечо вперёд, в сторону, поворот плеча, локоть) — раскрыто и сжато; глубина; коробка — подбираются
HUG = dict(open=(-1.30, 0.75, -0.6, 0.9), close=(-1.30, 0.30, -0.6, 0.9), s=1.0, box_x=0.30, press=0.18,
           carry=(-0.7, 0.42, -0.6, 1.8), mass=0.5, fr=0.8, dx=0.0, dy=0.0)
# carry: после подъёма — коробка у пояса, локти согнуты, постоянный дожим (01.12: выше — наклон до 35° и дальше от тела)   # по модели 01.12: касание предплечьями при 0,60


def scenario(view=False, video=None, squat_only=False, hug=None, verbose=True, settle=1.0):
    h = dict(HUG)
    h.update(hug or {})
    sim = R.R1Sim(box_x=5.0, free=True, threaded=False, view=view, video=video, box_mass=h["mass"], box_friction=h["fr"])
    sim.follow_az = 75.0
    body = Body(sim)
    q0 = wide_stance(sim, body)
    ctl = Controller(sim, body, q0)
    st = {"com_min": 1.0, "com_max": -1.0, "phase": "стойка"}

    def adv(t):
        for _ in range(max(1, int(round(t / DT)))):
            ctl.step()
            sim.advance(DT)
            c = sim.com_over_feet()[0][0]
            st["com_min"], st["com_max"] = min(st["com_min"], c), max(st["com_max"], c)
            r = sim.full["rpy"]
            if abs(r[0]) > math.radians(25) or abs(r[1]) > math.radians(95) or sim.com_over_feet()[1] < 0.22:
                raise Fell(st["phase"])

    def wait_moves(extra=0.3):
        while ctl.moving():
            adv(DT)
        adv(extra)

    def say(msg):
        sim.caption = msg
        if verbose:
            c, ph, _ = sim.com_over_feet()
            print(f"   {sim.sim_t:5.1f} с  {msg:34s} центр масс {c[0] * 100:+.1f} см, таз {ph:.2f} м", flush=True)

    res = {"ok": False}
    try:
        adv(2.0)
        say("R1: wide stance, own balance")
        if squat_only:
            st["phase"] = "присед"
            ctl.squat_to(1.0, 4.0)
            wait_moves(1.0)
            say("R1: squat like a human")
            ctl.squat_to(0.0, 4.0)
            wait_moves(1.0)
            say("R1: stood up")
            res["ok"] = True
            return res
        sim.place_box(sim.anchor[0] + h["box_x"] + h["dx"], h["dy"], 0.151)
        # руки раскрываются вперёд-в стороны и одновременно — присед (плавно, вместе)
        st["phase"] = "присед"
        ctl.arms_to(arm5(*h["open"]), 3.0)
        ctl.squat_to(h["s"], 4.5)
        wait_moves(settle)
        say("R1: squatted, arms around the box")
        sim.caption = "R1: hug"
        st["phase"] = "объятие"
        ctl.arms_to(arm5(*h["close"]), 2.5)                # сжать: плечи внутрь — руки обнимают коробку
        wait_moves(0.6)
        if h.get("press"):
            ctl.press = h["press"]
        say("R1: hug")
        sim.caption = "R1: standing up with the box"
        st["phase"] = "подъём"
        ctl.squat_to(0.0, 4.5)
        if h.get("carry"):                                 # по пути вверх — прижать коробку к груди (объятие)
            adv(1.5)
            ctl.arms_to(arm5(*h["carry"]), 3.0)
        wait_moves(1.5)
        bz = float(sim.box_pos()[2])
        w, x, y, z = sim.d.xquat[sim.box_body]
        tilt = math.degrees(math.acos(min(1.0, abs(1 - 2 * (x * x + y * y)))))   # наклон коробки от вертикали
        res.update(ok=True, box_z=round(bz, 3), got=bz > 0.35, box_tilt=round(tilt, 1),
                   box_x=round(float(sim.box_pos()[0] - sim.anchor[0]), 3))
        say("R1: stood up" + (f" with the box ({bz:.2f} m)" if bz > 0.35 else ", box NOT lifted"))
        adv(1.0)
    except Fell as e:
        res["why"] = f"упал: {e}"
        say(f"R1: FELL ({e})")
        try:
            adv(1.5)
        except Fell:
            pass
    finally:
        res["com"] = (round(st["com_min"] * 100, 1), round(st["com_max"] * 100, 1))
        res["t"] = round(sim.sim_t, 1)
        sim.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--squat-only", action="store_true")
    ap.add_argument("--hug", default="{}")
    args = ap.parse_args()
    video = os.path.join(R.VIDEO_DIR, "r1_hug_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    r = scenario(args.view, video, args.squat_only, json.loads(args.hug))
    print(json.dumps(r, ensure_ascii=False))
    os._exit(0)


if __name__ == "__main__":
    main()
