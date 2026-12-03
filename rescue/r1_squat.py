"""Свой присед R1 с равновесием (без контроллера Unitree) и захват коробки с пола — в симуляции (sim_r1, free=True,
пошагово). Тот же подход, что для G1 (own_squat.py / balance_lab.py):
  * поза приседа по глубине s; стопы ровно; голеностоп (а если не хватает — наклон таза) подбираются так, чтобы центр
    масс по модели был над стопами (с учётом текущего положения рук);
  * обратная связь по IMU: корпус наклонился больше расчёта → поправка голеностопов; компенсация веса рук и талии;
  * у R1 нет наклона талии вперёд — наклоняется таз (бёдрами); кистей нет — коробку сжимают ПРЕДПЛЕЧЬЯ с боков.

  venv/Scripts/python rescue/r1_squat.py --squat-only --view
  venv/Scripts/python rescue/r1_squat.py --view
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

import own_squat as o  # noqa: E402
import sim_r1 as R  # noqa: E402

DT = 0.02
ANKLE = [4, 10]
STAND_P = dict(knee=0.30, pitch=0.0)
SQUAT_P = dict(knee=1.3, pitch=1.29)  # не присед, а глубокий наклон вперёд: в приседе (колено 2,0, таз 37°) руки R1
# достают лишь до 0,22 м прямо перед коленями; при наклоне таза ~74° и колене 1,3 — до 0,16–0,18 м на 0,33 м впереди
TUNE = dict(kp=0.5, kd=0.1, trim_gain=1.5, trim_lim=0.06, pitch_rate=0.25, hip_kp=1.0, hip_ki=2.0)   # trim ±6 см: модель R1 в наклоне ошибается на 3–6 см назад   # как найдено для G1 (устойчиво к задержке)
COM_TARGET = 0.0


class R1Controller:
    def __init__(self, sim, **tune):
        self.sim, self.kin = sim, o.Kin(sim.m, sim.qadr)
        self.tune = dict(TUNE)
        self.tune.update(tune)
        self.q = R.STAND.copy()
        self.arm_cmd = sim.full["q"][R.ARMS].copy()
        self.arm_target, self.arm_speed = self.arm_cmd.copy(), 0.4
        self.s, self.s_target, self.s_speed = 0.0, 0.0, 1 / 10.0
        self.trim, self.com_target, self.pitch_cmd, self.hip_int = 0.0, COM_TARGET, None, 0.0
        self.bias = np.zeros(sim.m.nv)
        self.t0 = sim.sim_t
        self.log = []

    def params(self, s):
        k = s * s * (3 - 2 * s)
        return {n: STAND_P[n] + k * (SQUAT_P[n] - STAND_P[n]) for n in STAND_P}

    def plan(self, s, arms, target):
        pr = self.params(s)
        q = self.q.copy()
        q[R.ARMS] = arms
        q[R.WAIST] = 0.0
        return self.kin.balanced(q, pr["knee"], pr["pitch"], target)

    def step(self):
        tn, f = self.tune, self.sim.full
        self.s += float(np.clip(self.s_target - self.s, -self.s_speed * DT, self.s_speed * DT))
        self.arm_cmd = self.arm_cmd + np.clip(self.arm_target - self.arm_cmd, -self.arm_speed * DT, self.arm_speed * DT)
        d = self.kin.fk(f["q"], f["rpy"][1], f["rpy"][0])
        err = self.kin.com_dx(d) - self.com_target
        self.trim = float(np.clip(self.trim - tn["trim_gain"] * err * DT, -tn["trim_lim"], tn["trim_lim"]))
        q, pitch = self.plan(self.s, self.arm_cmd, self.com_target + self.trim)
        if self.pitch_cmd is not None and abs(pitch - self.pitch_cmd) > tn["pitch_rate"] * DT:
            pitch = self.pitch_cmd + math.copysign(tn["pitch_rate"] * DT, pitch - self.pitch_cmd)
            # наклон обрезан по скорости — голеностоп пересчитать под ЭТОТ наклон (иначе центр масс уезжает, 01.12)
            kn, tgt = q[3], self.com_target + self.trim
            fa = lambda a: self.kin.com_dx(self.kin.fk(self.kin.legs(q, self.kin.flat(q, kn, a, pitch), kn, a), pitch)) - tgt
            a, edge = self.kin._bisect(fa, -0.80, 0.45, 12)
            a = edge if a is None else a
            q = self.kin.legs(q, self.kin.flat(q, kn, a, pitch), kn, a)
        self.pitch_cmd = pitch
        ramp = min(1.0, (self.sim.sim_t - self.t0) / 1.5)
        q[ANKLE] += ramp * float(np.clip(tn["kp"] * (f["rpy"][1] - pitch) + tn["kd"] * f["gyro"][1], -0.35, 0.35))
        # бёдра: таз отстаёт от плана (бёдра проседают под весом наклонённого корпуса, 01.12) → дожать бедром (ПИ)
        lag = f["rpy"][1] - pitch
        self.hip_int = float(np.clip(self.hip_int + tn["hip_ki"] * lag * DT, -0.3, 0.3))
        q[[0, 6]] += ramp * float(np.clip(tn["hip_kp"] * lag + self.hip_int, -0.4, 0.4))
        d = self.kin.fk(q, pitch, f["rpy"][0])
        mujoco.mj_rne(self.kin.m, d, 0, self.bias)
        upper = R.WAIST + R.ARMS
        q[upper] += ramp * np.clip(self.bias[self.sim.vadr[upper]] / R.LOW_KP[upper], -0.3, 0.3)
        self.sim.send_low(q, R.LOW_KP, R.LOW_KD)
        com, ph, _ = self.sim.com_over_feet()
        self.log.append((self.sim.sim_t, self.s, float(com[0]), ph, pitch, float(f["rpy"][1])))


class Fell(Exception):
    pass


def palm_at(kin, q, pitch, side="left"):
    d = kin.fk(q, pitch)
    sid = mujoco.mj_name2id(kin.m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm")
    feet = [mujoco.mj_name2id(kin.m, mujoco.mjtObj.mjOBJ_SITE, s) for s in ("left_foot", "right_foot")]
    mid = np.mean([d.site_xpos[s] for s in feet], axis=0)
    return d.site_xpos[sid] - mid


def arm_q(pt, rl, el, yaw=0.0):
    left = np.array([pt, rl, yaw, el, 0.0])
    return np.concatenate([left, left * R.MIRROR])


# Захват с пола (подбирается в find_grip_pose): поза рук до приседа, глубина приседа
GRIP = dict(arm=(-1.6, 0.8, 1.0, 0.0), s=1.0, box_x=0.30, press=0.20, com=0.0)   # (плечо, в сторону, локоть, поворот)


def scenario(view=False, video=None, squat_only=False, grip=None, verbose=True):
    g = dict(GRIP)
    g.update(grip or {})
    sim = R.R1Sim(box_x=5.0, free=True, threaded=False, view=view, video=video)
    sim.follow_az = 80.0
    ctl = R1Controller(sim)
    st = {"com_min": 1.0, "com_max": -1.0, "phase": "стойка"}

    def adv(t):
        for _ in range(max(1, int(round(t / DT)))):
            ctl.step()
            sim.advance(DT)
            c = sim.com_over_feet()[0][0]
            st["com_min"], st["com_max"] = min(st["com_min"], c), max(st["com_max"], c)
            r = sim.full["rpy"]
            # наклон вперёд до ~75° — это план (наклон за коробкой), падение — таз у пола или крен вбок
            if abs(r[0]) > math.radians(25) or abs(r[1]) > math.radians(95) or sim.com_over_feet()[1] < 0.25:
                raise Fell(st["phase"])

    def until(cond, tmax):
        t = 0.0
        while not cond() and t < tmax:
            adv(DT)
            t += DT

    def say(msg):
        sim.caption = msg
        if verbose:
            c, ph, _ = sim.com_over_feet()
            print(f"   {sim.sim_t:5.1f} с  {msg:28s} центр масс {c[0] * 100:+.1f} см, таз {ph:.2f} м", flush=True)

    res = {"ok": False}
    try:
        adv(2.0)
        say("R1: own balance, standing")
        if squat_only:
            st["phase"] = "присед"
            ctl.s_target = 1.0
            until(lambda: ctl.s > 0.999, 12)
            adv(2.0)
            say("R1: squatted (no Unitree)")
            ctl.s_target = 0.0
            until(lambda: ctl.s < 1e-3, 12)
            adv(2.0)
            say("R1: stood up")
            res["ok"] = True
            return res
        pre = arm_q(*g["arm"])
        q, th = ctl.plan(g["s"], pre, g["com"])
        pl = palm_at(ctl.kin, q, th)
        res["palm"] = [round(float(v), 3) for v in pl]
        sim.place_box(sim.anchor[0] + g["box_x"], sim.anchor[1], 0.151)
        st["phase"] = "руки вперёд"
        ctl.com_target = g["com"]
        ctl.arm_target, ctl.arm_speed = pre, 0.5
        until(lambda: np.abs(ctl.arm_cmd - ctl.arm_target).max() < 0.005, 10)
        adv(1.0)
        say("R1: arms forward first")
        st["phase"] = "присед"
        ctl.s_target = g["s"]
        until(lambda: abs(ctl.s - g["s"]) < 1e-3, 15)
        adv(1.0)
        say("R1: squatted to the box")
        st["phase"] = "сжатие"
        target = ctl.arm_cmd.copy()
        done = {"л": False, "п": False}
        t = 0.0
        while not all(done.values()) and t < 8:
            for name, j, sign in (("л", 1, 1), ("п", 6, -1)):
                if done[name]:
                    continue
                r = target[j] * sign - 0.25 * DT
                if r <= -0.2:
                    done[name] = "предел"
                    continue
                target[j] = r * sign
                if abs(sim.full["q"][R.ARMS[j]] - ctl.arm_cmd[j]) > 0.06:
                    done[name] = "касание"
                    target[j] = (ctl.arm_cmd[j] * sign - g["press"]) * sign
            ctl.arm_target, ctl.arm_speed = target.copy(), 0.4
            adv(DT)
            t += DT
        adv(0.8)
        res["arms"] = dict(done)
        say(f"R1: squeeze {done}")
        st["phase"] = "подъём"
        ctl.com_target = COM_TARGET
        ctl.s_target = 0.0
        until(lambda: ctl.s < 1e-3, 15)
        adv(2.0)
        bz = float(sim.box_pos()[2])
        res.update(ok=True, box_z=round(bz, 3), got=bz > 0.35)
        say("R1: stood up" + (f", box at {bz:.2f} m" if bz > 0.35 else ", box NOT lifted"))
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
    ap.add_argument("--grip", default="{}", help="JSON: arm, s, box_x, press, com")
    args = ap.parse_args()
    video = os.path.join(R.VIDEO_DIR, "r1_squat_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    r = scenario(args.view, video, args.squat_only, json.loads(args.grip))
    print(json.dumps(r, ensure_ascii=False))
    os._exit(0)


if __name__ == "__main__":
    main()
