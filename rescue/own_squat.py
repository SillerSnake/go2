"""Свой присед G1 без контроллера Unitree: мы сами управляем всеми 29 суставами (как через rt/lowcmd) и сами держим
равновесие. Пока ТОЛЬКО в симуляции со свободным роботом (sim_g1 free=True: таз не приварен, робот может упасть).

Равновесие (статическое — присед медленный): в каждой позе центр масс должен быть над серединой стоп.
  * поза приседа задаётся глубиной s (0 — стоя, 1 — как глубокий присед Unitree: колено 2,86 рад, таз +23°, талия 0,42);
  * стопы ровно на полу — бедро считается по кинематике модели;
  * голеностоп подбирается так, чтобы центр масс (по модели G1, с учётом текущего положения рук) был над стопами;
  * обратная связь: центр масс считается по фактическим углам суставов и наклону таза (IMU), ошибка → поправка
    голеностопа (как человек балансирует щиколотками).
Захват: в приседе руки идут по пути, найденному раньше (damp_grab.py), сводятся до касания коробки, затем подъём.

Запуск:  venv/Scripts/python rescue/own_squat.py --view             (присед с захватом коробки)
         venv/Scripts/python rescue/own_squat.py --no-box --view    (только присед и подъём)
"""
import argparse
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import mujoco  # noqa: E402

import g1_podcast as p  # noqa: E402
import sim_g1  # noqa: E402

DT = 0.02
LEGS = list(range(12))
ARM = p.LEFT_ARM + p.RIGHT_ARM
ANKLE = [4, 10]
STAND_P = dict(knee=0.30, pitch=0.03, waist=0.0)
SQUAT_P = dict(knee=2.86, pitch=math.radians(23), waist=0.42)   # как у Unitree; при захвате талия выпрямляется (GRAB_WAIST)
# Настройки равновесия: kp/kd/kc — поправка голеностопа на наклон корпуса (рад/рад), его скорость (рад на рад/с),
# смещение центра масс (рад/м); hip_* — то же бедром; trim_* — медленная поправка цели; comp — компенсация веса рук.
TUNE = dict(kp=0.5, kd=0.1, kc=0.0, hip_kp=0.0, hip_kd=0.0, trim_gain=0.5, trim_lim=0.02, pitch_rate=0.25,
            waist_rate=0.15, comp=1.0)
COM_TARGET = 0.01         # центр масс на 1 см впереди середины стоп
# Путь рук в приседе (плечо вперёд, в сторону, локоть, запястье; None — как в покое): найден по модели без касаний
# бёдер/колен/пола/коробки, коробка в 0,42 м впереди середины стоп (ближе — её задевают колени при приседе). Последняя поза — ладони раскрыты по бокам коробки.
PATH = "rest", (-0.6, 0.75, 1.3, 0.0), (-1.2, 0.75, 1.1, -0.4), (-1.0, 0.7, 1.1, -0.7)
# «Руки вперёд до приседа»: поза рук (раскрыты шире коробки, ладони внутрь), талия, центр масс, высота ладоней
ARMS_FIRST = (-1.0, 0.7, 1.1, -0.7)
ARMS_FIRST_WAIST = 0.2
ARMS_FIRST_COM = 0.0
GRAB_PRESS = 0.30          # дожим после касания (рад плеча внутрь): 0,08 — коробка выскальзывает, 0,25–0,5 — держит
GRAB_Z = 0.18
GRAB_WAIST = 0.0          # при захвате талия выпрямляется: руки вперёд + корпус ровнее = центр масс на месте
GRAB_COM = 0.045           # во время захвата центр масс на 4,5 см впереди (руки тянутся вперёд); край стоп — 8,5 см


class Kin:
    """Кинематика модели G1 (MuJoCo) для расчёта поз: стопа ровно, центр масс над стопами."""

    def __init__(self, m, qadr):
        self.m, self.d, self.qadr = m, mujoco.MjData(m), qadr
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.foot = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")]
        self.soles = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.foot and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]

    def fk(self, q29, pitch, roll=0.0):
        d = self.d
        d.qpos[:] = self.m.qpos0
        qr = np.array([math.cos(roll / 2), math.sin(roll / 2), 0, 0])
        qp = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, qp, qr)
        d.qpos[3:7] = quat
        d.qpos[self.qadr] = q29
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d

    def foot_pitch(self, d):
        x = d.xmat[self.foot[0]].reshape(3, 3)[:, 0]
        return math.atan2(-x[2], x[0])

    def com_dx(self, d):
        """Центр масс минус середина опоры стоп, по оси вперёд (м)."""
        xs = [d.geom_xpos[g][0] for g in self.soles]
        return float(d.subtree_com[self.pelvis][0] - (min(xs) + max(xs)) / 2)

    def legs(self, q29, hip, knee, ankle):
        q = q29.copy()
        for o in (0, 6):
            q[o + 0], q[o + 1], q[o + 2], q[o + 3], q[o + 4], q[o + 5] = hip, 0.0, 0.0, knee, ankle, 0.0
        return q

    def flat(self, q29, knee, ankle, pitch):
        """Бедро, при котором стопа ровно на полу."""
        hip = -(pitch + knee + ankle)
        for _ in range(20):
            err = self.foot_pitch(self.fk(self.legs(q29, hip, knee, ankle), pitch))
            if abs(err) < 1e-4:
                break
            hip -= err
        return hip

    @staticmethod
    def _bisect(f, lo, hi, n=16):
        flo, fhi = f(lo), f(hi)
        if flo * fhi > 0:
            return None, (lo if abs(flo) < abs(fhi) else hi)
        for _ in range(n):
            mid = (lo + hi) / 2
            fm = f(mid)
            if fm * flo > 0:
                lo, flo = mid, fm
            else:
                hi = mid
        return (lo + hi) / 2, None

    def balanced(self, q29, knee, pitch, target=COM_TARGET):
        """Поза ног для центра масс над стопами (q29 — руки/талия как сейчас). Сначала голеностопом; если его не
        хватает (в глубоком приседе он почти на пределе) — наклоном таза вперёд/назад. Возвращает (q, наклон таза)."""
        a_lo, a_hi = -0.80, 0.45                            # запас 0,05 рад до пределов голеностопа
        com = lambda a, th: self.com_dx(self.fk(self.legs(q29, self.flat(q29, knee, a, th), knee, a), th)) - target
        a, edge = self._bisect(lambda x: com(x, pitch), a_lo, a_hi)
        if a is None:                                       # голеностопа не хватает — наклонить корпус
            a = edge
            th, th_edge = self._bisect(lambda t: com(a, t), pitch - 0.4, pitch + 0.6)
            pitch = th if th is not None else th_edge
        return self.legs(q29, self.flat(q29, knee, a, pitch), knee, a), pitch


class Controller:
    """Поток 50 Гц: ноги и талия — из позы приседа глубины s с равновесием, руки — к своей цели."""

    def __init__(self, sim, clock=time.time, threaded=True, **tune):
        self.sim, self.kin, self.clock = sim, Kin(sim.m, sim.qadr), clock
        self.tune = dict(TUNE)
        self.tune.update(tune)
        self.q = sim.full["q"].copy()
        self.arm_target = self.q[ARM].copy()
        self.arm_cmd = self.arm_target.copy()
        self.arm_speed = 0.35
        self.s, self.s_target, self.s_speed = 0.0, 0.0, 1 / 6.0
        self.trim, self.com_target = 0.0, COM_TARGET
        self.pitch_cmd, self.waist, self.waist_goal = None, float(self.q[p.WAIST[2]]), None
        self._bias, self.vadr = np.zeros(sim.m.nv), np.array(sim.vadr)
        self.t0 = clock()
        self.kp, self.kd = sim_g1.LOW_KP.copy(), sim_g1.LOW_KD.copy()
        self.err, self.on, self.log = None, True, []
        self.lock = threading.Lock()
        self.pose_cache = {}
        if threaded:
            threading.Thread(target=self._run, daemon=True).start()

    def params(self, s):
        k = s * s * (3 - 2 * s)
        return {n: STAND_P[n] + k * (SQUAT_P[n] - STAND_P[n]) for n in STAND_P}

    def measured_com(self):
        f = self.sim.full
        d = self.kin.fk(f["q"], f["rpy"][1], f["rpy"][0])
        return self.kin.com_dx(d)

    def _run(self):
        nxt = time.perf_counter()
        while self.on:
            try:
                self.step()
            except Exception as e:                       # noqa: BLE001
                self.err, self.on = e, False
                raise
            nxt += DT
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def step(self):
        with self.lock:
            self.s += float(np.clip(self.s_target - self.s, -self.s_speed * DT, self.s_speed * DT))
            self.arm_cmd = self.arm_cmd + np.clip(self.arm_target - self.arm_cmd, -self.arm_speed * DT, self.arm_speed * DT)
            s, arm = self.s, self.arm_cmd.copy()
        pr = self.params(s)
        q = self.q.copy()
        q[ARM] = arm
        waist_goal = pr["waist"] if self.waist_goal is None else self.waist_goal
        tn = self.tune
        self.waist += float(np.clip(waist_goal - self.waist, -tn['waist_rate'] * DT, tn['waist_rate'] * DT))
        q[p.WAIST] = [0.0, 0.0, self.waist]
        # обратная связь (медленная): фактический центр масс (углы суставов + наклон таза по IMU) смещён → чуть сдвинуть
        # цель для расчёта позы в другую сторону. Резкая обратная связь раскачивала робота до падения (30.11).
        err = self.measured_com() - self.com_target
        self.trim = float(np.clip(self.trim - tn['trim_gain'] * err * DT, -tn['trim_lim'], tn['trim_lim']))
        q, pitch = self.kin.balanced(q, pr["knee"], pr["pitch"], self.com_target + self.trim)
        if self.pitch_cmd is not None and abs(pitch - self.pitch_cmd) > tn['pitch_rate'] * DT:   # наклон таза — плавно
            pitch = self.pitch_cmd + math.copysign(tn['pitch_rate'] * DT, pitch - self.pitch_cmd)
            q = self.kin.legs(q, self.kin.flat(q, q[3], q[4], pitch), q[3], q[4])
        self.pitch_cmd = pitch
        # быстрая обратная связь по IMU (стратегия голеностопа): корпус наклонился вперёд больше расчёта → голеностоп
        # толкает тело назад (и наоборот); по скорости наклона — демпфирование
        f = self.sim.full
        tilt = f["rpy"][1] - pitch
        ramp = min(1.0, (self.clock() - self.t0) / 1.5)          # первые 1,5 с — плавно включать поправки
        q[ANKLE] += ramp * float(np.clip(tn['kp'] * tilt + tn['kd'] * f["gyro"][1] + tn['kc'] * err, -0.35, 0.35))
        q[[0, 6]] += ramp * float(np.clip(tn['hip_kp'] * tilt + tn['hip_kd'] * f["gyro"][1], -0.3, 0.3))   # стратегия бедра
        self.q_cmd = q.copy()
        # компенсация веса рук и талии: сустав с жёсткостью kp под весом проседает на τ/kp — сдвигаем цель на столько же
        # (на роботе это поле tau в LowCmd). Моменты — по модели в планируемой позе.
        d = self.kin.fk(q, pitch, f["rpy"][0])
        mujoco.mj_rne(self.kin.m, d, 0, self._bias)
        upper = p.WAIST + ARM
        q[upper] += tn['comp'] * ramp * np.clip(self._bias[self.vadr[upper]] / self.kp[upper], -0.3, 0.3)
        self.sim.send_low(q, self.kp, self.kd)
        com, ph, sole = self.sim.com_over_feet()
        self.log.append((self.clock(), s, com[0], com[1], ph, self.trim, err, self.pitch_cmd, self.sim.full["rpy"][1], q[4], q[0], q[3], self.waist))

    # ---------- команды ----------

    def squat_to(self, s, speed=None, wait=True):
        with self.lock:
            self.s_target = s
            if speed:
                self.s_speed = speed
        while wait and abs(self.s - s) > 1e-3:
            self.check()
            time.sleep(0.05)

    def arms_to(self, target, speed=0.35, wait=True, timeout=10):
        with self.lock:
            self.arm_target, self.arm_speed = np.array(target, float), speed
        end = time.time() + timeout
        while wait and np.abs(self.arm_cmd - self.arm_target).max() > 0.005 and time.time() < end:
            self.check()
            time.sleep(0.02)

    def check(self):
        if self.err:
            raise RuntimeError(f"контроллер: {self.err}")
        r = self.sim.full["rpy"]
        if abs(r[0]) > math.radians(25) or abs(r[1]) > math.radians(60):
            raise RuntimeError(f"УПАЛ: таз roll {math.degrees(r[0]):+.0f}° pitch {math.degrees(r[1]):+.0f}°")

    def status(self, tag):
        com, ph, sole = self.sim.com_over_feet()
        r = self.sim.full["rpy"]
        tau = np.abs(self.sim.full["tau"])
        print(f"   {tag:28s} s={self.s:.2f} | центр масс {com[0] * 100:+.1f} см вперёд {com[1] * 100:+.1f} вбок | таз "
              f"{ph:.2f} м, pitch {math.degrees(r[1]):+.0f}° | колени {self.sim.full['q'][3]:.2f} | моменты: колено "
              f"{tau[[3, 9]].max():.0f}/139, голеностоп {tau[[4, 10]].max():.0f}/50, бедро {tau[[0, 6]].max():.0f}/88",
              flush=True)


def palm(kin, q, pitch):
    """Левая ладонь относительно середины стоп и пола (м) для позы q."""
    d = kin.fk(q, pitch)
    xs = [d.geom_xpos[g][0] for g in kin.soles]
    zs = [d.geom_xpos[g][2] for g in kin.soles]
    b = mujoco.mj_name2id(kin.m, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    pl = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array([0.09, 0, 0])
    return pl - np.array([(min(xs) + max(xs)) / 2, 0.0, min(zs)])


def squeeze(ctl, sim, min_roll=0.35, lag_touch=0.08):
    """Свести ладони до касания стенок коробки, дожать. Возвращает (взял ли, поза рук)."""
    target = ctl.arm_cmd.copy()
    done = {"левая": False, "правая": False}
    while not all(done.values()):
        for name, o, sign in (("левая", 0, 1), ("правая", 7, -1)):
            if done[name]:
                continue
            r = target[o + 1] * sign - 0.3 * DT
            if r <= min_roll:
                done[name] = "предел"
                continue
            target[o + 1] = r * sign
            target[o + 4] = -target[o + 1]
            if abs(sim.full["q"][ARM[o + 1]] - ctl.arm_cmd[o + 1]) > lag_touch:
                done[name] = "касание"
                target[o + 1] = (ctl.arm_cmd[o + 1] * sign - 0.08) * sign
                target[o + 4] = -target[o + 1]
        ctl.arms_to(target, 0.6, wait=False)
        ctl.check()
        time.sleep(DT)
    ctl.arms_to(target, 0.4)
    print(f"   ладони: {done}", flush=True)
    return all(v == "касание" for v in done.values()), target


def arms_first(sim, ctl, args):
    """Руки вперёд ДО приседа → приседать, пока ладони не дойдут до высоты захвата → сжать → встать."""
    rest = ctl.arm_cmd.copy()
    pre = arm_pose(rest, *ARMS_FIRST)
    waist = ARMS_FIRST_WAIST
    # где окажутся ладони на каждой глубине приседа (с равновесием) — выбрать, где остановиться
    s_stop, land = None, None
    plan_kin = Kin(sim.m, sim.qadr)                  # свой расчёт: Kin регулятора занят в его потоке
    for s in np.arange(0.0, 1.001, 0.02):
        pr = ctl.params(s)
        q = ctl.q.copy()
        q[ARM] = pre
        q[p.WAIST] = [0.0, 0.0, waist]
        q, th = plan_kin.balanced(q, pr["knee"], pr["pitch"], ARMS_FIRST_COM)
        pl = palm(plan_kin, q, th)
        if pl[2] <= GRAB_Z:
            s_stop, land = s, pl
            break
    if s_stop is None:
        raise RuntimeError("ладони не доходят до высоты коробки даже в полном приседе")
    print(f"   остановить присед на глубине {s_stop:.2f}: ладони будут в {land[0]:.2f} м впереди, {land[1]:.2f} от "
          f"середины, на высоте {land[2]:.2f} м", flush=True)
    if not args.no_box:                                  # коробку ставим туда, куда придут ладони
        x, y, yaw = sim.anchor
        sim.place_box(x + land[0] - 0.01, y, 0.151)
    sim.caption = "arms forward first"
    ctl.com_target, ctl.waist_goal = ARMS_FIRST_COM, waist
    ctl.arms_to(pre, 0.5)
    time.sleep(0.5)
    ctl.status("руки впереди")
    sim.caption = "squat with arms forward"
    ctl.squat_to(s_stop)
    time.sleep(1.0)
    ctl.status(f"присел до {s_stop:.2f}")
    got = None
    if not args.no_box:
        sim.caption = "squeeze"
        got, target = squeeze(ctl, sim)
        hold = target.copy()
        hold[0] -= 0.10
        hold[7] -= 0.10
        ctl.arms_to(hold, 0.4)
        print(f"   коробка на высоте {sim.box_pos()[2]:.3f} м (на полу 0.150)", flush=True)
        ctl.status("держит")
    sim.caption = "up" + (" with the box" if got else "")
    ctl.waist_goal = 0.0
    ctl.squat_to(0.0)
    time.sleep(1.5)
    ctl.com_target = COM_TARGET
    ctl.status("встал" + (f", коробка на высоте {sim.box_pos()[2]:.2f} м" if got is not None else ""))
    sim.caption = "standing" + (" with the box" if got else "")
    time.sleep(1.0)
    return got


def arm_pose(rest, pitch, roll, elbow, wrist_roll=None):
    left = rest[:7].copy()
    left[[0, 1, 3]] = pitch, roll, elbow
    if wrist_roll is not None:
        left = np.array([pitch, roll, 0.0, elbow, wrist_roll, 0.0, 0.0])
    right = (rest[7:] * p.MIRROR).copy()
    right[[0, 1, 3]] = pitch, roll, elbow
    if wrist_roll is not None:
        right = left.copy()
    return np.concatenate([left, right * p.MIRROR])


def main():
    ap = argparse.ArgumentParser(description="Свой присед G1 с равновесием и захватом коробки (симуляция)")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--no-box", action="store_true")
    ap.add_argument("--squat-only", action="store_true", help="только присед, посидеть и встать")
    ap.add_argument("--arms-first", action="store_true", help="руки вперёд до приседа, присед до высоты коробки")
    ap.add_argument("--box-x", type=float, default=0.42)
    ap.add_argument("--down-s", type=float, default=6.0, help="время приседа, с")
    args = ap.parse_args()
    video = os.path.join(sim_g1.VIDEO_DIR, "own_squat_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    sim = sim_g1.G1Sim(box_x=5.0 if args.no_box else args.box_x, free=True, video=video, view=args.view)
    ctl = Controller(sim)
    ok = False
    try:
        time.sleep(1.0)
        ctl.status("стоит")
        if args.arms_first:
            ctl.s_speed = 1 / args.down_s
            got = arms_first(sim, ctl, args)
            ok = True
            return
        sim.caption = "own squat: down"
        print(f"\nПрисед за {args.down_s:.0f} с...", flush=True)
        ctl.s_speed = 1 / args.down_s
        ctl.squat_to(0.5, wait=True)
        ctl.status("полприседа")
        ctl.squat_to(1.0)
        time.sleep(1.0)
        ctl.status("присел")
        if args.squat_only:                       # только присед: посидеть и встать (руки не трогаем)
            sim.caption = "own squat: holding (no Unitree, no damping)"
            for i in range(4):
                time.sleep(1.0)
                ctl.check()
            ctl.status("сидит 5 с")
            sim.caption = "own squat: up"
            ctl.squat_to(0.0)
            time.sleep(1.5)
            ctl.status("встал")
            sim.caption = "standing"
            ok = True
            time.sleep(1.0)
            return
        rest = ctl.arm_cmd.copy()
        lp = rest[:7]
        sim.caption = "arms over the knees"
        ctl.com_target, ctl.waist_goal = GRAB_COM, GRAB_WAIST
        poses = [arm_pose(rest, lp[0], 0.6, lp[3])] + [arm_pose(rest, *w) for w in PATH[1:]]
        for q in poses:
            ctl.arms_to(q)
            time.sleep(0.3)
        ctl.status("руки внизу")
        got = None
        if not args.no_box:
            sim.caption = "squeeze"
            target = ctl.arm_cmd.copy()
            done = {"левая": False, "правая": False}
            lag_touch = 0.08
            while not all(done.values()):
                for name, o, sign in (("левая", 0, 1), ("правая", 7, -1)):
                    if done[name]:
                        continue
                    r = target[o + 1] * sign - 0.3 * DT
                    if r <= 0.35:                                    # дальше — локти в бёдра
                        done[name] = "предел"
                        continue
                    target[o + 1] = r * sign
                    target[o + 4] = -target[o + 1]
                    if abs(sim.full["q"][ARM[o + 1]] - ctl.arm_cmd[o + 1]) > lag_touch:
                        done[name] = "касание"
                        target[o + 1] = (ctl.arm_cmd[o + 1] * sign - 0.08) * sign
                        target[o + 4] = -target[o + 1]
                ctl.arms_to(target, 0.6, wait=False)
                ctl.check()
                time.sleep(DT)
            ctl.arms_to(target, 0.4)
            got = all(v == "касание" for v in done.values())
            print(f"   ладони: {done}", flush=True)
            hold = target.copy()
            hold[0] -= 0.10
            hold[7] -= 0.10
            ctl.arms_to(hold, 0.4)
            print(f"   коробка на высоте {sim.box_pos()[2]:.3f} м (на полу 0.150)", flush=True)
            ctl.status("держит")
        else:
            for q in reversed(poses[:-1]):
                ctl.arms_to(q)
            ctl.arms_to(rest)
        ctl.com_target = COM_TARGET
        sim.caption = "own squat: up" + (" with the box" if got else "")
        ctl.waist_goal = None
        print("\nПодъём...", flush=True)
        ctl.squat_to(0.5)
        ctl.status("полподъёма" + (f", коробка {sim.box_pos()[2]:.2f} м" if got is not None else ""))
        ctl.squat_to(0.0)
        time.sleep(1.5)
        ctl.status("стоит" + (f", коробка {sim.box_pos()[2]:.2f} м" if got is not None else ""))
        ok = True
        sim.caption = "standing" + (" with the box" if got else "")
        time.sleep(1.0)
    except RuntimeError as e:
        print("\nПРЕРВАНО:", e)
        sim.caption = str(e)
        time.sleep(2.0)
    finally:
        ctl.on = False
        if ctl.log:
            path = os.path.join(os.path.dirname(HERE), "sim_output", "logs", "own_squat_" + time.strftime("%H%M%S") + ".csv")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("t,s,com_x,com_y,pelvis_z,trim,err,pitch_cmd,pitch,ankle,hip,knee,waist\n")
                t0 = ctl.log[0][0]
                for r in ctl.log:
                    fh.write(",".join(f"{v:.4f}" for v in (r[0] - t0,) + tuple(r[1:])) + "\n")
            print("Журнал:", path)
            com = np.array([r[2] for r in ctl.log])
            print(f"\nЦентр масс за всё время: от {com.min() * 100:+.1f} до {com.max() * 100:+.1f} см "
                  f"(край опоры ±8,5 см от середины стоп)")
        print("ИТОГ:", "не упал" if ok else "НЕ получилось")
        sim.close()
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
