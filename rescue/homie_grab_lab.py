"""Подбор захвата коробки (24×24×20 см, правила чемпионата) с OpenHomie: ноги — сеть (ходьба/присед по высоте),
руки — наши. Пошаговая симуляция, один прогон = одна попытка; печатает итог одной строкой (для перебора).

  python rescue/homie_grab_lab.py --mode floor --h 0.32 --pitch -1.0 --elbow 0.6 --x 0.40
  python rescue/homie_grab_lab.py --mode table --table 0.75 --pitch -0.6 --elbow 0.9 --x 0.42
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import homie_walk as H  # noqa: E402
import sim_g1  # noqa: E402

BOX = (0.24, 0.24, 0.20)
MIRROR = np.array([1, -1, -1, 1, -1, 1, -1])
L, R = slice(15, 22), slice(22, 29)


def arms29(upper, pitch, roll, elbow, wrist_roll=None):
    """Обе руки симметрично: плечо вперёд pitch, в сторону roll (+ раскрыть), локоть; запястье = −roll (ладонь внутрь)."""
    u = upper.copy()
    left = np.array([pitch, roll, 0.0, elbow, -roll if wrist_roll is None else wrist_roll, 0.0, 0.0])
    u[L] = left
    u[R] = left * MIRROR
    return u


PALM = (0.10, 0.0, 0.0)          # середина кисти-заглушки (резиновая «варежка» 0,035–0,177 м от wrist_yaw_link)
ARM4 = {"left": [15, 16, 17, 18], "right": [22, 23, 24, 25]}


def ik_arm(sim, side, target, q29, iters=60):
    """Углы 4 суставов руки (плечо ×3, локоть), чтобы ладонь встала в точку target (мир), при текущем теле."""
    import mujoco
    m = sim.m
    d = mujoco.MjData(m)
    d.qpos[:] = sim.d.qpos
    body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")
    idx = ARM4[side]
    qadr = [sim.qadr[i] for i in idx]
    vadr = [sim.vadr[i] for i in idx]
    q = np.array(q29, float)[idx].copy()
    lo = np.array([m.jnt_range[m.dof_jntid[v]][0] for v in vadr]) + 0.05
    hi = np.array([m.jnt_range[m.dof_jntid[v]][1] for v in vadr]) - 0.05
    jacp = np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p = d.xpos[body] + d.xmat[body].reshape(3, 3) @ np.array(PALM)
        e = np.asarray(target) - p
        if np.linalg.norm(e) < 0.003:
            break
        mujoco.mj_jac(m, d, jacp, None, p, body)
        J = jacp[:, vadr]
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), e), lo, hi)
    return q, float(np.linalg.norm(e))


def ik_both(sim, q29, center, half_w, z):
    """Обе ладони: по бокам точки center (мир) на ±half_w поперёк корпуса робота, на высоте z."""
    yaw = sim.full["rpy"][2]
    side_dir = np.array([-np.sin(yaw), np.cos(yaw), 0.0])                  # влево от робота
    u = np.array(q29, float).copy()
    errs = []
    for side, sgn in (("left", 1), ("right", -1)):
        tgt = np.array([center[0], center[1], z]) + sgn * half_w * side_dir
        q4, err = ik_arm(sim, side, tgt, q29)
        u[ARM4[side]] = q4
        errs.append(err)
    return u, max(errs)


class Lab:
    def __init__(self, args, video=None):
        self.a = args
        bz = (args.table if args.mode == "table" else 0.0) + BOX[2] / 2
        # стол: робот при старте сети отходит назад ~0,10 м — ставим стол дальше, чтобы коробка была в x от таза
        self.walk = args.mode == "table" and not getattr(args, "camera", False)
        x0 = args.x + (0.50 if self.walk else 0.0)        # стол: начать в 0,5 м дальше и подойти (walk_up)
        self.sim = sim_g1.G1Sim(box_x=x0, box_y=args.y, box_size=BOX, box_mass=args.mass, box_z=bz, stand=args.mode == "table",
                                free=True, threaded=False, video=video, camera=getattr(args, "camera", False),
                                box_yaw=getattr(args, "box_yaw", 0.0), drop=getattr(args, "drop", None),
                                table=(0.6, 0.8, args.edge) if args.mode == "table" and getattr(args, "real_table", True) else None)
        if getattr(args, "camera", False):
            self.sim.cam_fovy = sim_g1.CAM_FOVY
        self.ctl = H.HomieCtl(self.sim)
        wk = getattr(args, "wrist_kp", None)
        if wk:                                              # кисти-заглушки: запястья жёстче, чтобы коробка не выворачивала
            self.ctl.kp[[19, 20, 21, 26, 27, 28]] = wk
            self.ctl.kd[[19, 20, 21, 26, 27, 28]] = max(0.5, wk / 40)
        self.box0 = self.sim.box_pos().copy()
        self.t = 0.0

    def run(self, secs, fn=None):
        for _ in range(int(round(secs / 0.02))):
            if fn:
                fn(self.t)
            self.ctl.step()
            self.sim.advance(0.02)
            self.t += 0.02
            if self.sim.d.qpos[2] < 0.15 or abs(self.sim.full["rpy"][1]) > 1.0:
                raise RuntimeError("упал")

    def box(self):
        return self.sim.box_pos()

    def rel_box(self):
        """Коробка относительно таза (вперёд, вбок) — по истине симуляции."""
        d = np.array(self.box()[:2]) - self.sim.d.qpos[:2]
        y = self.sim.full["rpy"][2]
        return np.cos(y) * d[0] + np.sin(y) * d[1], -np.sin(y) * d[0] + np.cos(y) * d[1]

    def walk_up(self, goal, secs=12.0):
        """Подойти (по истине симуляции), пока коробка не окажется в goal м перед тазом — как миссия с камерой."""
        ctl = self.ctl
        t0 = self.t
        while self.t - t0 < secs:
            rx, ry = self.rel_box()
            ex = rx - goal
            if abs(ex) < 0.03 and abs(ry) < 0.04:
                break
            vx = 0.0 if abs(ex) < 0.03 else math.copysign(max(0.22, min(0.4, abs(ex))), ex)
            vy = 0.0 if abs(ry) < 0.04 else math.copysign(0.22, ry)
            ctl.cmd[:3] = [vx, vy, 0.0]
            self.run(0.1)
        ctl.cmd[:3] = 0.0
        self.run(1.0)

    def raise_arms(self):
        """Стол: руки вверх ДО стола (за ~0,3 м): сначала в стороны (ладони 0,36 м сбоку, 0,69 м — ниже столешницы,
        0,14 м впереди), потом вперёд-вверх (0,38 м впереди, 1,22 м — выше коробки). У стола так поднимать нельзя:
        «варежки» цепляют край столешницы и отталкивают робота (замер 03.12: на 0,35 м назад и 0,38 вбок)."""
        a, ctl = self.a, self.ctl
        base = ctl.upper.copy()
        mid = arms29(base, 0.0, 0.55, 1.0)
        pre = arms29(base, a.pre_pitch, 0.55, 0.5)
        for u0, u1, secs in ((base, mid, 1.0), (mid, pre, 2.0)):
            t1 = self.t

            def f(t, u0=u0, u1=u1, t1=t1, secs=secs):
                k = min(1.0, (t - t1) / secs)
                k = k * k * (3 - 2 * k)
                ctl.upper = u0 + k * (u1 - u0)
            self.run(secs + 0.2, f)
        self.arms_up = True

    def go_ik(self, box_xy=None, carry=True):
        """Присед (+наклон талии), руки по обратной кинематике: раскрыто по бокам коробки → сжать → встать → нести.
        box_xy — где коробка (мир) по оценке робота; None — истинное положение (подбор в лаборатории)."""
        a, ctl, sim = self.a, self.ctl, self.sim
        walk_u = getattr(self, "walk_upper", None)
        self.rest_upper = (walk_u if walk_u is not None else ctl.upper).copy()   # руки после передачи
        h_grab = a.h if a.mode == "floor" else a.h_table
        if getattr(self, "walk", False) and box_xy is None:     # лаборатория, стол: подход как в миссии
            self.walk_upper = arms29(ctl.upper, 0.0, 0.15, 1.0)
            self.rest_upper = self.walk_upper.copy()
            ctl.upper = self.walk_upper.copy()
            self.walk_up(a.x + 0.30)
            self.raise_arms()
            self.walk_up(a.x)
            if os.environ.get("LAB_DEBUG"):
                print(f"   после подхода t {self.t:.1f}: коробка от таза {np.round(self.rel_box(), 2)}", flush=True)
        rest = ctl.upper.copy()
        bx, by, bz = self.box()
        if box_xy is not None:
            bx, by = box_xy
            bz = (a.table if a.mode == "table" else 0.0) + BOX[2] / 2
        if a.mode == "table":
            if not getattr(self, "arms_up", False):        # руки ещё не подняты (старый путь) — поднять здесь
                self.raise_arms()
            pre = ctl.upper.copy()
            pre[14] = a.waist
            ctl.upper = pre.copy()
            self.run(0.8)                                  # шаги после подхода затухают
        else:
            pre = arms29(rest, -0.5, 0.35, 1.0)            # руки чуть вперёд и в стороны — не задеть колени
            pre[14] = a.waist
            self.run(1.5)
            t0 = self.t

            def down(t):
                k = min(1.0, (t - t0) / 2.5)
                k = k * k * (3 - 2 * k)
                ctl.upper = rest + k * (pre - rest)
                ctl.cmd[3] = H.H_STAND + k * (h_grab - H.H_STAND)
            self.run(3.0, down)
        z = bz + a.zoff
        half = BOX[1] / 2
        if a.mode == "table":                               # над коробкой (выше на 0,12) → потом опуститься к бокам
            above_u, _ = ik_both(sim, sim.full["q"], (bx, by), half + a.gap, z + 0.12)
            above_u[12:15] = pre[12:15]
            t_a = self.t

            def to_above(t):
                k = min(1.0, (t - t_a) / 1.0)
                k = k * k * (3 - 2 * k)
                ctl.upper = pre + k * (above_u - pre)
            self.run(1.3, to_above)
        if os.environ.get("LAB_DEBUG"):
            print(f"   перед захватом t {self.t:.1f}: коробка от таза {np.round(self.rel_box(), 2)}", flush=True)
        open_u, e1 = ik_both(sim, sim.full["q"], (bx, by), half + a.gap, z)
        open_u[12:15] = pre[12:15]

        def move(u0, u1, secs):
            t1 = self.t

            def f(t):
                k = min(1.0, (t - t1) / secs)
                k = k * k * (3 - 2 * k)
                ctl.upper = u0 + k * (u1 - u0)
            self.run(secs + 0.3, f)
        move(ctl.upper.copy(), open_u, 1.2)
        close_u, e2 = ik_both(sim, sim.full["q"], (bx, by), half - a.squeeze, z)
        close_u[12:15] = pre[12:15]
        move(open_u, close_u, 1.0)
        if a.mode == "table":                               # со стола: сначала приподнять руками (не тащить по столу)
            lift_t, _ = ik_both(sim, sim.full["q"], (bx, by), half - a.squeeze, z + a.lift_z)
            lift_t[12:15] = pre[12:15]
            move(close_u, lift_t, 1.0)
            close_u = lift_t
        # встать с коробкой, корпус выпрямить; руки — те же углы плеч/локтя
        up_u = close_u.copy()
        up_u[14] = 0.0
        t2 = self.t

        def up(t):
            k = min(1.0, (t - t2) / a.up_s)
            k = k * k * (3 - 2 * k)
            ctl.cmd[3] = h_grab + k * (H.H_STAND - h_grab)
            ctl.upper = close_u + k * (up_u - close_u)
        self.run(a.up_s + 0.5, up)
        held = self.box()[2]
        if os.environ.get("LAB_DEBUG"):
            print(f"   после подъёма: коробка на {held:.3f} м (на столе было бы {a.table + BOX[2] / 2:.3f})", flush=True)
        self.hold_upper = ctl.upper.copy()
        if not carry:
            return {"ik_err_cm": round(max(e1, e2) * 100, 1)}, held, held
        if a.chest > 0:
            # прижать к груди: ладони (с тем же сжатием) — на chest м перед тазом, на высоте chest_z
            px, py = sim.d.qpos[:2]
            yaw = sim.full["rpy"][2]
            c = (px + a.chest * np.cos(yaw), py + a.chest * np.sin(yaw))
            chest_u, _ = ik_both(sim, sim.full["q"], c, half - a.squeeze, a.chest_z)
            chest_u[12:15] = up_u[12:15]
            move(ctl.upper.copy(), chest_u, 1.5)
        carry = (([0.3, 0, 0], 2.5), ([0, 0, 0.8], 2.0), ([0.3, 0, 0], 2.0), ([0, 0, 0], 1.5))
        if a.mode == "table":                               # от стола: назад, развернуться, вперёд (к человеку)
            w = getattr(a, "turn_w", 0.8)
            carry = (([-0.25, 0, 0], 2.5), ([0, 0, w], 3.2 / w), ([0.3, 0, 0], 2.5), ([0, 0, 0], 1.5))
        for cmd, secs in carry:
            ctl.cmd[:3] = cmd
            self.run(secs)
        return {"ik_err_cm": round(max(e1, e2) * 100, 1)}, held, self.box()[2]

    def go(self):
        if self.a.ik:
            return self.go_ik()
        a, ctl, sim = self.a, self.ctl, self.sim
        rest = ctl.upper.copy()
        open_u = arms29(rest, a.pitch, a.open, a.elbow)
        open_u[14] = a.waist                                # наклон корпуса вперёд талией (к коробке)
        h_grab = a.h if a.mode == "floor" else H.H_STAND
        self.run(1.5)                                       # стойка
        t0 = self.t

        def reach(t):                                       # руки и присед вместе, 2,5 с
            k = min(1.0, (t - t0) / 2.5)
            k = k * k * (3 - 2 * k)
            ctl.upper = rest + k * (open_u - rest)
            ctl.cmd[3] = H.H_STAND + k * (h_grab - H.H_STAND)
        self.run(3.0, reach)
        # сжать: каждая рука сводится, пока не упрётся (отстаёт от команды), потом дожать на press
        roll = {0: a.open, 1: a.open}
        done = {0: False, 1: False}
        cmd_u = ctl.upper.copy()
        for _ in range(150):
            for k, sl, sign in ((0, L, 1), (1, R, -1)):
                if done[k]:
                    continue
                meas = sim.full["q"][sl][1] * sign
                if roll[k] - meas < -0.08 or roll[k] <= a.close_lim:      # плечо не дошло до команды — упёрлось
                    done[k] = True
                    roll[k] -= a.press
                else:
                    roll[k] -= 0.5 * 0.02
                cmd_u[sl.start + 1] = roll[k] * sign
                cmd_u[sl.start + 4] = -roll[k] * sign
            ctl.upper = cmd_u.copy()
            self.run(0.02)
            if all(done.values()):
                break
        for k, sl, sign in ((0, L, 1), (1, R, -1)):
            cmd_u[sl.start + 1] = roll[k] * sign
            cmd_u[sl.start + 4] = -roll[k] * sign
        ctl.upper = cmd_u.copy()
        self.run(0.6)
        touched = {k: v for k, v in done.items()}
        # подъём: встать (пол) или приподнять руками (стол)
        t1 = self.t
        lift_u = cmd_u.copy()
        lift_u[[15, 22]] += a.lift                          # плечи чуть вверх (−) — оторвать коробку
        lift_u[14] = 0.0                                    # корпус выпрямить
        base_u = cmd_u.copy()

        def up(t):
            k = min(1.0, (t - t1) / 2.0)
            k = k * k * (3 - 2 * k)
            ctl.cmd[3] = h_grab + k * (H.H_STAND - h_grab)
            ctl.upper = base_u + k * (lift_u - base_u)
        self.run(2.5, up)
        held_z = self.box()[2]
        # нести: вперёд, поворот, назад — коробка должна остаться в руках
        for cmd, secs in (([0.3, 0, 0], 2.5), ([0, 0, 0.8], 2.0), ([0.3, 0, 0], 2.0), ([0, 0, 0], 1.5)):
            ctl.cmd[:3] = cmd
            self.run(secs)
        carry_z = self.box()[2]
        return touched, held_z, carry_z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["floor", "table"], default="floor")
    ap.add_argument("--table", type=float, default=0.75)
    ap.add_argument("--h", type=float, default=0.32)
    ap.add_argument("--pitch", type=float, default=-1.0)
    ap.add_argument("--open", type=float, default=0.6)
    ap.add_argument("--elbow", type=float, default=0.6)
    ap.add_argument("--x", type=float, default=0.40)
    ap.add_argument("--y", type=float, default=0.0)
    ap.add_argument("--press", type=float, default=0.15)
    ap.add_argument("--close-lim", type=float, default=-0.15)
    ap.add_argument("--lift", type=float, default=-0.15)
    ap.add_argument("--mass", type=float, default=0.6)
    ap.add_argument("--waist", type=float, default=0.0, help="наклон талии вперёд при захвате (рад)")
    ap.add_argument("--ik", action="store_true", help="руки по обратной кинематике к бокам коробки")
    ap.add_argument("--gap", type=float, default=0.06, help="ik: раскрыть шире коробки на столько с каждой стороны (м)")
    ap.add_argument("--squeeze", type=float, default=0.03, help="ik: сжать уже коробки на столько с каждой стороны (м)")
    ap.add_argument("--zoff", type=float, default=0.0, help="ik: высота ладоней от центра коробки (м)")
    ap.add_argument("--up-s", type=float, default=2.5, help="сколько секунд вставать с коробкой")
    ap.add_argument("--chest", type=float, default=0.0, help="после подъёма прижать коробку: ладони на столько перед тазом (м), 0 — нет")
    ap.add_argument("--chest-z", type=float, default=0.85)
    ap.add_argument("--h-table", type=float, default=0.74, help="высота таза при захвате со стола")
    ap.add_argument("--pre-pitch", type=float, default=-1.3, help="стол: руки вперёд перед захватом (выше столешницы)")
    ap.add_argument("--edge", type=float, default=0.15, help="стол: от переднего края столешницы до центра коробки (м)")
    ap.add_argument("--lift-z", type=float, default=0.08, help="стол: приподнять коробку руками на столько (м)")
    ap.add_argument("--wrist-kp", type=float, default=None, help="жёсткость запястий (у OpenHomie 20)")
    ap.add_argument("--turn-w", type=float, default=0.8, help="стол: скорость разворота с коробкой (рад/с)")
    ap.add_argument("--video")
    a = ap.parse_args()
    lab = Lab(a, a.video)
    try:
        touched, held, carry = lab.go()
        bp = lab.box()
        moved = float(np.hypot(bp[0] - lab.box0[0], bp[1] - lab.box0[1]))
        ok = carry > 0.35 and moved > 0.4                  # коробка в руках и унесена с места (со стола тоже)
        print(f"ИТОГ {vars(a)} | касание {touched} | коробка после подъёма {held:.2f} м, после переноски {carry:.2f} м"
              f" | {'ВЗЯЛ И НЁС' if ok else 'НЕТ'}", flush=True)
    except RuntimeError as e:
        print(f"ИТОГ {vars(a)} | {e}", flush=True)
    finally:
        lab.sim.close()
        os._exit(0)


if __name__ == "__main__":
    main()
