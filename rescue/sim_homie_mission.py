"""Миссия чемпионата в симуляции целиком на OpenHomie (ходьба/присед — сеть, руки — наши), без Unitree:
старт → найти коробку камерой → подойти → взять (со стола или с пола) → вернуться на старт → отдать человеку.

Положение робота программа знает так же, как будет на настоящем роботе: курс — по гироскопу (IMU), путь —
по командам скорости × поправка (одометрии у G1 под нашим управлением нет). Истинное положение из симуляции
используется только для отчёта.

  python rescue/sim_homie_mission.py --mode table --bx 1.6 --by 0.5
  python rescue/sim_homie_mission.py --mode floor --bx 1.4 --by -0.6 --video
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
import fetch as F  # noqa: E402
import homie_grab_lab as G  # noqa: E402
import homie_walk as H  # noqa: E402
import sim_g1  # noqa: E402

SPEED_GAIN = 0.85         # (старое, для справки) средняя фактическая скорость / команда
# 03.12 замер в симуляции (OpenHomie, руки опущены): вперёд 0,22 → 0,15 м/с (×0,70), 0,30 → 0,31 (×1,05),
# 0,45 → 0,45 (×0,99); вбок ×0,83; разгон и докат после остановки 6–14 см — запаздывание ~0,3 с
GAIN_Y, TAU_V = 0.83, 0.3
STEP_FIRST, STEP_V, STEP_COAST = 0.171, 0.315, 0.073     # калибровка шага 0,30 м/с (см. step_dist)
HEAD_K = 3.0              # держание курса на шаге: wz = −K·ошибка курса
UP_STEP_D, UP_STEP_T = [0.0, 0.246, 0.314, 0.427], [0.0, 0.8, 1.2, 1.6]   # шаг с поднятыми руками: м ← с
SIDE_TOL, SIDE_V, SIDE_COAST_S = 0.05, 0.18, 0.25   # стол: шаг вбок 0,22 м/с ≈ 0,18 м/с, докат ≈ 0,25 с хода
ACC_V, ACC_W = float(os.environ.get("ACC_V", 0.3)), float(os.environ.get("ACC_W", 0.8))  # с коробкой: м/с² и рад/с² — предел изменения команды (плавно)
BACK_GAIN = 0.50          # назад с коробкой: ~половина команды (03.12, замер в симуляции)
PULL_X = 0.36             # м: с коробкой у тела (центр перед тазом) — для разворота и ходьбы
BACK_OFF = 0.35           # м: стол — отойти назад с коробкой (уже у тела) перед разворотом
TABLE_STOP = float(os.environ.get("TABLE_STOP", 0.06))        # м: стол — остановиться дальше места захвата на столько (см. run_mission)
COAST_X = 0.05            # м: докат вперёд после остановки (замер 6 см на 0,22 м/с)
STEP_DRIFT_Y = 0.08       # м на метр: шаг сети уводит влево даже с держанием курса (замер 03.12: 4–5 см на 0,6 м)
CARRY_V, CARRY_W = 0.30, 0.7   # с коробкой: вперёд не быстрее 0,30 (рывки выбивают коробку); поворот медленнее 0,7 сеть почти не делает
FLOOR_VIEW = 0.60         # м: откуда замерять коробку на полу (ближе ~0,92 м от таза её обрезает низ кадра)


def gain_x(v):
    return float(np.interp(abs(v), [0.10, 0.22, 0.30, 1.0], [0.3, 0.70, 1.0, 1.0]))


MIN_V = 0.22              # м/с: меньше сеть не шагает (замер: 0,09 — стоит)
TOL = 0.04                # м: точность подхода (сеть шагает на месте — точнее не встать)
GRAB_X = {"table": 0.37, "floor": 0.40}   # где должен оказаться центр коробки перед тазом (подбор homie_sweep)


def clip(x, lo, hi):
    return max(lo, min(hi, x))


class Mission(G.Lab):
    def __init__(self, args, video=None):
        args.drop = (-0.5, 0.0, 1.6)                     # «человек» на старте (зелёная фигура позади робота)
        super().__init__(args, video)
        self.est = np.zeros(3)                       # оценка робота: x, y (мир), курс
        self.last_box_w = None
        self.v_est = np.zeros(2)                     # оценка скорости (вперёд, вбок), м/с
        self.t_start = None
        with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["box_hsv"] = [[[5, 120, 80], [25, 255, 255]]]   # оранжевая коробка симуляции
        self.eyes = F.Eyes(self.sim, cfg)
        # идти с опущенными руками: в стойке сети предплечья торчат вперёд на высоте столешницы (ладони 0,28 м
        # впереди, 0,84 м над полом) и толкают коробку при подходе; так ладони 0,14 м впереди и 0,64 м — под столом
        self.ctl.upper = G.arms29(self.ctl.upper, 0.0, 0.15, 1.0)
        self.walk_upper = self.ctl.upper.copy()        # go_ik вернёт руки в это положение после передачи

    # ---------- одометрия «как на роботе» ----------

    def tick(self, secs):
        n = int(round(secs / 0.02))
        for _ in range(n):
            self.ctl.step()
            self.sim.advance(0.02)
            self.t += 0.02
            yaw = self.sim.full["rpy"][2]
            # скорость по команде с запаздыванием (разгон и докат после остановки ~0,3 с)
            gx = gain_x(self.ctl.cmd[0]) if self.ctl.cmd[0] >= 0 else BACK_GAIN
            want = np.array([self.ctl.cmd[0] * gx, self.ctl.cmd[1] * GAIN_Y])
            self.v_est += (want - self.v_est) * 0.02 / TAU_V
            vx, vy = self.v_est
            self.est[0] += (vx * math.cos(yaw) - vy * math.sin(yaw)) * 0.02
            self.est[1] += (vx * math.sin(yaw) + vy * math.cos(yaw)) * 0.02
            self.est[2] = yaw
            if self.sim.d.qpos[2] < 0.15 or abs(self.sim.full["rpy"][1]) > 1.0:
                raise RuntimeError("упал")
        self.watch_box()

    def box_dist(self):
        return float(np.hypot(*(np.array(self.box()[:2]) - self.sim.d.qpos[:2])))

    def carried(self):
        """Коробка в руках: рядом с тазом (< 0,6 м по горизонтали) и не на полу. Высота сама по себе не годится —
        на столе коробка и так на 0,85 м."""
        return self.box_dist() < 0.6 and self.box()[2] > 0.3

    def watch_box(self):
        """Печать момента, когда коробка выпала из рук (для разбора)."""
        c = self.carried()
        if getattr(self, "was_carried", False) and not c:
            print(f"   !!! коробка выпала: t {self.t:.1f}, этап «{self.sim.caption}», команда "
                  f"{np.round(self.ctl.cmd[:3], 2)}", flush=True)
        self.was_carried = c

    def caption(self, text):
        self.sim.caption = text
        print(f"\n== {text} ({self.t:.1f} с)", flush=True)

    def look(self, allow_cut=False):
        s = self.eyes.look("box")
        if self.eyes.view is not None:
            self.sim.overlay = self.eyes.view
        if s is not None and getattr(s, "cut", False) and not allow_cut:
            return None                              # коробка обрезана краем кадра — центр неверен, не верить
        return s

    # ---------- этапы ----------

    def search(self, timeout=30.0):
        t0 = self.t
        while self.t - t0 < timeout:
            s = self.look()
            if s is not None:
                self.ctl.cmd[:3] = 0.0
                return s
            self.ctl.cmd[:3] = [0.0, 0.0, 0.7]
            self.tick(0.1)
        raise RuntimeError("коробка не найдена")

    def approach(self, goal, timeout=40.0, tol_x=TOL, tol_y=TOL, allow_cut=False):
        """Подойти, пока коробка видна; потом вслепую по оценке. Возврат — оценка положения коробки (мир)."""
        t0, box_w, lost = self.t, None, 0
        while self.t - t0 < timeout:
            s = self.look(allow_cut)
            if s is not None:
                lost = 0
                c, sn = math.cos(self.est[2]), math.sin(self.est[2])
                box_w = self.est[:2] + np.array([c * s.x - sn * s.y, sn * s.x + c * s.y])
            else:
                lost += 1
                if box_w is None:
                    self.ctl.cmd[:3] = 0.0
                    self.tick(0.1)
                    continue
            # где коробка относительно робота: видна — прямо по камере (точнее счётчика пути), нет — по оценке
            if s is not None:
                rx, ry = s.x, s.y
            else:
                d = box_w - self.est[:2]
                c, sn = math.cos(self.est[2]), math.sin(self.est[2])
                rx, ry = c * d[0] + sn * d[1], -sn * d[0] + c * d[1]
            ex, bearing = rx - goal, math.atan2(ry, rx)
            if int(self.t * 10) % 20 == 0:
                tb = np.array(self.box()[:2]) - self.sim.d.qpos[:2]
                y = self.sim.full["rpy"][2]
                print(f"   t {self.t:5.1f} оценка: коробка впереди {rx:+.2f} сбоку {ry:+.2f} | истинно "
                      f"{math.cos(y) * tb[0] + math.sin(y) * tb[1]:+.2f} {-math.sin(y) * tb[0] + math.cos(y) * tb[1]:+.2f}"
                      f" | {'вижу' if s is not None else 'не вижу'}", flush=True)
            # вперёд робот докатывается ~5 см после остановки — останавливаться на столько раньше
            if (abs(ex) < tol_x or 0.0 < ex < COAST_X) and abs(ry) < tol_y:
                self.ctl.cmd[:3] = 0.0
                self.tick(0.8)                           # шаги на месте затухают
                return box_w
            vx = clip(0.9 * ex, -0.2, 0.45) * max(0.0, math.cos(2 * bearing))
            vy = clip(1.0 * ry, -0.2, 0.2) if rx < goal + 0.5 else 0.0
            # маленькие команды сеть не выполняет (стоит на месте) — не меньше MIN_V, пока не в допуске
            if abs(ex) >= tol_x and not 0.0 < ex < COAST_X:
                vx = math.copysign(max(abs(vx), MIN_V), ex)
            else:
                vx = 0.0
            if abs(ry) >= tol_y and rx < goal + 0.5:
                vy = math.copysign(max(abs(vy), MIN_V), ry)
            self.last_box_w = box_w
            self.ctl.cmd[:3] = [vx, vy, clip(1.5 * bearing, -0.6, 0.6) if rx > goal + 0.3 else 0.0]
            if os.environ.get("MIS_DEBUG"):
                print(f"   dbg t {self.t:5.1f} rx {rx:+.2f} ry {ry:+.2f} cmd {np.round(self.ctl.cmd[:3], 2)} "
                      f"{'вижу' if s is not None else 'нет'}", flush=True)
            self.tick(0.1)
        raise RuntimeError("не удалось подойти")

    def pull_in(self):
        """С коробкой отошли от стола — подтянуть её к себе (центр в PULL_X м перед тазом, та же высота): на
        вытянутых руках коробка при развороте выпадает (03.12). Сжатие то же, что при захвате."""
        bz = self.box()[2]
        px, py = self.sim.d.qpos[:2]
        yaw = self.sim.full["rpy"][2]
        c = (px + PULL_X * math.cos(yaw), py + PULL_X * math.sin(yaw))
        u, err = G.ik_both(self.sim, self.sim.full["q"], c, G.BOX[1] / 2 - self.a.squeeze, bz)
        u[12:15] = self.ctl.upper[12:15]
        u0 = self.ctl.upper.copy()
        t1 = self.t
        while self.t - t1 < 1.8:
            k = min(1.0, (self.t - t1) / 1.5)
            k = k * k * (3 - 2 * k)
            self.ctl.upper = u0 + k * (u - u0)
            self.tick(0.1)
        print(f"   подтянул коробку: {self.rel_box()[0]:.2f} м перед тазом (IK {err * 100:.0f} см)", flush=True)

    def step_up(self, dist):
        """Стол, руки подняты: один шаг вперёд на dist м на 0,30 м/с с держанием курса. Калибровка 03.12 (симуляция):
        0,8 с → 0,25 м, 1,2 с → 0,31, 1,6 с → 0,43 (вместе с докатом). Меньше 0,12 м — не шагать."""
        if dist < 0.12:
            return
        secs = float(np.interp(dist, UP_STEP_D, UP_STEP_T)) if dist <= UP_STEP_D[-1] else             UP_STEP_T[-1] + (dist - UP_STEP_D[-1]) / 0.29
        y0 = self.est[2]
        t_end = self.t + secs
        while t_end - self.t > 0.01:
            err = (self.est[2] - y0 + math.pi) % (2 * math.pi) - math.pi
            self.ctl.cmd[:3] = [0.30, 0.0, clip(-HEAD_K * err, -0.4, 0.4)]
            self.tick(min(0.1, t_end - self.t))
        self.ctl.cmd[:3] = 0.0
        self.tick(1.5)

    def step_dist(self, dist):
        """Пройти вперёд dist м одним шагом по калибровке (0,30 м/с: за 1-ю секунду 0,17 м, дальше 0,315 м/с,
        докат после остановки 0,07 м — замер 03.12 в симуляции; на роботе откалибровать так же)."""
        if dist < 0.05:
            return
        secs = 1.0 + (dist - STEP_FIRST - STEP_COAST) / STEP_V if dist > STEP_FIRST + STEP_COAST else             max(0.5, dist / (STEP_FIRST + STEP_COAST))
        p0, y0 = self.sim.d.qpos[:2].copy(), self.sim.full["rpy"][2]
        # держать курс по IMU (без этого сеть уводит на 3–5° и 6–7 см влево за 0,6 м)
        t_end = self.t + secs
        while t_end - self.t > 0.01:                     # tick меньше 0,01 с округляется в 0 шагов
            err = (self.est[2] - y0 + math.pi) % (2 * math.pi) - math.pi
            self.ctl.cmd[:3] = [0.30, 0.0, clip(-HEAD_K * err, -0.4, 0.4)]
            self.tick(min(0.1, t_end - self.t))
        self.ctl.cmd[:3] = 0.0
        self.tick(1.0)
        dp = self.sim.d.qpos[:2] - p0
        y1 = self.sim.full["rpy"][2]
        print(f"   шаг: истинно вперёд {math.cos(y0) * dp[0] + math.sin(y0) * dp[1]:+.3f} вбок "
              f"{-math.sin(y0) * dp[0] + math.cos(y0) * dp[1]:+.3f} м, курс {math.degrees(y1 - y0):+.1f}°", flush=True)

    def go_home(self, timeout=40.0):
        """Вернуться в (0, 0) по оценке: повернуться к старту и идти; в конце — лицом к человеку на старте."""
        t0 = self.t
        while self.t - t0 < timeout:
            d = -self.est[:2]
            dist = float(np.hypot(*d))
            head = math.atan2(d[1], d[0])
            err = (head - self.est[2] + math.pi) % (2 * math.pi) - math.pi
            if dist < 0.10:
                break
            self.ctl.cmd[:3] = [clip(0.8 * dist, 0.0, 0.45) * max(0.0, math.cos(err)) if abs(err) < 0.6 else 0.0,
                                0.0, clip(1.5 * err, -0.7, 0.7)]
            self.tick(0.1)
        self.ctl.cmd[:3] = 0.0
        self.tick(1.0)

    def smooth_cmd(self, vx, vy, wz):
        """С коробкой — без рывков: команда меняется не быстрее ACC_V м/с² и ACC_W рад/с² (резкий старт/стоп
        поворота выбивает коробку из «варежек» — 03.12)."""
        c = self.ctl.cmd
        c[0] += clip(vx - c[0], -ACC_V * 0.1, ACC_V * 0.1)
        c[1] += clip(vy - c[1], -ACC_V * 0.1, ACC_V * 0.1)
        c[2] += clip(wz - c[2], -ACC_W * 0.1, ACC_W * 0.1)

    def go_to_person(self, dist=0.75, timeout=40.0):
        """Развернуться (в сторону старта по счёту пути — короче поворот), найти человека камерой и подойти на dist.
        С коробкой: команды плавные (smooth_cmd)."""
        t0, last = self.t, None
        d0 = -self.est[:2]
        turn = math.copysign(CARRY_W, (math.atan2(d0[1], d0[0]) - self.est[2] + math.pi) % (2 * math.pi) - math.pi)
        while self.t - t0 < timeout:
            s = self.eyes.look("drop")
            if self.eyes.view is not None:
                self.sim.overlay = self.eyes.view
            if s is None:
                if last is not None and self.t - last < 1.0:
                    self.tick(0.1)
                    continue
                self.smooth_cmd(0.0, 0.0, turn)              # искать поворотом в сторону старта
                self.tick(0.1)
                continue
            last = self.t
            x, y = s.near if hasattr(s, "near") and s.near else s.x, s.y
            if os.environ.get("MIS_DEBUG"):
                print(f"   dbg человек t {self.t:5.1f} x {x:+.2f} y {y:+.2f} | таз {np.round(self.sim.d.qpos[:2], 2)}", flush=True)
            bearing = math.atan2(y, x)
            ex = x - dist
            if abs(ex) < 0.08 and abs(bearing) < 0.15:
                break
            vx = clip(0.8 * ex, -0.2, CARRY_V) * max(0.0, math.cos(2 * bearing))
            if abs(ex) >= 0.08 and abs(bearing) < 0.5:
                vx = math.copysign(max(abs(vx), MIN_V), ex)
            self.smooth_cmd(vx, 0.0, clip(1.5 * bearing, -CARRY_W, CARRY_W))
            self.tick(0.1)
        while np.abs(self.ctl.cmd[:3]).max() > 1e-3:          # плавная остановка
            self.smooth_cmd(0.0, 0.0, 0.0)
            self.tick(0.1)
        self.tick(1.0)

    def give(self):
        """Отдать: человек тянет коробку → разжать руки (в симуляции — через 2 с), опустить руки."""
        self.tick(2.0)
        u = self.ctl.upper.copy()
        u[G.L.start + 1] += 0.35
        u[G.R.start + 1] -= 0.35
        self.ctl.upper = u
        self.tick(1.0)
        self.ctl.upper = self.rest_upper.copy()
        self.tick(1.5)

    def run_mission(self):
        a = self.a
        self.tick(1.0)
        self.caption("поиск коробки")
        s = self.search()
        print("   вижу:", s, flush=True)
        self.caption("подход")
        rel = None
        if a.mode == "floor":
            # пол: вблизи коробка уходит из кадра вниз, а счёт пути вслепую ошибается на ~10 см. Поэтому:
            # встать в FLOOR_VIEW от места захвата, пока коробка видна целиком, замерить камерой (медиана),
            # и одним шагом известной длины (калибровка step_dist) подойти.
            box_w = self.approach(GRAB_X[a.mode] + FLOOR_VIEW, tol_x=0.10, tol_y=0.05)   # точно — потом, по замеру
            seen = []
            for _ in range(10):
                s2 = self.look()
                if s2 is not None:
                    seen.append((s2.x, s2.y))
                self.tick(0.1)
            if len(seen) >= 3:
                sx, sy = np.median(np.array(seen), axis=0)
            else:                                        # не видно целиком — по оценке пути
                d = box_w - self.est[:2]
                c, sn = math.cos(self.est[2]), math.sin(self.est[2])
                sx, sy = c * d[0] + sn * d[1], -sn * d[0] + c * d[1]
            dist = sx - GRAB_X[a.mode]
            print(f"   замер с {sx:.2f} м (сбоку {sy:+.2f}, кадров {len(seen)}) → шаг вперёд {dist:.2f} м, "
                  f"истинно коробка {np.round(self.box()[:2], 2)}", flush=True)
            self.step_dist(dist)
            rel = np.array([sx - dist, sy - STEP_DRIFT_Y * dist])
        if rel is None:
            # стол: руки поднять за ~0,3 м до стола (у стола «варежки» цепляют столешницу и отталкивают робота),
            # последние 0,3 м — с руками над коробкой
            self.approach(GRAB_X[a.mode] + 0.30, tol_x=0.08, tol_y=0.05)
            self.caption("руки вверх (до стола)")
            self.ctl.cmd[:3] = 0.0
            self.raise_arms()
            self.caption("подход к столу")
            # с поднятыми руками центр масс впереди: на 0,22 м/с робот начинает падать вперёд и «бежит» (0,77 м
            # вместо 0,2 — 03.12, влетал тазом под столешницу). Поэтому: замер камерой и ОДИН шаг на 0,30 м/с
            # по калибровке с поднятыми руками (step_up), дальше — без шагов, только уточнить камерой.
            seen = []
            for _ in range(10):
                s2 = self.look(allow_cut=True)
                if s2 is not None:
                    seen.append((s2.x, s2.y))
                self.tick(0.1)
            if len(seen) >= 3:
                sx, sy = np.median(np.array(seen), axis=0)
            else:
                d = box_w0 - self.est[:2] if (box_w0 := self.last_box_w) is not None else np.array([GRAB_X[a.mode] + 0.3, 0])
                c, sn = math.cos(self.est[2]), math.sin(self.est[2])
                sx, sy = c * d[0] + sn * d[1], -sn * d[0] + c * d[1]
            dist = sx - GRAB_X[a.mode]
            print(f"   у стола: коробка {sx:.2f} м (сбоку {sy:+.2f}, кадров {len(seen)}) → шаг {dist:.2f} м", flush=True)
            self.step_up(dist)
            rel = np.array([sx - dist, sy])
        self.caption("захват " + ("со стола" if a.mode == "table" else "с пола"))
        px, py = self.sim.d.qpos[:2]
        yaw = self.sim.full["rpy"][2]
        cw, sw = math.cos(yaw), math.sin(yaw)
        box_sim = (px + cw * rel[0] - sw * rel[1], py + sw * rel[0] + cw * rel[1])
        # уточнить камерой с места и довести короткими шагами (на столе коробку видно и вблизи;
        # на полу у ног — нет, тогда остаётся оценка по пути)
        goal = GRAB_X[a.mode]
        seen = []
        for attempt in range(4):
            seen = []
            for _ in range(8):
                s2 = self.look(allow_cut=a.mode == "table")   # стол: центр — по верхней грани, она видна целиком
                if s2 is not None:
                    seen.append((s2.x, s2.y))
                self.tick(0.1)
            if len(seen) < 3:
                s_raw = self.eyes.look("box")
                print(f"   доводка: коробку не видно целиком ({len(seen)} кадров; камера: {s_raw}, "
                      f"обрезана {getattr(s_raw, 'cut', None)})", flush=True)
                break
            sx, sy = np.median(np.array(seen), axis=0)
            if a.mode == "table":
                # стол: вперёд/назад с поднятыми руками короткие шаги опасны (робот «бежит»); вбок — можно.
                # Шаг вперёд уводит вбок на 5–10 см, а коробка не по центру выпадает (03.12) — один шаг вбок.
                if abs(sy) > SIDE_TOL and attempt == 0:
                    secs = max(0.3, abs(sy) / SIDE_V - SIDE_COAST_S)
                    print(f"   стол: коробка сбоку {sy:+.2f} → шаг вбок {secs:.1f} с", flush=True)
                    self.ctl.cmd[:3] = [0.0, math.copysign(MIN_V, sy), 0.0]
                    self.tick(secs)
                    self.ctl.cmd[:3] = 0.0
                    self.tick(1.2)
                    continue
                break
            if abs(sx - goal) < TOL and abs(sy) < TOL or attempt == 3:
                break
            print(f"   доводка: коробка впереди {sx:.2f} сбоку {sy:+.2f} → шаг", flush=True)
            ex, ey = sx - goal, sy
            secs = max(0.6, max(abs(ex), abs(ey)) / (MIN_V * gain_x(MIN_V)))   # короче 0,6 с сеть шаг не делает
            self.ctl.cmd[:3] = [math.copysign(MIN_V, ex) if abs(ex) >= TOL else 0.0,
                                math.copysign(MIN_V, ey) if abs(ey) >= TOL else 0.0, 0.0]
            self.tick(secs)
            self.ctl.cmd[:3] = 0.0
            self.tick(0.8)
        if len(seen) >= 3:
            sx, sy = np.median(np.array(seen), axis=0)
            ax, ay, ayaw = self.sim.anchor                 # система робота камеры (таз)
            box_sim = (ax + math.cos(ayaw) * sx - math.sin(ayaw) * sy, ay + math.sin(ayaw) * sx + math.cos(ayaw) * sy)
            print(f"   уточнил камерой ({len(seen)} кадров): впереди {sx:.2f} сбоку {sy:+.2f}", flush=True)
        print(f"   беру по {np.round(box_sim, 2)}, истинно {np.round(self.box()[:2], 2)}", flush=True)
        _, held, _ = self.go_ik(box_xy=box_sim, carry=False)
        if a.mode == "table":                            # отойти: если коробка осталась на столе — видно сразу
            # отойти так, чтобы коробка целиком вышла из-за стола до разворота (иначе при повороте задевает
            # столешницу и выворачивается из рук — 03.12): по счёту пути, BACK_OFF м
            self.caption("отойти от стола")
            p0 = self.est[:2].copy()
            q0 = self.sim.d.qpos[:2].copy()
            t_b = self.t
            while np.hypot(*(self.est[:2] - p0)) < BACK_OFF and self.t - t_b < 8.0:
                self.ctl.cmd[:3] = [-0.30, 0.0, 0.0]
                self.tick(0.1)
                if os.environ.get("MIS_DEBUG") and int(round((self.t - t_b) * 10)) % 5 == 0:
                    cs = sorted(c for c in self.sim.contacts() if ("world" in c and not any("ankle" in x for x in c)) or "box" in c)
                    print(f"   dbg назад t {self.t:.1f} таз {np.round(self.sim.d.qpos[:3], 2)} касания {cs}", flush=True)
            self.ctl.cmd[:3] = 0.0
            self.tick(1.0)
            print(f"   отошёл: по счёту {np.hypot(*(self.est[:2] - p0)):.2f} м, истинно "
                  f"{np.hypot(*(self.sim.d.qpos[:2] - q0)):.2f} м, коробка "
                  f"{self.rel_box()[0]:.2f} м перед тазом", flush=True)
        if not self.carried():
            raise RuntimeError(f"коробку не взял (до таза {self.box_dist():.2f} м, высота {self.box()[2]:.2f} м)")
        self.caption("на старт с коробкой: найти человека")
        self.go_to_person()
        self.caption("передача человеку")
        box_before = self.carried()
        self.give()
        return box_before


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["table", "floor"], default="table")
    ap.add_argument("--bx", type=float, default=1.6)
    ap.add_argument("--by", type=float, default=0.5)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--mass", type=float, default=0.6)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--pre-pitch", type=float, default=-1.3)
    ap.add_argument("--zoff", type=float, default=None)
    ap.add_argument("--squeeze", type=float, default=None)
    ap.add_argument("--lift-z", type=float, default=0.22)
    a0 = ap.parse_args()
    floor = a0.mode == "floor"
    # пол, кисти-заглушки (03.12, homie_sweep 11/12): присед до 0,30, наклон 0,5, брать за верх боков (+0,07 м) —
    # ниже «варежки» упираются в пол и роняют робота вперёд
    lab_args = argparse.Namespace(mode=a0.mode, table=0.75, h=0.30, h_table=0.74, waist=0.5 if floor else 0.0,
                                  x=a0.bx, y=a0.by, mass=a0.mass, ik=True, gap=0.06, squeeze=a0.squeeze if a0.squeeze is not None else (0.04 if floor else 0.05),
                                  wrist_kp=60.0, turn_w=0.8,   # 03.12 кисти-заглушки, касание пятном: пол 6/6, стол 6/6 (homie_sweep)
                                  zoff=a0.zoff if a0.zoff is not None else (0.07 if floor else 0.0), up_s=2.5,
                                  chest=0.0, chest_z=0.85, lift_z=a0.lift_z, pitch=-1.0, open=0.6, elbow=0.6, press=0.15,
                                  close_lim=-0.15, lift=-0.15, camera=True, box_yaw=a0.yaw, edge=0.15, pre_pitch=a0.pre_pitch)
    video = os.path.join(sim_g1.VIDEO_DIR, f"homie_{a0.mode}_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4") if a0.video else None
    m = Mission(lab_args, video)
    ok, note = False, ""
    try:
        held = m.run_mission()
        home = float(np.hypot(*m.sim.d.qpos[:2]))
        # человек стоит на старте (зелёная колонна в args.drop); робот должен встать перед ним (go_to_person: 0,75 м
        # до ближней поверхности ≈ 0,93 м до центра) — считаем по расстоянию до человека, а не до точки старта
        to_person = float(np.hypot(m.sim.d.qpos[0] - m.a.drop[0], m.sim.d.qpos[1] - m.a.drop[1]))
        ok = held and to_person < 1.2
        note = (f"коробка {'в руках' if held else 'НЕ в руках'} у человека, до человека {to_person:.2f} м "
                f"(от старта {home:.2f} м)")
    except RuntimeError as e:
        note = str(e)
    print(f"\nИТОГ {a0.mode} коробка ({a0.bx}, {a0.by}): {'УСПЕХ' if ok else 'НЕТ'} — {note}; время {m.t:.0f} с"
          + (f"\nВидео: {video}" if video else ""), flush=True)
    m.sim.close()
    os._exit(0)


if __name__ == "__main__":
    main()
