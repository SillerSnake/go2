"""Руки для задания с коробкой: взять коробку с боков двумя руками, нести, протянуть судье и отпустить, когда он
её возьмёт. Прямое управление через rt/arm_sdk — но с уроками 19.11.2026: талия и пальцы НЕ управляются, скорость
ограничена, сторож ArmMonitor работает всё время (при дрожи/рывке/перегреве руки сразу отдаются роботу).

Как «чувствуется» коробка: руки сжимаются медленно; когда ладонь упирается в коробку, сустав перестаёт успевать за
командой (отставание > contact_lag_rad) — это касание, рука останавливается и дожимает на squeeze_m.
Как «чувствуется», что судья взял: он тянет коробку на себя — руки отклоняются от позы больше чем на taken_pull_rad.
"""
import math
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"))
import g1_podcast as p  # noqa: E402

DT = 0.02
ARM = p.LEFT_ARM + p.RIGHT_ARM
# Где можно искать решение для рук при захвате (для левой руки, рад): плечо pitch, roll, yaw, локоть.
# Поворот плеча (yaw) зафиксирован в 0: тогда решение единственное и меняется плавно, когда руки сжимаются
# (с ним 4 сустава на 3 координаты — решение «прыгает» и локоть дёргается).
IK_BOUNDS = np.array([(-1.35, 0.35), (-0.30, 0.65), (0.0, 0.0), (0.20, 1.80)])


def ik(target, start=None):
    """Углы левой руки (pitch, roll, yaw, локоть), чтобы кисть пришла в точку target (м, как в p.arm_points).
    Простой поиск по шаблону — хватает для 4 суставов, считается за миллисекунды."""
    x = np.array(start if start is not None else [-0.6, 0.15, 0.0, 1.0], dtype=float)
    x = np.clip(x, IK_BOUNDS[:, 0], IK_BOUNDS[:, 1])

    def cost(v):
        q = np.zeros(7)
        q[:4] = v
        hand = p.arm_points(q)[2]
        return float(np.sum((hand - target) ** 2))

    best, step = cost(x), 0.2
    while step > 0.002:
        improved = False
        for i in (0, 1, 3):
            for d in (step, -step):
                y = x.copy()
                y[i] = np.clip(y[i] + d, *IK_BOUNDS[i])
                c = cost(y)
                if c < best:
                    x, best, improved = y, c, True
        if not improved:
            step /= 2
    q = np.zeros(7)
    q[:4] = x
    return x, math.sqrt(best), p.arm_points(q)[2]


class BoxArms:
    """Поток 50 Гц: плавно ведёт руки к цели (с ограничением скорости), держит их и проверяет сторожем."""

    def __init__(self, body, cfg):
        self.body, self.cfg = body, cfg
        self.lock = threading.Lock()
        self.rest = None
        self.cmd = self.target = None
        self.weight, self.weight_target = 0.0, 0.0
        self.speed = cfg["arm_move_speed"]
        self.monitor, self.aborted, self.running = None, None, False

    # ---------- поток управления ----------

    def start(self):
        if not p.wait_still(self.body):
            raise RuntimeError("робот не замирает (перестраивает позу) — руки не забираю")
        rest = self.body.arm_state()
        if rest is None:
            raise RuntimeError("робот не присылает положение рук (rt/lowstate)")
        self.rest = rest.copy()
        self.cmd, self.target = rest.copy(), rest.copy()
        self.monitor = p.ArmMonitor(self.body)
        # робот ходит: таз качается на каждом шаге, а когда забираем талию, контроллер равновесия подстраивает позу
        # (~3,5°, замер 24.11) — предел 4° для стоящего робота здесь даёт ложные остановки
        self.monitor.MAX_TILT = math.radians(self.cfg.get("arm_max_tilt_deg", 12))
        self.weight_target, self.running = 1.0, True
        threading.Thread(target=self._loop, daemon=True).start()
        self._wait(lambda: self.weight >= 1.0, self.cfg.get("arm_grab_s", 2.0) + 2)

    def _loop(self):
        next_tick = time.perf_counter()
        while self.running:
            with self.lock:
                ramp = DT / self.cfg.get("arm_grab_s", 2.0)          # плавно забирать/отдавать (24.11: рывок за 0,4 с)
                self.weight += np.clip(self.weight_target - self.weight, -ramp, ramp)
                self.cmd = self.cmd + np.clip(self.target - self.cmd, -self.speed * DT, self.speed * DT)
                cmd, weight = self.cmd.copy(), self.weight
            self.body.send_arm(cmd, weight)
            reason = self.monitor.check(cmd, weight)
            if reason:
                self.emergency(reason)
                return
            if weight == 0.0 and self.weight_target == 0.0:
                self.running = False
                return
            next_tick += DT
            time.sleep(max(0.0, next_tick - time.perf_counter()))

    def emergency(self, reason="аварийная остановка"):
        """Сразу отдать руки роботу (коробка при этом упадёт)."""
        self.aborted = reason
        self.running = False
        for _ in range(5):
            self.body.send_arm(self.cmd if self.cmd is not None else self.body.arm_state(), 0.0)

    def _wait(self, cond, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if self.aborted:
                raise RuntimeError(f"руки: {self.aborted}")
            if cond():
                return True
            time.sleep(0.02)
        return False

    def go(self, target, speed=None, timeout=4.0):
        with self.lock:
            self.target = target.copy()
            self.speed = speed or self.cfg["arm_move_speed"]
        return self._wait(lambda: np.abs(self.cmd[ARM] - self.target[ARM]).max() < 0.01, timeout)

    # ---------- позы ----------

    def pose(self, x, y, z, guess=None):
        """Обе руки симметрично: кисти в точках (x, ±y, z) относительно робота; запястья как в исходной позе."""
        sol, err, _ = ik(np.array([x, y, z]), guess)
        q = self.rest.copy()
        left = self.rest[p.LEFT_ARM].copy()
        left[:4] = sol
        right_conv = (self.rest[p.RIGHT_ARM] * p.MIRROR).copy()
        right_conv[:4] = sol
        q[p.LEFT_ARM] = np.clip(left, p.LEFT_ARM_LIMITS[:, 0] + 0.05, p.LEFT_ARM_LIMITS[:, 1] - 0.05)
        q[p.RIGHT_ARM] = np.clip(right_conv * p.MIRROR, p.RIGHT_ARM_LIMITS[:, 0] + 0.05, p.RIGHT_ARM_LIMITS[:, 1] - 0.05)
        return q, err, sol

    # ---------- задание ----------

    def prepare(self, box_height, box_width):
        """Раскрыть руки шире коробки на её высоте — заранее, пока робот ещё в полушаге от неё."""
        cfg = self.cfg
        if box_height < cfg["floor_box_max_height_m"]:
            raise RuntimeError(f"коробка низко ({box_height:.2f} м) — захват с пола не настроен")
        self.box_z, self.box_half = box_height, box_width / 2
        pre, err, self.guess = self.pose(cfg["arm_reach_m"], self.box_half + 0.10, box_height)
        if err > 0.04:
            raise RuntimeError(f"не дотянуться до коробки на высоте {box_height:.2f} м (ошибка позы {err * 100:.0f} см)")
        self.go(pre, cfg["arm_move_speed"])

    def grasp(self):
        """Сжать руки на коробке (робот уже шагнул к ней с раскрытыми руками) и приподнять. True — взял."""
        cfg = self.cfg
        x, z, half, guess = cfg["arm_reach_m"], self.box_z, self.box_half, self.guess
        # сжимаем по 1 см, каждая рука сама останавливается, когда упрётся в коробку
        self.monitor.MAX_LAG = 0.5                          # упор в коробку — это нормальное отставание
        touched = [False, False]
        y = half + 0.10
        while y > half - 0.06 and not all(touched):
            y -= 0.01
            q, _, guess = self.pose(x, y, z, guess)
            with self.lock:
                for k, joints in enumerate((p.LEFT_ARM, p.RIGHT_ARM)):
                    if not touched[k]:
                        self.target[joints] = q[joints]
                self.speed = cfg["grasp_close_speed"]
            self._wait(lambda: np.abs(self.cmd[ARM] - self.target[ARM]).max() < 0.005, 1.5)
            time.sleep(0.08)
            lag = np.abs(self.body.full["q"] - self.cmd)
            for k, joints in enumerate((p.LEFT_ARM, p.RIGHT_ARM)):
                if not touched[k] and lag[joints[:4]].max() > cfg["contact_lag_rad"]:
                    touched[k] = True
                    hold, _, _ = self.pose(x, y - cfg["squeeze_m"], z, guess)   # дожать на squeeze_m
                    with self.lock:
                        self.target[joints] = hold[joints]
        if not all(touched):
            self.open_and_rest()
            return False
        self.hold_y = y - cfg["squeeze_m"]
        carry, _, _ = self.pose(cfg["carry_reach_m"], self.hold_y, z + cfg["carry_lift_m"], guess)
        self.go(carry, 0.5)
        self.carry_z = z + cfg["carry_lift_m"]
        return True

    def present(self):
        """Протянуть коробку вперёд (судье) на уровне груди."""
        q, _, _ = self.pose(self.cfg["present_reach_m"], self.hold_y, max(self.carry_z, 0.85))
        self.go(q, 0.5)
        time.sleep(0.4)
        self.present_q = self.body.full["q"].copy()

    def wait_taken(self, timeout):
        """Ждать, пока судья потянет коробку на себя (руки отклонятся от позы). True — взял."""
        end = time.time() + timeout
        while time.time() < end:
            if self.aborted:
                raise RuntimeError(f"руки: {self.aborted}")
            pull = np.abs(self.body.full["q"][ARM] - self.present_q[ARM]).max()
            if pull > self.cfg["taken_pull_rad"]:
                return True
            time.sleep(0.02)
        return False

    def open_and_rest(self):
        """Развести руки (отпустить коробку), вернуть в исходную позу и отдать управление роботу."""
        if self.aborted or not self.running:
            return
        y = getattr(self, "hold_y", 0.15) + 0.10
        q, _, _ = self.pose(self.cfg["present_reach_m"], y, getattr(self, "carry_z", 0.9))
        with self.lock:
            for joints in (p.LEFT_ARM, p.RIGHT_ARM):           # разводим только плечи (roll/yaw), не дёргая коробку
                self.target[joints[1:3]] = q[joints[1:3]]
            self.speed = 0.8
        self._wait(lambda: np.abs(self.cmd[ARM] - self.target[ARM]).max() < 0.01, 2)
        self.go(self.rest, 0.8)
        self.monitor.MAX_LAG = p.ArmMonitor.MAX_LAG
        with self.lock:
            self.weight_target = 0.0
        self._wait(lambda: not self.running, self.cfg.get("arm_grab_s", 2.0) + 2)
