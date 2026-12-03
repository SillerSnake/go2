"""Задание с коробкой на виртуальном G1: проверка логики и времени без робота.
Виртуальный зал: робот, коробка на подставке, судья. Ходьба — по командам (с ограничением ускорения, как у G1),
«камера» видит то, что попадает в угол обзора, с шумом. Руки — настоящий код захвата (arms.py) на виртуальном теле:
ладони упираются в коробку (так робот «чувствует» её), судья через 1,5 с тянет коробку на себя.

Запуск: venv/Scripts/python rescue/sim_mission.py            (случайная расстановка)
        venv/Scripts/python rescue/sim_mission.py --runs 5   (несколько заездов — среднее время)
"""
import argparse
import json
import math
import os
import random
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import g1_podcast as p  # noqa: E402
import mission as m  # noqa: E402
import vision  # noqa: E402
from arms import BoxArms  # noqa: E402


class World:
    def __init__(self, seed):
        rnd = random.Random(seed)
        self.x = self.y = 0.0
        self.yaw = rnd.uniform(-math.pi, math.pi)
        self.vx = self.vy = self.vyaw = 0.0
        a = rnd.uniform(-math.pi, math.pi)
        self.box = (3.0 * math.cos(a), 3.0 * math.sin(a), 0.80)          # коробка на подставке 3 м от старта
        b = a + rnd.uniform(1.5, 3.0)
        self.judge = (4.0 * math.cos(b), 4.0 * math.sin(b))
        self.carrying, self.presenting_since = False, None
        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_until = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        dt = 0.02
        while True:
            vx, vy, vyaw = self.cmd if time.time() < self.cmd_until else (0.0, 0.0, 0.0)
            acc = 1.0 * dt                                                 # ~1 м/с² — разгон и торможение
            self.vx += max(-acc, min(acc, vx - self.vx))
            self.vy += max(-acc, min(acc, vy - self.vy))
            self.vyaw += max(-3 * acc, min(3 * acc, vyaw - self.vyaw))
            self.yaw += self.vyaw * dt
            self.x += (self.vx * math.cos(self.yaw) - self.vy * math.sin(self.yaw)) * dt
            self.y += (self.vx * math.sin(self.yaw) + self.vy * math.cos(self.yaw)) * dt
            time.sleep(dt)

    def see(self, target, height=None):
        dx, dy = target[0] - self.x, target[1] - self.y
        dist = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx) - self.yaw
        bearing = math.atan2(math.sin(bearing), math.cos(bearing))
        if abs(bearing) > math.radians(34) or dist > 7:
            return None
        if height is not None and dist < 0.55:                             # вблизи коробка уходит из кадра вниз
            return None
        noise = 1 + random.gauss(0, 0.03)
        return vision.Detection(bearing + random.gauss(0, 0.01), dist * noise, height, (0, 0, 10, 10), 1.0)


class FakeLoco:
    def __init__(self, world):
        self.world, self.mode = world, "стоит/ходит (виртуальный)"

    def move(self, vx, vy, vyaw):
        self.world.cmd, self.world.cmd_until = (vx, vy, vyaw), time.time() + 1.0

    def stop(self):
        self.world.cmd = (0.0, 0.0, 0.0)


class VirtualArmsBody:
    """Руки виртуального G1: догоняют команду; ладони упираются в коробку, если она между ними."""

    def __init__(self, world, cfg):
        self.world, self.cfg = world, cfg
        self.rest = np.zeros(29)
        self.rest[p.LEFT_ARM] = [0.10, 0.03, 0.01, 1.49, -0.14, 0.05, 0.18]
        self.rest[p.RIGHT_ARM] = [0.11, -0.02, -0.13, 1.27, 0.03, 0.23, -0.30]
        self.q, self.cmd, self.weight, self.pull = self.rest.copy(), self.rest.copy(), 0.0, 0.0
        self.full, self.log, self.hold_waist = None, None, False
        self._update(np.zeros(29))
        threading.Thread(target=self._physics, daemon=True).start()

    def _update(self, dq):
        q = self.q.copy()
        q[p.LEFT_ARM[0]] -= self.pull
        q[p.RIGHT_ARM[0]] -= self.pull
        self.full = {"q": q, "dq": dq, "tau": np.zeros(29), "temp": np.full(29, 45.0), "rpy": np.zeros(3),
                     "time": time.time()}

    def _box_between_hands(self):
        w = self.world
        bx, by, _ = w.box
        return w.carrying or math.hypot(bx - w.x, by - w.y) < self.cfg["grasp_dist_m"] + 0.15

    def _physics(self):
        half = self.cfg["box_width_m"] / 2
        while True:
            target = self.rest + self.weight * (self.cmd - self.rest)
            new = self.q + (target - self.q) * 0.2
            if self._box_between_hands():
                for joints, mirror in ((p.LEFT_ARM, 1), (p.RIGHT_ARM, p.MIRROR)):
                    hand = p.arm_points(new[joints] * mirror)[2]
                    if hand[0] > 0.2 and hand[1] < half:                    # ладонь дошла до стенки коробки:
                        new[joints[1]] = self.q[joints[1]]                  # внутрь дальше не идёт, поднять можно
                        self.world.carrying = True
            w = self.world
            if w.presenting_since and time.time() - w.presenting_since > 1.5:
                self.pull = min(0.12, self.pull + 0.01)                     # судья тянет коробку на себя
            dq = (new - self.q) / 0.01
            self.q = new
            self._update(dq)
            time.sleep(0.01)

    def arm_state(self):
        return self.full["q"].copy()

    def hand_state(self, side):
        return None

    def send_arm(self, q, weight):
        self.cmd, self.weight = np.array(q, dtype=float), float(weight)

    def send_hand(self, side, q, release=False):
        pass


class SimMission(m.Mission):
    def __init__(self, cfg, world, arms):
        self.world = world
        super().__init__(cfg, None, None, FakeLoco(world), arms)

    def look(self, what):
        time.sleep(0.03)                                                    # ~ время обработки кадра
        if what == "box":
            return None if self.world.carrying else self.world.see(self.world.box[:2], self.world.box[2])
        return self.world.see(self.world.judge)

    def handover(self):
        present = self.arms.present

        def present_then_judge_pulls():
            present()
            self.world.presenting_since = time.time()                       # судья тянет, когда коробку протянули

        self.arms.present = present_then_judge_pulls
        super().handover()
        self.world.carrying = False


def run_once(cfg, seed):
    world = World(seed)
    body = VirtualArmsBody(world, cfg)
    arms = BoxArms(body, cfg)
    arms.start()
    mission = SimMission(cfg, world, arms)
    mission.say = lambda text: print("  Робот говорит:", text)
    total = mission.run()
    jx, jy = world.judge
    print(f"   робот остановился в {math.hypot(jx - world.x, jy - world.y):.2f} м от судьи")
    return total, mission.timeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    totals = []
    for i in range(args.runs):
        print(f"\n################ заезд {i + 1}")
        try:
            total, _ = run_once(cfg, args.seed + i)
            totals.append(total)
        except RuntimeError as e:
            print("ЗАЕЗД НЕ УДАЛСЯ:", e)
    if totals:
        print(f"\nУспешных заездов {len(totals)} из {args.runs}, время: среднее {np.mean(totals):.1f} с, "
              f"лучшее {min(totals):.1f} с, худшее {max(totals):.1f} с")
    os._exit(0)


if __name__ == "__main__":
    main()
