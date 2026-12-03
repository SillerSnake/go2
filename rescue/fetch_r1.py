"""Миссия для Unitree R1 в симуляции (rescue/sim_r1.py): найти коробку камерой → подойти, развернувшись к её грани →
взять двумя руками стоя → найти столик судьи → отнести → поставить → отойти.

Что R1 может и чего нет (по модели Unitree и режимам прошивки на нашем R1):
  * приседа нет, наклона талии вперёд нет, кистей нет (концы рук — капсулы) → стоя концы рук не ниже ~0,60 м;
  * поэтому коробку на ПОЛУ R1 под управлением Unitree взять не может — программа так и говорит и останавливается;
  * коробку на подставке (центр 0,70–1,0 м) — берёт стоя, сжимая с боков концами рук.
Поиск/подход/зрение — те же, что для G1 (rescue/fetch.py).

Запуск:  venv/Scripts/python rescue/fetch_r1.py --scene table --view
         venv/Scripts/python rescue/fetch_r1.py --scene floor          (покажет, почему с пола нельзя)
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
import sim_r1 as R  # noqa: E402

DT = 0.02
# хват концами рук (капсулы): сила/скорость сжатия и высота над центром коробки — подбираются (01.12: при 0,30 рад
# коробку «выстрелило» вверх из рук)
GRIP = dict(press=0.12, speed=0.2, zoff=0.03)
GRAB_X = 0.33           # концы рук (и центр коробки) впереди середины стоп при захвате стоя
PRE = 0.25
# высота центра коробки → (плечо вперёд, в сторону, локоть) — концы рук в (0,33; ±0,22; h); по модели R1 01.12
R1_POSES = [(0.70, -0.541, 0.284, 1.130), (0.74, -0.389, 0.319, 0.689), (0.78, -0.334, 0.364, 0.427),
            (0.82, -0.327, 0.420, 0.242), (0.86, -0.352, 0.487, 0.106), (0.90, -0.403, 0.564, 0.008),
            (0.94, -0.478, 0.642, -0.055), (0.98, -0.578, 0.716, -0.080)]
MIN_PALM_Z = 0.60       # ниже стоя R1 не достаёт
SCENES = {
    "table": dict(box=(1.8, -1.0, 0.65, -0.25), drop=(-1.4, 1.2, 0.50)),
    "table2": dict(box=(-1.2, 1.6, 0.55, 0.5), drop=(1.5, -1.0, 0.50)),
    "floor": dict(box=(1.6, 1.3, 0.0, 0.35), drop=(-1.4, 1.6, 0.50)),
}


def r1_pose(h):
    hs = [r[0] for r in R1_POSES]
    if not hs[0] - 0.02 <= h <= hs[-1] + 0.04:
        return None
    h = min(max(h, hs[0]), hs[-1])
    return tuple(float(np.interp(h, hs, [r[k] for r in R1_POSES])) for k in (1, 2, 3))


class R1Arms:
    """Руки и талия R1 (как rt/arm_sdk): плавно забрать, вести с ограничением скорости, держать, отдать."""

    def __init__(self, body):
        self.body, self.cmd, self.weight, self.rest = body, None, 0.0, None
        self.monitor = type("M", (), {})()                   # совместимость с fetch.Fetch (пороги там не нужны)

    def take(self, ramp_s=1.0):
        self.cmd, self.weight = self.body.arm_state(), 0.0
        idx = R.WAIST + R.ARMS
        while self.weight < 1.0:
            self.cmd[idx] = self.body.arm_state()[idx]
            self.weight = min(1.0, self.weight + DT / ramp_s)
            self.body.send_arm(self.cmd, self.weight)
            time.sleep(DT)
        self.rest = self.cmd.copy()

    def tick(self, target, speed, weight_target=1.0, ramp_s=1.0):
        self.weight += float(np.clip(weight_target - self.weight, -DT / ramp_s, DT / ramp_s))
        self.cmd = self.cmd + np.clip(target - self.cmd, -speed * DT, speed * DT)
        self.body.send_arm(self.cmd, self.weight)
        r = self.body.full["rpy"]
        if abs(r[0]) > math.radians(30) or abs(r[1]) > math.radians(30):
            self.release()
            raise RuntimeError("корпус сильно наклонился — руки отданы")
        time.sleep(DT)

    def go_sync(self, target, speed):
        start = self.cmd.copy()
        dist = np.abs(target - start)[R.ARMS + R.WAIST].max()
        n = max(1, int(dist / speed / DT))
        for i in range(1, n + 1):
            self.tick(start + (target - start) * (i / n), 10.0)

    def hold(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.tick(self.cmd, 0.5)

    def resync(self):
        self.cmd[R.ARMS] = self.body.full["q"][R.ARMS]

    def release(self):
        for _ in range(5):
            self.body.send_arm(self.cmd, 0.0)
        self.weight = 0.0


class FetchR1(F.Fetch):
    def __init__(self, body, loco, cfg, sim=None):
        self.body, self.loco, self.cfg, self.sim = body, loco, cfg, sim
        self.eyes = F.Eyes(body, cfg)
        self.arms = R1Arms(body)
        self.holder, self.timeline = None, []

    def arm_q(self, pt, rl, el):
        q = self.arms.rest.copy()
        left = np.array([pt, rl, 0.0, el, 0.0])
        q[R.LEFT_ARM], q[R.RIGHT_ARM] = left, left * R.MIRROR
        return q

    def squeeze(self, target, min_roll=-0.15, press=None, lag_touch=0.06, speed=None):
        """Свести руки (плечо в сторону внутрь), пока каждая не упрётся в коробку; дожать на press."""
        press = GRIP["press"] if press is None else press
        speed = GRIP["speed"] if speed is None else speed
        a, done = self.arms, {"левая": False, "правая": False}
        while not all(done.values()):
            for name, j, sign in (("левая", R.LEFT_ARM[1], 1), ("правая", R.RIGHT_ARM[1], -1)):
                if done[name]:
                    continue
                r = target[j] * sign - speed * DT
                if r <= min_roll:
                    done[name] = "предел"
                    continue
                target[j] = r * sign
                if abs(self.body.full["q"][j] - a.cmd[j]) > lag_touch:
                    done[name] = "касание"
                    target[j] = (a.cmd[j] * sign - press) * sign
            a.tick(target, 0.6)
        a.hold(0.6)
        print(f"   руки: {done}", flush=True)
        return all(v == "касание" for v in done.values()), target

    def grab_standing(self, box):
        pose = r1_pose(box.z + GRIP["zoff"])
        if pose is None:
            raise RuntimeError(f"коробку на высоте {box.z:.2f} м R1 стоя не взять (можно 0,70–1,0 м)")
        pt, rl, el = pose
        print(f"   поза: плечо {pt:+.2f}, в сторону {rl:.2f}, локоть {el:.2f}", flush=True)
        a = self.arms
        a.take()
        lp = a.rest[R.LEFT_ARM]
        a.go_sync(self.arm_q(lp[0], rl + 0.30, lp[3]), 0.5)                 # руки в стороны
        a.go_sync(self.arm_q(pt, rl + 0.30, el), 0.5)                       # вперёд — шире коробки
        a.hold(0.3)
        self.walk(PRE)                                                       # шаг: руки по бокам коробки
        if self.sim is not None:
            x, y, yaw = self.sim.anchor
            bp = self.sim.box_pos()
            c, s = np.cos(yaw), np.sin(yaw)
            rel = (c * (bp[0] - x) + s * (bp[1] - y), -s * (bp[0] - x) + c * (bp[1] - y))
            print(f"   [физика] коробка относительно стоп: x {rel[0]:.3f} y {rel[1]:+.3f}; концы рук Л {np.round(self.sim.palm('left'), 3)} "
                  f"П {np.round(self.sim.palm('right'), 3)}", flush=True)
        got, target = self.squeeze(a.cmd.copy())
        if not got:
            return False
        lift = target.copy()
        lift[[R.LEFT_ARM[0], R.RIGHT_ARM[0]]] -= 0.15                       # приподнять
        a.go_sync(lift, 0.3)
        a.hold(0.3)
        self.walk(-0.30)                                                     # отойти от подставки
        z = self.sim.box_pos()[2] if self.sim is not None else None
        return z is None or z > box.z + 0.03

    def grab_floor(self, box):
        raise RuntimeError("коробка на полу — R1 её не достанет: приседа и наклона корпуса у R1 нет, концы рук стоя "
                           f"не ниже ~{MIN_PALM_Z:.2f} м (по модели Unitree)")

    def put_down(self):
        a = self.arms
        target = a.cmd.copy()
        sh = [R.LEFT_ARM[0], R.RIGHT_ARM[0]]
        start = target[sh[0]]
        lag_of = lambda: np.array([self.body.full["q"][j] - a.cmd[j] for j in sh])
        base = lag_of()
        print("   опускаю руки до упора в столик...", flush=True)
        grow = 0.0
        while target[sh[0]] - start < 0.8:
            target[sh] += 0.15 * DT
            a.tick(target, 1.0)
            grow = float(np.max(base - lag_of()))
            if grow > 0.05:
                break
        print(f"   {'упёрлась в столик' if grow > 0.05 else 'до столика не дошла'} (опустил на {target[sh[0]] - start:.2f} рад)",
              flush=True)
        a.resync()
        open_q = a.cmd.copy()
        open_q[R.LEFT_ARM[1]] += 0.35
        open_q[R.RIGHT_ARM[1]] -= 0.35
        a.go_sync(open_q, 0.5)
        self.walk(-0.35)
        back = a.rest.copy()
        a.go_sync(back, 0.5)
        while a.weight > 0.0:
            a.tick(back, 0.5, weight_target=0.0)

    def run(self):
        cfg, t0 = self.cfg, time.time()
        box = self.step("поиск коробки", lambda: self.search("box"))
        print("   вижу:", box)
        box = self.step("подход к коробке", lambda: self.approach("box", 1.2, aligned=False))
        on_floor = box.z < cfg["floor_box_max_height_m"]
        print(f"   коробка {'на полу' if on_floor else f'на подставке (центр на {box.z:.2f} м)'}: {box}", flush=True)
        if on_floor:
            self.caption("R1: box on the floor is out of reach")
            self.grab_floor(box)
        box = self.step("точно напротив коробки", lambda: self.approach("box", GRAB_X + PRE))
        print("   стою:", box, flush=True)
        if not self.step("захват стоя", lambda: self.grab_standing(box)):
            raise RuntimeError("коробку не взял")
        self.arms.hold(0.5)
        held = self.held_box()
        carry_x = held.x if held is not None else GRAB_X
        print(f"   коробка в руках: {held}", flush=True)
        self.holder = F.Holder(self.arms)
        try:
            self.step("поиск столика судьи", lambda: self.search("drop"))
            self.step("подход к столику", lambda: self.approach("drop", carry_x - 0.12 + 0.35))
            self.walk(0.35)
        finally:
            self.holder.stop()
            self.holder = None
        self.step("поставить на столик", self.put_down)
        total = time.time() - t0
        self.caption(f"R1: done in {total:.0f} s")
        print("\nИТОГ: " + " | ".join(f"{n} {s:.1f} с" for n, s in self.timeline) + f" | ВСЕГО {total:.1f} с")
        return total


def main():
    ap = argparse.ArgumentParser(description="R1 в симуляции: найти коробку, взять стоя, отнести на столик судьи")
    ap.add_argument("--scene", choices=sorted(SCENES), default="table")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X", "Y", "ВЫСОТА_ПОДСТАВКИ", "ПОВОРОТ"))
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--grip", default="{}", help='JSON, напр. {"press": 0.1, "zoff": 0.03}')
    args = ap.parse_args()
    GRIP.update(json.loads(args.grip))
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    sc = dict(SCENES[args.scene])
    if args.box:
        sc["box"] = tuple(args.box)
    bx, by, bh, byaw = sc["box"]
    video = os.path.join(R.VIDEO_DIR, f"r1_fetch_{args.scene}_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    sim = R.R1Sim(box_x=bx, box_y=by, box_z=bh + 0.15, box_yaw=byaw, stand=bh > 0, drop=sc["drop"], camera=True,
                  video=video, view=args.view)
    mission = FetchR1(sim, sim.loco, cfg, sim)
    try:
        time.sleep(0.5)
        mission.run()
        time.sleep(1.0)
    except RuntimeError as e:
        print("\nЗАДАНИЕ ПРЕРВАНО:", e)
        mission.caption("R1: " + ("box on the floor - out of reach" if "на полу" in str(e) else "stopped"))
        if mission.arms.cmd is not None:
            mission.arms.release()
        time.sleep(2.0)
    finally:
        sim.loco.StopMove()
        bp = sim.box_pos()
        dx, dy, dh = sc["drop"]
        on = abs(bp[0] - dx) < 0.25 and abs(bp[1] - dy) < 0.32 and bp[2] > dh
        print(f"[физика] коробка в конце: ({bp[0]:.2f}, {bp[1]:.2f}), высота центра {bp[2]:.2f} м — "
              + ("НА СТОЛИКЕ СУДЬИ" if on else "не на столике"))
        sim.close()
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
