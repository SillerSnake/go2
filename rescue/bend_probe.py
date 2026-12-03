"""Замер для захвата коробки с пола НАКЛОНОМ (без приседа): низкая стойка + наклон талии вперёд + руки вниз.
Задача замера — узнать, до какой высоты над полом и насколько впереди носков дотягиваются кисти, и держит ли робот
при этом равновесие. По этим цифрам строится захват коробки с пола в задании.

Риск: управление талией — главный подозреваемый в тряске 19.11. Поэтому: талия держится жёстко (kp 200, kd 5),
наклоняется ступеньками по 0,1 рад с паузами, сторож следит за наклоном таза, отставанием талии и рук, дрожью.
При любом признаке — управление сразу отдаётся роботу. Каждый шаг — только после YES. Ctrl+C — сразу отдать.

Перед запуском: робот стоит в обычном режиме, вокруг 1 м пусто, ЧЕЛОВЕК ДЕРЖИТ СТРАХОВКУ, пульт в руке, рулетка.
Шаги:
  1 — низкая стойка (робот сам сгибает колени и опускается)
  2 — забрать талию и руки, держать на месте 5 с (без движения)
  3 — наклон талии вперёд ступеньками по 0,1 рад до 0,45 рад (~26°)
  4 — руки вертикально вниз, держать 20 с: измерьте высоту низа кистей над полом и насколько они впереди носков
  5 — всё обратно: руки, талия, отдать управление, обычная стойка
Запуск на роботе: ssh -t g1-wifi "~/g1/run.sh rescue/bend_probe.py"
Проверка программы: python rescue/bend_probe.py --sim
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "examples"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import g1_podcast as p  # noqa: E402
import g1_arm_stage_test as st  # noqa: E402
from squat_probe import arms_pose, ask, contact, read_number  # noqa: E402

CONFIG = os.path.join(HERE, "config.json")
DT = 0.02
WAIST_PITCH = p.WAIST[2]
BEND_MAX = 0.45                 # рад, наклон талии (упор у G1 ~0,52)
BEND_STEP, BEND_PAUSE = 0.10, 1.5
# Руки при наклоне — строго вертикально вниз: плечо доворачивается назад на угол наклона, локоть почти прямой.
# Выносить руки вперёд при наклонённом корпусе нельзя: 24.11 так таз пошёл вперёд 1,3° → 4,0° за 0,36 с.
REACH_ROLL, REACH_ELBOW = 0.18, 0.15
# Два уровня защиты: предупреждение — программа сама плавно выпрямляет робота и опускает руки;
# авария — мгновенно отдать управление роботу (как раньше).
# Наклон таза относительно начала / скорость наклона. Замер 24.11: когда программа забирает талию, контроллер
# равновесия Unitree сам подстраивает позу — таз плавно уходит на ~3,5° (2°/с) и останавливается. Это НЕ падение,
# поэтому мягкий порог выше этого. Падение — это быстрый и растущий наклон.
SOFT_TILT, SOFT_RATE = math.radians(8), math.radians(20)
HARD_TILT, HARD_RATE = math.radians(13), math.radians(40)
GRAB_S = 2.0                    # за сколько секунд плавно забирать/отдавать управление
MAX_WAIST_LAG = 0.15


class FakeLoco:
    def __init__(self):
        self.fsm = 802

    def GetFsmId(self):
        return 0, self.fsm

    def Start(self):
        self.fsm = 500

    def LowStand(self):
        pass

    def HighStand(self):
        pass


class Controller:
    """Поток управления (в основном потоке, 50 Гц): плавно ведёт команду к цели, вес — к цели веса, сторож."""

    def __init__(self, body):
        self.body = body
        if not p.wait_still(body):
            raise RuntimeError("робот не замирает (перестраивает позу) — управление не забираю")
        self.rest = body.arm_state()
        self.cmd, self.weight = self.rest.copy(), 0.0
        self.monitor = p.ArmMonitor(body)
        self.monitor.MAX_WAIST_DRIFT = 10.0          # талию двигаем сами — проверяем её отставание отдельно
        self.monitor.MAX_TILT = HARD_TILT            # наклон таза проверяем сами, в два уровня
        self.rpy0 = body.full["rpy"].copy()
        self.tilt_hist = []

    def run(self, target, weight_target, until, speed=0.4, waist_speed=0.15, max_s=30, recovering=False):
        """Вести к target/весу, пока until() не вернёт True. Возвращает причину остановки или None.
        Предупреждение → плавное возвращение (recover), авария → мгновенно отдать управление."""
        end = time.time() + max_s
        next_tick = time.perf_counter()
        while True:
            self.weight += np.clip(weight_target - self.weight, -DT / GRAB_S, DT / GRAB_S)
            step = np.full(29, speed * DT)
            step[p.WAIST] = waist_speed * DT
            self.cmd = self.cmd + np.clip(target - self.cmd, -step, step)
            self.body.send_arm(self.cmd, self.weight)
            level, reason = self.check()
            if level == "hard":
                self.release_now()
                return "АВАРИЯ: " + reason
            if level == "soft" and not recovering:
                print(f"   ПРЕДУПРЕЖДЕНИЕ: {reason} — плавно выпрямляю робота и опускаю руки", flush=True)
                after = self.recover()
                return f"{reason}; {after}"
            if until() or time.time() > end:
                return None
            next_tick += DT
            time.sleep(max(0.0, next_tick - time.perf_counter()))

    def recover(self):
        """Плавно (за ~1 с): руки в исходную позу, талию выпрямить, потом отдать управление. Только авария —
        прерывает это мгновенным отпусканием."""
        reason = self.run(self.rest, 1.0, self.reached(self.rest), speed=0.8, waist_speed=0.45, max_s=4,
                          recovering=True)
        if reason:
            return reason
        reason = self.run(self.rest, 0.0, lambda: self.weight <= 0.0, recovering=True)
        return reason or "робот выпрямлен плавно, управление отдано"

    def check(self):
        """(None|"soft"|"hard", текст)."""
        s = self.body.full
        reason = self.monitor.check(self.cmd, self.weight)
        if reason:
            return "hard", reason
        now = time.time()
        tilt = np.abs(s["rpy"][:2] - self.rpy0[:2]).max()
        self.tilt_hist = [(t, v) for t, v in self.tilt_hist if now - t < 0.2] + [(now, tilt)]
        rate = (self.tilt_hist[-1][1] - self.tilt_hist[0][1]) / max(now - self.tilt_hist[0][0], 1e-3)
        if self.weight > 0.05:
            if tilt > HARD_TILT or rate > HARD_RATE:
                return "hard", f"таз наклонился на {math.degrees(tilt):.1f}° ({math.degrees(rate):.0f}°/с)"
            if tilt > SOFT_TILT or rate > SOFT_RATE:
                return "soft", f"таз наклонился на {math.degrees(tilt):.1f}° ({math.degrees(rate):.0f}°/с)"
        lag = abs(s["q"][WAIST_PITCH] - self.cmd[WAIST_PITCH])
        if self.weight > 0.9 and lag > MAX_WAIST_LAG:
            return "soft", f"талия не успевает за командой ({lag:.2f} рад)"
        return None, ""

    def release_now(self):
        for _ in range(5):
            self.body.send_arm(self.cmd, 0.0)
        self.weight = 0.0

    def reached(self, target, tol=0.01):
        return lambda: np.abs(self.cmd - target)[p.WAIST + st.ARM].max() < tol


def slow_return(ctl):
    """Руки и талия медленно обратно в исходную позу, потом плавно отдать управление роботу."""
    print("\nШаг 5: возвращаю руки и талию...", flush=True)
    reason = ctl.run(ctl.rest, 1.0, ctl.reached(ctl.rest), speed=0.4, waist_speed=0.15)
    if not reason:
        reason = ctl.run(ctl.rest, 0.0, lambda: ctl.weight <= 0.0)
    print("   готово" if not reason else f"   ПРЕРВАНО: {reason}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.222")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--hold", type=float, default=20.0)
    ap.add_argument("--no-lowstand", action="store_true", help="без низкой стойки")
    args = ap.parse_args()

    if args.sim:
        body, loco = st.VirtualSeatedBody(), FakeLoco()
        body.hold_waist = True
    else:
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        p.init_dds(args.ip)
        loco = LocoClient()
        loco.SetTimeout(3.0)
        loco.Init()
        body = p.RobotBody(args.ip, hold_waist=True)
        time.sleep(1.0)
        if body.full is None:
            sys.exit("Робот не присылает состояние суставов.")
    fsm = loco.GetFsmId()[1]
    print("Режим робота:", p.FSM_NAMES.get(fsm, f"FSM {fsm}"))
    if fsm not in (500, 501, 801, 802):
        sys.exit("Робот должен стоять в обычном режиме ходьбы.")
    s = body.full
    print(f"Талия (yaw, roll, pitch): {np.round(s['q'][p.WAIST], 3).tolist()} рад;  таз: roll "
          f"{math.degrees(s['rpy'][0]):.1f}°, pitch {math.degrees(s['rpy'][1]):.1f}°")
    body.log = []
    lowered, result = False, {}
    ctl = None
    try:
        if not args.no_lowstand:
            if not ask("\nШаг 1: низкая стойка — робот сам согнёт колени и опустится. Страховка держит?", args.sim):
                return
            knees0 = body.full["q"][[3, 9]].copy()
            loco.LowStand()
            lowered = True
            time.sleep(1.0 if args.sim else 3.0)
            s = body.full
            print(f"   колени {knees0[0]:.2f}/{knees0[1]:.2f} → {s['q'][3]:.2f}/{s['q'][9]:.2f} рад, "
                  f"таз pitch {math.degrees(s['rpy'][1]):.1f}°")
            result["bend_lowstand_knee_rad"] = round(float(s["q"][3]), 2)

        if not ask("\nШаг 2: программа заберёт талию и руки и подержит на месте 5 с (без движения).", args.sim):
            return
        ctl = Controller(body)
        hold_end = [None]

        def held():
            if ctl.weight >= 1.0 and hold_end[0] is None:
                hold_end[0] = time.time() + 5
            return hold_end[0] is not None and time.time() > hold_end[0]
        reason = ctl.run(ctl.rest, 1.0, held)
        print("    ", st.summary(body))
        if reason:
            print("ШАГ 2 ПРЕРВАН:", reason)
            return
        print("Шаг 2 пройден: робот держит талию и руки, равновесие в порядке.")

        if not ask(f"\nШаг 3: наклон талии вперёд ступеньками по {BEND_STEP} рад до {BEND_MAX} рад.", args.sim):
            return
        bend = 0.0
        while bend < BEND_MAX - 1e-6:
            bend = min(BEND_MAX, bend + BEND_STEP)
            target = ctl.cmd.copy()
            target[WAIST_PITCH] = ctl.rest[WAIST_PITCH] + bend
            reason = ctl.run(target, 1.0, ctl.reached(target))
            if not reason:
                pause = time.time() + BEND_PAUSE
                reason = ctl.run(target, 1.0, lambda: time.time() > pause)
            if reason:
                print(f"ШАГ 3 ПРЕРВАН на наклоне {bend:.2f} рад:", reason)
                return
            s = body.full
            print(f"   наклон {bend:.2f} рад: талия {s['q'][WAIST_PITCH]:.2f}, таз pitch "
                  f"{math.degrees(s['rpy'][1] - ctl.rpy0[1]):+.1f}°", flush=True)
        result["bend_waist_rad"] = round(bend, 2)

        if not ask(f"\nШаг 4: руки вертикально вниз (почти прямые) и замрут на {args.hold:.0f} с. "
                   "Приготовьте рулетку.", args.sim):
            return slow_return(ctl)
        # плечо назад на угол наклона корпуса — рука висит вертикально, центр тяжести почти не смещается
        reach_pitch = bend
        reach = arms_pose(ctl.cmd, reach_pitch, REACH_ROLL, REACH_ELBOW)
        reach[p.WAIST] = ctl.cmd[p.WAIST]

        def stop_on_contact():
            return bool(contact(body, ctl.cmd, 0.08)) or np.abs(ctl.cmd - reach)[st.ARM].max() < 0.01
        reason = ctl.run(reach, 1.0, stop_on_contact, speed=0.25)
        if reason:
            print("ШАГ 4 ПРЕРВАН:", reason)
            return
        hit = contact(body, ctl.cmd, 0.08)
        if hit:
            ctl.cmd[st.ARM] = body.full["q"][st.ARM]               # замереть там, где руки упёрлись
            print("   касание:", ", ".join(hit))
        print(f"   держу {args.hold:.0f} с — измерьте высоту низа кистей над полом и насколько они впереди носков",
              flush=True)
        hold = time.time() + args.hold
        reason = ctl.run(ctl.cmd.copy(), 1.0, lambda: time.time() > hold)
        if reason:
            print("ШАГ 4 ПРЕРВАН:", reason)
            return
        result["bend_hand_height_cm"] = read_number("Высота низа кистей над полом, см:", args.sim, 35.0)
        result["bend_hand_forward_cm"] = read_number("Насколько кисти впереди носков, см:", args.sim, 25.0)
        result["bend_reach_pitch"] = reach_pitch
        result["bend_lowstand"] = not args.no_lowstand
        print("Замер:", result)

        slow_return(ctl)
        if result and not args.sim:
            with open(CONFIG, encoding="utf-8") as fh:
                cfg = json.load(fh)
            cfg.update(result)
            with open(CONFIG, "w", encoding="utf-8") as fh:
                json.dump(cfg, fh, ensure_ascii=False, indent=2)
            print("Записано в rescue/config.json")
    except KeyboardInterrupt:
        print("\nОстановлено — управление отдано роботу.")
        if ctl:
            ctl.release_now()
    except Exception:
        import traceback
        traceback.print_exc()
        print("\nОШИБКА — управление отдано роботу.")
        if ctl:
            ctl.release_now()
    finally:
        if lowered:
            time.sleep(0.5)
            loco.HighStand()
            print("Обычная высота стойки восстановлена.")
        if body.log:
            print("Журнал:", p.save_arm_log(body, "bend_probe"))
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
