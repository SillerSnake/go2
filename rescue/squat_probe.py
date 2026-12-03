"""Замер для захвата коробки с пола (версия 2): куда в приседе G1 дотягиваются руки.
Первый замер (24.11) показал: в глубоком приседе руки нельзя опускать вниз вдоль тела — там бёдра. Поэтому теперь:
руки сначала поднимаются ВПЕРЁД (над коленями), потом медленно опускаются, пока не коснутся чего-нибудь (колени,
пол, коробка — сустав перестаёт успевать за командой) или не дойдут до предела. В этой точке руки ЗАМИРАЮТ и держатся
20 с — измерьте рулеткой высоту кистей над полом и насколько они впереди носков робота.

Каждое движение — только после «ДА» (или YES). Сторож рук (ArmMonitor) работает всё время. Ctrl+C — руки сразу
отдаются роботу. Если робот сам уйдёт в демпфирование — руки тоже сразу отдаются (и это время записывается).

Перед запуском: робот стоит в обычном режиме, вокруг 1 м пусто, человек рядом страхует, пульт в руке, рулетка.
Шаги: 1 — присесть (Unitree, режим 706); 2 — руки вперёд и вниз до касания, замер; 3 — руки назад; 4 — встать.
Результат записывается в rescue/config.json (squat_*).

Запуск на роботе: ~/g1/run.sh rescue/squat_probe.py     (по Wi-Fi: ssh -t g1-wifi "~/g1/run.sh rescue/squat_probe.py")
Проверка программы: python rescue/squat_probe.py --sim
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "examples"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import g1_podcast as p  # noqa: E402
import g1_arm_stage_test as st  # noqa: E402

CONFIG = os.path.join(HERE, "config.json")
ARM = st.ARM
DT = 0.02
# Руки вперёд (для левой руки, правая зеркально): плечо вперёд, чуть в стороны, локоть слегка согнут
FORWARD = {"pitch": -1.10, "roll": 0.15, "elbow": 0.50}
LOWEST_PITCH = 0.0            # дальше вниз не опускаем
CONTACT_LAG = 0.07            # рад: сустав отстал от команды — значит рука во что-то упёрлась


def ask(text, sim):
    if sim:
        print(text, "ДА (виртуальный робот)")
        return True
    return p.confirm(text + " Напечатайте ДА (или YES):")


def read_number(prompt, sim, value):
    if sim:
        print(prompt, value, "(виртуальный робот)")
        return value
    print(prompt, end=" ", flush=True)
    return float(sys.stdin.buffer.readline().decode("ascii", "ignore").strip().replace(",", "."))


class FakeLoco:
    def __init__(self):
        self.fsm = 802

    def SetFsmId(self, fsm):
        self.fsm = 706 if self.fsm in (500, 501, 801, 802) else 802

    def Squat2StandUp(self):
        self.fsm = 802

    def GetFsmId(self):
        return 0, self.fsm


class FsmWatch:
    """Следит за режимом робота раз в 0,3 с и печатает смену режима (сколько робот держит присед)."""

    def __init__(self, loco):
        self.loco, self.fsm, self.t0, self.changes = loco, loco.GetFsmId()[1], time.time(), []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            time.sleep(0.3)
            try:
                fsm = self.loco.GetFsmId()[1]
            except Exception:
                continue
            if fsm != self.fsm:
                dt = time.time() - self.t0
                print(f"\n   [режим робота сменился: {self.fsm} → {fsm} через {dt:.1f} с после приседа]", flush=True)
                self.changes.append((dt, self.fsm, fsm))
                self.fsm = fsm

    def damped(self):
        return self.fsm in (0, 1)


def contact(body, cmd, threshold):
    """Какие руки упёрлись: плечо вперёд/вбок или локоть не успевают за командой больше чем на threshold."""
    lag = np.abs(body.full["q"] - cmd)
    return [name for name, joints in (("левая", p.LEFT_ARM), ("правая", p.RIGHT_ARM))
            if lag[[joints[0], joints[1], joints[3]]].max() > threshold]


def arms_pose(rest, pitch, roll, elbow):
    q = rest.copy()
    left = rest[p.LEFT_ARM].copy()
    left[[0, 1, 3]] = pitch, roll, elbow
    right = (rest[p.RIGHT_ARM] * p.MIRROR).copy()
    right[[0, 1, 3]] = pitch, roll, elbow
    q[p.LEFT_ARM], q[p.RIGHT_ARM] = left, right * p.MIRROR
    return q


def reach_down(body, watch, hold_s, sim):
    """Забрать руки → вперёд → медленно вниз до касания или предела → держать hold_s → назад → отдать.
    Возвращает (причина остановки или None, шаг плеча pitch в точке остановки, кисть по модели)."""
    rest = body.arm_state()
    monitor = p.ArmMonitor(body)
    monitor.MAX_LAG = 0.35                         # упор (колено/пол) — это ожидаемое отставание при замере
    cmd, weight = rest.copy(), 0.0
    forward = arms_pose(rest, FORWARD["pitch"], FORWARD["roll"], FORWARD["elbow"])
    phase, pitch, stop_pitch, hold_until, touched = "grab", FORWARD["pitch"], None, None, ""
    next_tick = time.perf_counter()
    try:
        while True:
            if watch.damped():
                for _ in range(5):
                    body.send_arm(cmd, 0.0)
                return "робот ушёл в демпфирование", stop_pitch, touched
            if phase == "grab":
                weight = min(1.0, weight + DT / 1.0)
                target = rest
                if weight >= 1.0:
                    phase = "forward"
            elif phase == "forward":
                target = forward
                if contact(body, cmd, 0.10):                                  # упёрлись уже при подъёме (колени?)
                    touched = "упор при подъёме рук вперёд: " + ", ".join(contact(body, cmd, 0.10))
                    print("   " + touched + " — возвращаю руки", flush=True)
                    phase = "rest"
                elif np.abs(cmd[ARM] - forward[ARM]).max() < 0.01:
                    phase = "down"
                    print("   руки впереди, опускаю...", flush=True)
            elif phase == "down":
                pitch = min(LOWEST_PITCH, pitch + 0.25 * DT)                  # 0,25 рад/с вниз
                target = arms_pose(rest, pitch, FORWARD["roll"], FORWARD["elbow"])
                hit = contact(body, cmd, CONTACT_LAG)
                if hit or pitch >= LOWEST_PITCH:
                    stop_pitch = float(body.full["q"][p.LEFT_ARM[0]])
                    target = body.full["q"].copy()                           # замереть там, где руки сейчас
                    target[p.WAIST] = cmd[p.WAIST]
                    touched = ("касание: " + ", ".join(hit)) if hit else "дошли до предела"
                    print(f"   стоп ({touched}). Держу {hold_s:.0f} с — измерьте высоту кистей над полом и "
                          "насколько они впереди носков.", flush=True)
                    phase, hold_until = "hold", time.time() + hold_s
                    cmd = target.copy()
            elif phase == "hold":
                target = cmd
                if time.time() > hold_until:
                    phase = "back"
            elif phase == "back":
                target = forward
                if np.abs(cmd[ARM] - forward[ARM]).max() < 0.01:
                    phase = "rest"
            elif phase == "rest":
                target = rest
                if np.abs(cmd[ARM] - rest[ARM]).max() < 0.01:
                    phase = "release"
            else:
                target = rest
                weight = max(0.0, weight - DT / 1.0)
            cmd = cmd + np.clip(target - cmd, -0.5 * DT, 0.5 * DT)
            body.send_arm(cmd, weight)
            reason = monitor.check(cmd, weight)
            if reason:
                for _ in range(5):
                    body.send_arm(cmd, 0.0)
                return reason, stop_pitch, touched
            if phase == "release" and weight == 0.0:
                return None, stop_pitch, touched
            next_tick += DT
            time.sleep(max(0.0, next_tick - time.perf_counter()))
    except KeyboardInterrupt:
        for _ in range(5):
            body.send_arm(cmd, 0.0)
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.222")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--hold", type=float, default=20.0, help="сколько секунд держать руки для замера")
    args = ap.parse_args()

    if args.sim:
        body, loco = st.VirtualSeatedBody(), FakeLoco()
    else:
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        p.init_dds(args.ip)
        loco = LocoClient()
        loco.SetTimeout(3.0)
        loco.Init()
        body = p.RobotBody(args.ip)
        time.sleep(1.0)
        if body.full is None:
            sys.exit("Робот не присылает состояние суставов.")
    fsm0 = loco.GetFsmId()[1]
    print("Режим робота сейчас:", p.FSM_NAMES.get(fsm0, f"FSM {fsm0}"))
    if fsm0 not in (500, 501, 801, 802):
        sys.exit("Робот должен стоять в обычном режиме ходьбы. Поднимите его и запустите снова.")
    body.log = []
    result = {}
    try:
        if not ask("\nШаг 1: робот присядет (встроенный присед Unitree). Вокруг пусто, страховка рядом?", args.sim):
            return
        loco.SetFsmId(706)
        watch = FsmWatch(loco)
        time.sleep(1.0 if args.sim else 6.0)
        s = body.full
        print(f"Присел: FSM {watch.fsm}, наклон корпуса {math.degrees(s['rpy'][1]):.0f}°, "
              f"колени {s['q'][3]:.2f}/{s['q'][9]:.2f} рад", flush=True)

        if not ask("\nШаг 2: руки поднимутся вперёд (над коленями), потом медленно опустятся до касания и замрут "
                   f"на {args.hold:.0f} с для замера. Начинаем?", args.sim):
            return
        reason, stop_pitch, touched = reach_down(body, watch, args.hold, args.sim)
        print("    ", st.summary(body))
        if reason:
            print("ШАГ 2 ПРЕРВАН:", reason)
        else:
            h = read_number("Высота низа кистей над полом, см:", args.sim, 30.0)
            f = read_number("Насколько кисти впереди носков робота, см (если сзади — с минусом):", args.sim, 15.0)
            result = {"squat_hand_height_cm": h, "squat_hand_forward_cm": f, "squat_reach_pitch": round(stop_pitch, 3),
                      "squat_reach_stop": touched}
            print("Замер:", result)

        if ask("\nШаг 3: робот встанет из приседа.", args.sim):
            loco.Squat2StandUp()
            time.sleep(1.0 if args.sim else 8.0)
            print("Режим робота:", p.FSM_NAMES.get(loco.GetFsmId()[1], f"FSM {loco.GetFsmId()[1]}"))
        if watch.changes:
            result["squat_fsm_changes"] = watch.changes
        if result and not args.sim:
            with open(CONFIG, encoding="utf-8") as fh:
                cfg = json.load(fh)
            cfg.update(result)
            with open(CONFIG, "w", encoding="utf-8") as fh:
                json.dump(cfg, fh, ensure_ascii=False, indent=2)
            print("Записано в rescue/config.json")
    except KeyboardInterrupt:
        print("\nОстановлено вручную — руки отданы роботу. Если робот в приседе — поднимите его (или напишите Claude).")
    except Exception:
        import traceback
        traceback.print_exc()
        print("\nОШИБКА — руки отданы роботу.")
        for _ in range(5):
            body.send_arm(body.arm_state(), 0.0)
    finally:
        if body.log:
            print("Журнал рук:", p.save_arm_log(body, "squat_probe"))
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
