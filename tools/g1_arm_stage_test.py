"""Пошаговая проверка прямого управления руками G1 (rt/arm_sdk) в сидячем режиме.
Зачем: 19.11.2026 на самодельных жестах робота сильно затрясло. Прежде чем включать жестикуляцию сидя, проверяем по
шагам, от «ничего не двигать» до полных жестов. Талия и кисти Dex3 НЕ управляются. Сторож ArmMonitor на каждом шаге
сравнивает команду с реальным движением и при дрожи, отставании, уходе талии/наклоне или перегреве сразу отдаёт руки
роботу. Журнал каждого запуска — sim_output/logs/stage<N>_<время>.csv.

Перед каждым шагом: робот СИДИТ, человек рядом страхует, пульт в руке, вокруг рук ничего нет.
Шаги:
  0 — только чтение: режим, суставы, температура
  1 — забрать управление руками и держать их на месте 5 с (проверка: принимает ли робот команды сидя, не «обмякает» ли)
  2 — левый локоть медленно сгибается на 0,15 рад (~8°) и возвращается
  3 — обе руки: маленькое медленное покачивание 8 с
  4 — жесты целиком: размах 0,5, скорость не выше 1 рад/с, ~25 с
Запуск: venv/Scripts/python tools/g1_arm_stage_test.py 1
        venv/Scripts/python tools/g1_arm_stage_test.py 1 --sim            (виртуальный робот)
        venv/Scripts/python tools/g1_arm_stage_test.py 3 --sim --shake    (виртуальный робот дрожит — проверка сторожа)
Переходите к следующему шагу, только если предыдущий прошёл спокойно и программа написала «ШАГ ПРОЙДЕН».
"""
import argparse
import math
import os
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples"))
import g1_podcast as p  # noqa: E402

DT = p.Gestures.DT
ARM = p.LEFT_ARM + p.RIGHT_ARM


class VirtualSeatedBody:
    """Виртуальный сидящий G1: суставы рук догоняют команду (с запаздыванием), талия и корпус неподвижны.
    shake=True — через 2 с после начала движения левый локоть начинает дрожать (проверка сторожа)."""

    def __init__(self, shake=False):
        self.rest = np.zeros(29)
        self.rest[p.LEFT_ARM] = [0.18, 0.12, 0.03, 1.21, -0.06, 0.0, 0.14]
        self.rest[p.RIGHT_ARM] = [0.21, -0.13, -0.03, 1.21, 0.15, -0.01, -0.16]
        self.q, self.dq = self.rest.copy(), np.zeros(29)
        self.cmd, self.weight, self.shake, self.shake_from = self.rest.copy(), 0.0, shake, None
        self.full, self.log, self.hold_waist = None, None, False
        self._update()
        threading.Thread(target=self._physics, daemon=True).start()

    def _update(self):
        self.full = {"q": self.q.copy(), "dq": self.dq.copy(), "tau": np.zeros(29), "temp": np.full(29, 45.0),
                     "rpy": np.zeros(3), "time": time.time()}

    def _physics(self):
        while True:
            target = self.rest + self.weight * (self.cmd - self.rest)
            new = self.q + (target - self.q) * min(1.0, 0.005 / 0.05)
            if self.shake and self.weight > 0.9:
                self.shake_from = self.shake_from or time.time() + 2.0
                if time.time() > self.shake_from:
                    new[p.LEFT_ARM[3]] += 0.02 * math.sin(2 * math.pi * 8 * time.time())
            self.dq = (new - self.q) / 0.005
            self.q = new
            self._update()
            time.sleep(0.005)

    def arm_state(self):
        return self.full["q"].copy()

    def hand_state(self, side):
        return None

    def send_arm(self, q, weight):
        self.cmd, self.weight = np.array(q, dtype=float), float(weight)
        if self.log is not None:
            self.log.append((time.time(), float(weight), self.cmd.copy(), self.full))

    def send_hand(self, side, q, release=False):
        pass


def summary(body):
    if not body.log:
        return "журнал пуст"
    q = np.array([s["q"][ARM] for _, _, _, s in body.log])
    dq = np.array([s["dq"][ARM] for _, _, _, s in body.log])
    cmd = np.array([c[ARM] for _, _, c, _ in body.log])
    w = np.array([x[1] for x in body.log])
    waist = np.array([s["q"][p.WAIST] for _, _, _, s in body.log])
    full = w > 0.9
    lag = np.abs(q - cmd)[full].max() if full.any() else 0.0
    return (f"макс. скорость сустава {np.abs(dq).max():.2f} рад/с, макс. отставание {lag:.3f} рад, "
            f"уход талии {math.degrees(np.abs(waist - waist[0]).max()):.2f}°")


def run_profile(body, offset, seconds):
    """Забрать руки (3 с) → движение offset(t) → вернуться (2 с) → отдать руки (2 с). Сторож на каждом шаге."""
    if not p.wait_still(body):
        return "робот не замирает (сам двигает руками или талией) — управление не забираю"
    rest = body.arm_state()
    monitor = p.ArmMonitor(body)
    cmd, weight = rest.copy(), 0.0
    t_start, phase = time.time(), "grab"
    next_tick = time.perf_counter()
    try:
        while True:
            t = time.time() - t_start
            if phase == "grab":
                weight = min(1.0, t / 3.0)
                target = rest
                if weight >= 1.0:
                    phase, t_move = "move", time.time()
            elif phase == "move":
                tm = time.time() - t_move
                target = rest.copy()
                target[ARM] = rest[ARM] + offset(tm)
                if tm >= seconds:
                    phase = "return"
            elif phase == "return":
                target = rest
                if np.abs(cmd - rest).max() < 0.01:
                    phase, t_rel = "release", time.time()
            else:
                target = rest
                weight = max(0.0, 1.0 - (time.time() - t_rel) / 2.0)
            cmd = cmd + np.clip(target - cmd, -0.5 * DT, 0.5 * DT)       # шаги 1–3: не быстрее 0,5 рад/с
            body.send_arm(cmd, weight)
            reason = monitor.check(cmd, weight)
            if reason:
                for _ in range(5):
                    body.send_arm(cmd, 0.0)
                return reason
            if phase == "release" and weight == 0.0:
                return None
            next_tick += DT
            time.sleep(max(0.0, next_tick - time.perf_counter()))
    except KeyboardInterrupt:
        for _ in range(5):
            body.send_arm(cmd, 0.0)
        return "остановлено вручную (Ctrl+C)"


def stage4(body):
    """Жесты целиком на половинном размахе, медленнее, без талии и кистей, со сторожем."""
    import gesture_preview
    gestures = p.Gestures(body, scale=0.5, hands=False, max_speed=1.0, monitor=True, freeze_wrists=True)
    voice = p.Voice(p.DEFAULT_PIPER, "+0%")
    if not gestures.start():
        return "жесты не запустились (нет данных о суставах)"
    t = time.time() + 0.5
    try:
        for line in gesture_preview.DEMO:
            tags, text = p.split_gesture(line)
            pcm = voice(text)
            gestures.say(tags, pcm, t)
            t += len(pcm) / (2 * p.RATE) + 0.3
        while time.time() < t + 0.3 and not gestures.aborted:
            time.sleep(0.05)
        gestures.stop()
    except KeyboardInterrupt:
        gestures.stop(emergency=True)
        return "остановлено вручную (Ctrl+C)"
    return gestures.aborted


def main():
    ap = argparse.ArgumentParser(description="Пошаговая проверка рук G1 сидя")
    ap.add_argument("stage", type=int, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--ip", default="192.168.123.222")
    ap.add_argument("--sim", action="store_true", help="виртуальный робот вместо настоящего")
    ap.add_argument("--shake", action="store_true", help="только с --sim: виртуальный робот дрожит")
    ap.add_argument("--any-mode", action="store_true", help="не требовать сидячий режим (не рекомендуется)")
    ap.add_argument("--standing", action="store_true", help="проверка стоя (робот стоит в режиме ходьбы 500/801/802)")
    args = ap.parse_args()

    if args.sim:
        body, mode = VirtualSeatedBody(args.shake), "сидит (Sit) — виртуальный"
    else:
        p.init_dds(args.ip)
        mode = p.robot_mode()
        if args.standing and "стоит" not in mode:
            print("Для проверки стоя робот должен стоять в режиме ходьбы, сейчас:", mode)
            return
        body = p.RobotBody(args.ip)
        for _ in range(40):
            if body.full is not None:
                break
            time.sleep(0.05)
    print("Режим робота:", mode)
    if body.full is None:
        print("Робот не присылает состояние суставов — проверка невозможна.")
        return
    s = body.full
    print("Руки, рад:", np.round(s["q"][p.LEFT_ARM], 2).tolist(), np.round(s["q"][p.RIGHT_ARM], 2).tolist())
    print(f"Талия, рад: {np.round(s['q'][p.WAIST], 3).tolist()}   наклон: roll {math.degrees(s['rpy'][0]):.1f}°, "
          f"pitch {math.degrees(s['rpy'][1]):.1f}°   макс. темп. рук: {s['temp'][ARM].max():.0f} °C")
    if args.stage == 0:
        print("\nШАГ 0 ПРОЙДЕН (только чтение).")
        return
    if not args.sim and "сидит" not in mode and not (args.any_mode or args.standing):
        print("\nРобот не сидит — для проверки стоя добавьте --standing.")
        return
    if not args.sim:
        pose = "стоит" if args.standing else "сидит"
        print(f"\nШаг {args.stage}. Робот {pose}, человек рядом страхует, пульт в руке, вокруг рук свободно?")
        if not p.confirm("Напечатайте ДА (или YES), чтобы начать (Ctrl+C — аварийно отдать руки роботу):"):
            return
    body.log = []
    if args.stage == 1:
        reason = run_profile(body, lambda t: np.zeros(len(ARM)), 5.0)
    elif args.stage == 2:
        def elbow(t):
            off = np.zeros(len(ARM))
            off[3] = 0.15 * min(1.0, t / 1.0, max(0.0, (5.0 - t) / 1.0))
            return off
        reason = run_profile(body, elbow, 5.0)
    elif args.stage == 3:
        def sway(t):
            off = np.zeros(len(ARM))
            ramp = min(1.0, t / 1.5, max(0.0, (8.0 - t) / 1.5))
            for k in (0, 7):                                   # плечо вперёд и локоть, обе руки, в противофазе
                off[k] = -0.08 * ramp * (1 - math.cos(2 * math.pi * 0.3 * t + (math.pi if k else 0))) / 2
                off[k + 3] = 0.10 * ramp * (1 - math.cos(2 * math.pi * 0.3 * t + (math.pi if k else 0))) / 2
            return off
        reason = run_profile(body, sway, 8.0)
    else:
        reason = stage4(body)
    path = p.save_arm_log(body, f"stage{args.stage}{'_standing' if args.standing else ''}")
    print("\nИтог:", summary(body))
    print("Журнал:", path)
    try:
        import arm_log_report
        arm_log_report.report(path)
    except Exception as e:
        print("(отчёт не построен:", e, ")")
    print(f"\nШАГ {args.stage} ПРЕРВАН: {reason}" if reason else f"\nШАГ {args.stage} ПРОЙДЕН.")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
