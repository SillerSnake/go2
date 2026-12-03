"""Автономное задание с коробкой для G1: найти коробку → подойти → взять → найти судью → подойти → передать.
Всё на скорость: идёт быстро, пока цель далеко, замедляется у цели; время каждого этапа печатается.

Запуск (на роботе, Jetson):     python3 rescue/mission.py --camera realsense --ip 192.168.123.164
Запуск (с ноутбука по кабелю):  venv/Scripts/python rescue/mission.py --camera videohub
Проверка без движения:           ... --dry-run   (только зрение: печатает, что видит и что бы сделал)
Остановка: Ctrl+C — робот останавливается, руки сразу отдаются роботу (коробка может упасть). Экстренно — пульт.
Перед запуском: робот СТОИТ в обычном режиме ходьбы, вокруг пусто, человек с пультом рядом.
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import vision  # noqa: E402


def clip(x, lo, hi):
    return max(lo, min(hi, x))


class Loco:
    """Ходьба через встроенный контроллер Unitree (он держит равновесие). Каждая команда действует 1 с —
    если программа зависнет или упадёт, робот сам остановится."""

    def __init__(self, local_ip):
        import g1_podcast as p
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        p.init_dds(local_ip)
        self.client = LocoClient()
        self.client.SetTimeout(2.0)
        self.client.Init()
        self.mode = p.robot_mode()

    def move(self, vx, vy, vyaw):
        self.client.Move(float(vx), float(vy), float(vyaw))

    def stop(self):
        for _ in range(3):
            self.client.StopMove()


class Mission:
    def __init__(self, cfg, grabber, intr_source, loco, arms, speaker=None, dry_run=False, recorder=None):
        self.cfg, self.grabber, self.intr_source = cfg, grabber, intr_source
        self.loco, self.arms, self.speaker, self.dry = loco, arms, speaker, dry_run
        self.box_det = vision.BoxDetector(cfg)
        self.person_det = vision.PersonDetector(cfg, os.path.join(HERE, "models", "person.onnx"))
        self.recorder = recorder
        self.timeline = []
        self.last_box = None
        self.phase = "старт"

    # ---------- зрение ----------

    def look(self, what):
        img, depth = self.grabber.latest()
        if img is None:
            return None
        intr = self.intr_source.intr
        det = (self.box_det if what == "box" else self.person_det).detect(img, depth, intr)
        if self.recorder is not None:
            view = vision.draw(img.copy(), det, (0, 140, 255) if what == "box" else (0, 200, 0), what.upper())
            cv2.putText(view, self.phase, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            self.recorder.write(cv2.resize(view, (640, 480)))
        return det

    # ---------- ходьба ----------

    def move(self, vx, vy, vyaw):
        if self.dry:
            print(f"    [без движения] шаг: vx={vx:+.2f} vy={vy:+.2f} vyaw={vyaw:+.2f}")
        else:
            self.loco.move(vx, vy, vyaw)

    def stop(self):
        if not self.dry:
            self.loco.stop()

    def search(self, what, timeout):
        """Поворачиваться на месте, пока цель не будет видна 3 кадра подряд."""
        seen, end = 0, time.time() + timeout
        while time.time() < end:
            det = self.look(what)
            seen = seen + 1 if det else 0
            if seen >= 3:
                self.stop()
                return det
            self.move(0, 0, self.cfg["search_turn_speed"])
            time.sleep(0.1)
        self.stop()
        return None

    def approach(self, what, stop_dist):
        """Идти к цели: поворот на неё + скорость по расстоянию (быстро далеко, медленно у цели).
        Если цель пропала из кадра совсем рядом (камера смотрит вниз — коробка уходит из вида) — дойти «вслепую»."""
        cfg = self.cfg
        lost_since, last = None, None
        while True:
            det = self.look(what)
            if det is None:
                lost_since = lost_since or time.time()
                if last is not None and last.distance < stop_dist + 0.5:          # рядом — дойти по последнему замеру
                    self.blind_forward(last.distance - stop_dist)
                    return last
                if time.time() - lost_since > 1.0:
                    self.stop()
                    return None
                self.move(0, 0, 0)
                time.sleep(0.1)
                continue
            lost_since, last = None, det
            if what == "box":
                self.last_box = det
            err = det.distance - stop_dist
            turn = clip(cfg["walk_turn_gain"] * det.bearing, -cfg["walk_max_turn"], cfg["walk_max_turn"])
            if abs(err) < 0.04 and abs(math.degrees(det.bearing)) < cfg["grasp_center_tol_deg"]:
                self.stop()
                return det
            facing = max(0.0, math.cos(det.bearing * 2.5))                     # сначала развернуться, потом идти
            vx = cfg["walk_max_speed"] * clip(err / cfg["slowdown_dist_m"], -0.3, 1.0) * facing
            if facing < 0.3 or abs(err) <= 0.04:
                vx = 0.0
            else:
                vx = math.copysign(max(abs(vx), 0.12), vx)                     # совсем медленно G1 не шагает
            self.move(vx, 0, turn)
            if self.dry:                                                       # без движения подход не закончится —
                return det                                                     # показали первую команду и дальше
            time.sleep(0.1)

    def blind_forward(self, dist):
        if dist <= 0.02:
            self.stop()
            return
        v = 0.2
        end = time.time() + dist / v
        while time.time() < end:
            self.move(v, 0, 0)
            time.sleep(0.1)
        self.stop()

    def say(self, text):
        print("  Робот говорит:", text)
        if self.speaker is not None:
            try:
                self.speaker(text)
            except Exception as e:
                print("  (не удалось сказать:", e, ")")

    # ---------- задание ----------

    def step(self, name, fn):
        self.phase = name
        t = time.time()
        print(f"\n== {name}")
        result = fn()
        self.timeline.append((name, time.time() - t))
        print(f"   {name}: {time.time() - t:.1f} с")
        return result

    def run(self):
        cfg = self.cfg
        t0 = time.time()
        try:
            for attempt in (1, 2):
                box = self.step("поиск коробки", lambda: self.search("box", cfg["search_timeout_s"]))
                if box is None:
                    raise RuntimeError("коробка не найдена")
                print("   коробка:", box)
                # подходим на полшага дальше, раскрываем руки, потом шагаем вплотную — так ладони не задевают коробку
                pre_dist = cfg["grasp_dist_m"] + cfg["pregrasp_extra_m"]
                box = self.step("подход к коробке", lambda: self.approach("box", pre_dist)) or self.last_box
                if box is None:
                    continue
                height = box.height if box.height is not None else 0.8
                if self.dry:
                    print(f"   [без движения] раскрыл бы руки на высоте {height:.2f} м и взял коробку")
                    break
                self.step("руки к коробке", lambda: self.arms.prepare(height, cfg["box_width_m"]))
                self.step("шаг к коробке", lambda: self.blind_forward(box.distance - cfg["grasp_dist_m"]))
                ok = self.step("захват", self.arms.grasp)
                if ok:
                    break
                print("   не нащупал коробку — отхожу и пробую ещё раз")
                self.blind_backward(0.3)
            else:
                raise RuntimeError("не удалось взять коробку")
            judge = self.step("поиск судьи", lambda: self.search("person", cfg["search_timeout_s"]))
            if judge is None:
                raise RuntimeError("судья не найден")
            print("   судья:", judge)
            self.step("подход к судье", lambda: self.approach("person", cfg["handover_dist_m"]))
            self.step("передача", self.handover)
        finally:
            self.stop()
        total = time.time() - t0
        print("\nИТОГ: " + " | ".join(f"{n} {s:.1f} с" for n, s in self.timeline) + f" | ВСЕГО {total:.1f} с")
        return total

    def blind_backward(self, dist):
        end = time.time() + dist / 0.2
        while time.time() < end:
            self.move(-0.2, 0, 0)
            time.sleep(0.1)
        self.stop()

    def handover(self):
        if self.dry:
            print("   [без движения] протянул бы коробку судье")
            return
        self.arms.present()
        self.say("Возьмите, пожалуйста, коробку.")
        taken = self.arms.wait_taken(self.cfg["taken_timeout_s"])
        if not taken:
            self.say("Пожалуйста, возьмите коробку из моих рук.")
            taken = self.arms.wait_taken(self.cfg["taken_timeout_s"])
        print("   судья взял коробку" if taken else "   не дождался — отпускаю")
        self.arms.open_and_rest()
        self.blind_backward(0.25)


def grasp_test(arms, cfg, height):
    """Проверка только рук, без ходьбы: раскрыть руки → человек ставит коробку между ладонями → сжать, поднять →
    протянуть → отпустить, когда коробку потянут. Робот стоит на месте."""
    print(f"Раскрываю руки на высоте {height:.2f} м...")
    arms.prepare(height, cfg["box_width_m"])
    print("Поставьте коробку между ладонями робота (держите её снизу) и нажмите Enter...", end=" ", flush=True)
    sys.stdin.buffer.readline()
    if not arms.grasp():
        print("Коробку не нащупал — руки сжались до конца, касания не было.")
        arms.open_and_rest()
        return
    print("Держу коробку. Протягиваю...")
    time.sleep(1.0)
    arms.present()
    print(f"Потяните коробку на себя (жду до {cfg['taken_timeout_s']} с)...")
    print("Коробку взяли — отпускаю." if arms.wait_taken(cfg["taken_timeout_s"]) else "Не дождался — отпускаю.")
    arms.open_and_rest()


def make_speaker(local_ip):
    """Голос робота (Piper → динамик G1), если на этом компьютере есть всё нужное; иначе — только текст."""
    try:
        import g1_podcast as p
        voice, spk = p.Voice(p.DEFAULT_PIPER, "+0%"), p.RobotSpeaker(local_ip, None)

        def speak(text):
            spk.begin()
            spk.play(voice(text))
        return speak
    except Exception as e:
        print("Голос недоступен:", e)
        return None


def main():
    ap = argparse.ArgumentParser(description="G1: найти коробку, взять, отнести судье")
    ap.add_argument("--camera", default="realsense", help="realsense (на роботе), videohub, или номер веб-камеры/файл")
    ap.add_argument("--ip", default="192.168.123.164", help="IP компьютера, где запущена программа, в сети робота")
    ap.add_argument("--dry-run", action="store_true", help="не двигаться: только зрение и план действий")
    ap.add_argument("--record", help="записать видео того, что видел робот (mp4)")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--grasp-test", type=float, metavar="ВЫСОТА",
                    help="только руки, без ходьбы: взять коробку на этой высоте (м) и отдать человеку")
    args = ap.parse_args()
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    if args.grasp_test:
        import g1_podcast as p
        from arms import BoxArms
        p.init_dds(args.ip)
        body = p.RobotBody(args.ip)
        body.log = []
        time.sleep(1.0)
        print("Режим робота:", p.robot_mode(), "— робот должен стоять; человек рядом страхует.")
        if not p.confirm("Напечатайте ДА (или YES), чтобы начать:"):
            return
        arms = BoxArms(body, cfg)
        try:
            arms.start()
            grasp_test(arms, cfg, args.grasp_test)
        except (KeyboardInterrupt, RuntimeError) as e:
            print("\nОстановлено:", e or "Ctrl+C")
        finally:
            if arms.running:
                arms.emergency("остановка программы")
            print("Журнал рук:", p.save_arm_log(body, "grasp_test"))
        return

    kind = args.camera if args.camera in ("realsense", "videohub") else "opencv"
    source = int(args.camera) if args.camera.isdigit() else args.camera
    cam = vision.open_camera(kind, args.ip, source, cfg["camera_hfov_deg"])
    grabber = vision.FrameGrabber(cam)
    for _ in range(50):
        if grabber.latest()[0] is not None and cam.intr is not None:
            break
        time.sleep(0.1)
    else:
        sys.exit("Камера не даёт кадров.")
    recorder = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480)) if args.record else None

    loco = arms = None
    if not args.dry_run:
        import g1_podcast as p
        from arms import BoxArms
        loco = Loco(args.ip)
        print("Режим робота:", loco.mode)
        if "стоит" not in loco.mode:
            sys.exit("Робот должен стоять в обычном режиме ходьбы (сейчас: %s)." % loco.mode)
        body = p.RobotBody(args.ip)
        body.log = []
        time.sleep(1.0)
        arms = BoxArms(body, cfg)
        print("ВНИМАНИЕ: робот будет ходить и брать коробку руками. Вокруг пусто, человек с пультом рядом.")
        if not p.confirm("Напечатайте ДА (или YES), чтобы начать:"):
            return
        arms.start()
    speaker = None if args.no_voice or args.dry_run else make_speaker(args.ip)
    mission = Mission(cfg, grabber, cam, loco, arms, speaker, args.dry_run, recorder)
    try:
        mission.run()
    except KeyboardInterrupt:
        print("\nОстановлено вручную.")
    except RuntimeError as e:
        print("\nЗАДАНИЕ ПРЕРВАНО:", e)
    finally:
        if loco:
            loco.stop()
        if arms and arms.running:
            arms.emergency("остановка программы")
        if arms and arms.body.log:
            import g1_podcast as p
            print("Журнал рук:", p.save_arm_log(arms.body, "mission"))
        if recorder is not None:
            recorder.release()


if __name__ == "__main__":
    main()
