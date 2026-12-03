"""Тренировка задания по частям: ВЗЯТЬ коробку → ПРОНЕСТИ её, шагая встроенной ходьбой Unitree → ОТДАТЬ человеку.
Ногами и равновесием всё время управляет встроенный (обученный) контроллер Unitree — программа только даёт ему
команды «иди со скоростью…». Руки и талию ведёт наша программа (arms.py): ладони сжимают коробку с боков, пока
каждая не упрётся в стенку, — так робот «чувствует» коробку. Отдаёт, когда человек тянет коробку на себя.

Коробка сначала на удобной высоте (держит человек или стоит на столе/табурете) — проверяем руки и ходьбу с грузом.
Захват прямо с пола — отдельный этап (см. ответ в чате: наклоном туловища кисти до пола не достают).

Каждый этап — только после YES. Ctrl+C — робот останавливается, руки сразу отдаются (коробка упадёт). Экстренно — пульт.
Перед запуском: робот стоит в режиме ходьбы (802), впереди свободно на --walk + 1 м, человек со страховкой и пультом.

Запуск на роботе:   ssh -t g1-wifi "~/g1/run.sh rescue/carry_drill.py --box-height 0.8 --walk 1.0"
Проверка программы: venv/Scripts/python rescue/carry_drill.py --sim
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import g1_podcast as p  # noqa: E402
from arms import BoxArms  # noqa: E402


def ask(text, sim):
    if sim:
        print(text, "YES (виртуальный робот)")
        return True
    return p.confirm(text + " Напечатайте YES:")


class Walker:
    """Встроенная ходьба: команда скорости действует 1 с, повторяем каждые 0,1 с — зависнет программа, робот встанет."""

    def __init__(self, loco, arms):
        self.loco, self.arms = loco, arms

    def go(self, vx, vyaw, seconds):
        end = time.time() + seconds
        try:
            while time.time() < end:
                if self.arms.aborted:
                    raise RuntimeError(f"руки: {self.arms.aborted}")
                self.loco.move(vx, 0.0, vyaw)
                time.sleep(0.1)
        finally:
            self.loco.stop()
        time.sleep(0.8)                                   # дать роботу остановиться и успокоиться


def main():
    ap = argparse.ArgumentParser(description="G1: взять коробку → пронести → отдать (по этапам)")
    ap.add_argument("--ip", default="192.168.123.164")
    ap.add_argument("--sim", action="store_true", help="виртуальный робот")
    ap.add_argument("--box-height", type=float, default=0.8, help="высота центра коробки над полом, м")
    ap.add_argument("--walk", type=float, default=1.0, help="сколько метров пройти с коробкой (0 — стоять на месте)")
    ap.add_argument("--turn", type=float, default=0.0, help="развернуться с коробкой на столько градусов (+ влево)")
    args = ap.parse_args()
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    speed = cfg.get("carry_walk_speed", 0.25)

    if args.sim:
        import sim_mission as sm
        world = sm.World(1)
        world.yaw, world.box = 0.0, (cfg["grasp_dist_m"], 0.0, args.box_height)
        loco, body = sm.FakeLoco(world), sm.VirtualArmsBody(world, cfg)
    else:
        import mission
        loco = mission.Loco(args.ip)
        print("Режим робота:", loco.mode)
        if "стоит" not in loco.mode:
            sys.exit("Робот должен стоять в режиме ходьбы (сейчас: %s)." % loco.mode)
        body = p.RobotBody(args.ip)              # талия держится жёстко (kp 200) — урок 19.11
        time.sleep(1.0)
        if body.full is None:
            sys.exit("Робот не присылает состояние суставов.")
    body.log = []
    arms = BoxArms(body, cfg)
    walker = Walker(loco, arms)
    timeline, t_all = [], time.time()

    def stage(name, fn):
        t = time.time()
        result = fn()
        timeline.append((name, time.time() - t))
        print(f"   {name}: {time.time() - t:.1f} с", flush=True)
        return result

    try:
        if not ask(f"\nЭтап 1: программа заберёт руки и раскроет их шире коробки на высоте {args.box_height:.2f} м.",
                   args.sim):
            return
        arms.start()
        stage("руки раскрыты", lambda: arms.prepare(args.box_height, cfg["box_width_m"]))

        if args.sim:
            print("Этап 2: коробка между ладонями (виртуальная)")
        else:
            print("\nЭтап 2: поставьте коробку между ладонями робота (поддерживайте её снизу) и нажмите Enter...",
                  end=" ", flush=True)
            sys.stdin.buffer.readline()
        if not stage("захват", arms.grasp):
            print("Коробку не нащупал — ладони сжались до конца без касания. Руки отданы роботу.")
            return
        print("   держу коробку (поддержку можно убрать)", flush=True)
        time.sleep(1.0)

        if args.walk > 0 or args.turn:
            if not ask(f"\nЭтап 3: робот пойдёт вперёд на {args.walk:.1f} м со скоростью {speed:.2f} м/с"
                       + (f" и развернётся на {args.turn:.0f}°" if args.turn else "") + " с коробкой. "
                       "Впереди свободно, страховка рядом?", args.sim):
                arms.open_and_rest()
                return
            if args.walk > 0:
                stage("проход с коробкой", lambda: walker.go(speed, 0.0, args.walk / speed))
            if args.turn:
                w = math.copysign(0.4, args.turn)
                stage("разворот", lambda: walker.go(0.0, w, math.radians(abs(args.turn)) / 0.4))
            print("   коробка в руках" if not arms.aborted else f"   руки: {arms.aborted}", flush=True)

        if not ask("\nЭтап 4: робот протянет коробку. Встаньте перед ним и потяните коробку на себя.", args.sim):
            arms.open_and_rest()
            return
        stage("протянул", arms.present)
        if args.sim:
            body.world.presenting_since = time.time()
        taken = stage("ждал, пока возьмут", lambda: arms.wait_taken(cfg["taken_timeout_s"]))
        print("   коробку взяли" if taken else "   не дождался — отпускаю", flush=True)
        stage("отпустил", arms.open_and_rest)
        stage("шаг назад", lambda: walker.go(-0.2, 0.0, 1.25))
        print("\nИТОГ: " + " | ".join(f"{n} {s:.1f} с" for n, s in timeline) + f" | ВСЕГО {time.time() - t_all:.1f} с")
    except KeyboardInterrupt:
        print("\nОстановлено вручную — робот стоит, руки отданы.")
    except RuntimeError as e:
        print("\nПРЕРВАНО:", e)
    finally:
        loco.stop()
        if arms.running:
            arms.emergency("остановка программы")
        if body.log:
            print("Журнал рук:", p.save_arm_log(body, "carry_drill"))
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
