"""Поставить G1 после включения (робот висит на подвесе в режиме ZeroTorque) — по шагам, как с пульта.
  1 — демпфирование (FSM 1): суставы становятся «вязкими», робот перестаёт болтаться
  2 — стойка (FSM 4): суставы фиксируются в позе стоя; ноги должны стоять на полу, подвес ещё держит
  3 — режим равновесия (Start, FSM 500): робот сам держит баланс — после этого подвес можно ослабить
Каждый шаг — только после YES. Ctrl+C или любая ошибка — команда Damp (робот мягко обмякает, подвес держит).
Запуск: ssh -t g1-wifi "~/g1/run.sh tools/g1_stand_up.py"
"""
import argparse
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples"))
import g1_podcast as p  # noqa: E402


def status(body, loco):
    s = body.full
    fsm = loco.GetFsmId()[1]
    return (f"режим {p.FSM_NAMES.get(fsm, fsm)} | наклон roll {math.degrees(s['rpy'][0]):+.1f}° "
            f"pitch {math.degrees(s['rpy'][1]):+.1f}° | колени {s['q'][3]:+.2f} {s['q'][9]:+.2f} | "
            f"момент ног {abs(s['tau'][:12]).max():.0f} Н·м")


def watch(body, loco, seconds):
    t0 = time.time()
    while time.time() - t0 < seconds:
        time.sleep(1.0)
        print(f"   {time.time() - t0:3.0f} с | {status(body, loco)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.164")
    args = ap.parse_args()
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    p.init_dds(args.ip)
    loco = LocoClient()
    loco.SetTimeout(3.0)
    loco.Init()
    body = p.RobotBody(args.ip)
    for _ in range(60):
        if body.full is not None:
            break
        time.sleep(0.05)
    if body.full is None:
        sys.exit("Робот не присылает состояние суставов.")
    print("Сейчас:", status(body, loco))
    fsm = loco.GetFsmId()[1]
    if fsm in (500, 501, 801, 802):
        print("Робот уже стоит в режиме равновесия — ничего делать не нужно.")
        return
    roll, pitch = (math.degrees(a) for a in body.full["rpy"][:2])
    if abs(roll) > 20 or abs(pitch) > 20:
        sys.exit("Корпус сильно наклонён — робот лежит или сидит? Эта программа только для робота на подвесе.")
    try:
        if not p.confirm("\nШаг 1: демпфирование. Робот висит на подвесе, вокруг пусто, пульт в руке? "
                         "Напечатайте YES:"):
            return
        loco.Damp()
        watch(body, loco, 2)

        if not p.confirm("\nШаг 2: стойка — суставы зафиксируются в позе стоя. Опустите подвес так, чтобы ступни "
                         "стояли на полу ровно (подвес ещё держит). Готово? Напечатайте YES:"):
            loco.Damp()
            return
        loco.SetFsmId(4)
        watch(body, loco, 4)

        if not p.confirm("\nШаг 3: режим равновесия — робот сам будет держать баланс. Ступни на полу, человек рядом? "
                         "Напечатайте YES:"):
            print("Остаётся в стойке (FSM 4). Не отпускайте подвес — в этой стойке робот баланс НЕ держит.")
            return
        loco.Start()
        watch(body, loco, 6)
        fsm = loco.GetFsmId()[1]
        if fsm in (500, 501, 801, 802):
            print("\nГОТОВО: робот держит равновесие сам. Подвес можно плавно ослабить (не убирать резко), "
                  "страховку держите ещё несколько секунд.")
        else:
            print(f"\nРежим равновесия не включился (сейчас {p.FSM_NAMES.get(fsm, fsm)}). Подвес не отпускайте.")
    except KeyboardInterrupt:
        loco.Damp()
        print("\nОстановлено — команда Damp, робот мягко обмяк. Подвес держит.")
    except Exception:
        import traceback
        traceback.print_exc()
        loco.Damp()
        print("\nОШИБКА — команда Damp.")
    finally:
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
