"""Проверка режима 2 — «присед с удержанием равновесия» (Squat() в документации Unitree; в Python-SDK его нет).
Встроенный присед 706 через ~7,4 с сам отключает робота (демпфирование). Если режим 2 держит присед без отключения —
коробку можно брать в нём спокойно. Руками программа НЕ управляет: только команда режима и наблюдение.

  1 — команда режима 2, затем --hold секунд наблюдаем: режим, колени, талия, наклон таза
  2 — встать: команда 706 (подъём из приседа); если не сработала — Damp и 706 (так робот встаёт всегда)
Запуск: ssh -t g1-wifi "~/g1/run.sh rescue/squat2_test.py"
Перед запуском: робот стоит в 802, вокруг 1 м пусто, человек держит страховку, пульт в руке.
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import g1_podcast as p  # noqa: E402

STANDING = (500, 501, 801, 802)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.164")
    ap.add_argument("--mode", type=int, default=2, help="какой режим проверять")
    ap.add_argument("--hold", type=float, default=15.0)
    args = ap.parse_args()
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    p.init_dds(args.ip)
    loco = LocoClient()
    loco.SetTimeout(2.0)
    loco.Init()
    body = p.RobotBody(args.ip)
    time.sleep(1.0)
    if body.full is None:
        sys.exit("Робот не присылает состояние суставов.")

    def line(t0):
        s, fsm = body.full, loco.GetFsmId()[1]
        print(f"   {time.time() - t0:5.1f} с | режим {fsm} | колени {s['q'][3]:+.2f} {s['q'][9]:+.2f} | талия "
              f"{s['q'][p.WAIST[2]]:+.2f} | таз pitch {math.degrees(s['rpy'][1]):+.0f}° roll "
              f"{math.degrees(s['rpy'][0]):+.0f}°", flush=True)
        return fsm

    fsm0 = loco.GetFsmId()[1]
    print("Режим сейчас:", p.FSM_NAMES.get(fsm0, fsm0))
    if fsm0 not in STANDING:
        sys.exit("Робот должен стоять в режиме ходьбы.")
    if not p.confirm(f"\nШаг 1: команда режима {args.mode} (присед с равновесием?), наблюдение {args.hold:.0f} с. "
                     "Страховка держит, пульт в руке? Напечатайте YES:"):
        return
    try:
        code = loco.SetFsmId(args.mode)
        print("   ответ робота на команду:", code, "(0 — принята)")
        t0 = time.time()
        damped = False
        while time.time() - t0 < args.hold:
            fsm = line(t0)
            damped = damped or fsm in (0, 1)
            time.sleep(0.5)
        fsm = loco.GetFsmId()[1]
        if fsm in STANDING and not damped:
            print(f"\nИТОГ: режим {args.mode} не сработал — робот так и стоит.")
            return
        print(f"\nИТОГ: {'робот ОТКЛЮЧИЛСЯ (демпфирование) — режим не подходит' if damped else 'робот держит этот режим ' + str(int(args.hold)) + ' с БЕЗ отключения'}.")
    except KeyboardInterrupt:
        print("\nОстановлено вручную.")
    finally:
        fsm = loco.GetFsmId()[1]
        if fsm not in STANDING:
            if p.confirm("\nШаг 2: встать (команда 706). Страховка держит? Напечатайте YES:"):
                loco.SetFsmId(706)
                t0 = time.time()
                while time.time() - t0 < 9 and loco.GetFsmId()[1] not in STANDING:
                    line(t0)
                    time.sleep(0.5)
                if loco.GetFsmId()[1] not in STANDING:
                    print("   706 не поднял — Damp и снова 706 (так он встаёт всегда)")
                    loco.Damp()
                    time.sleep(1.5)
                    loco.SetFsmId(706)
                    t0 = time.time()
                    while time.time() - t0 < 9 and loco.GetFsmId()[1] not in STANDING:
                        line(t0)
                        time.sleep(0.5)
                print("Режим:", p.FSM_NAMES.get(loco.GetFsmId()[1], loco.GetFsmId()[1]))
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
