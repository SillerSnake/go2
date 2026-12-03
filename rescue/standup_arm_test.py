"""Проверка №1 для захвата с пола приседом Unitree: СЛУШАЮТСЯ ЛИ РУКИ, пока робот встаёт из демпфирования (706).
Без коробки. От ответа зависит весь способ: в демпфировании руки обмякают (проверено 30.11), и поднять коробку можно
только если во время подъёма 706 команды рукам (rt/arm_sdk) снова работают.

  1 — присед 706; ждём, пока Unitree сам уйдёт в демпфирование (~7,4 с). Руками НЕ управляем.
  2 — команда «встать» (706). Как только робот начал вставать — плавно (0,5 с) забираем руки, повторяя их текущее
      положение; талию ведём к положению стоя (arm_sdk забирает и талию). Через 1 с — левый локоть +0,15 рад и обратно.
      Итог: локоть сдвинулся? (≥0,10 рад из 0,15, ошибка < 0,05) → «руки СЛУШАЮТСЯ при подъёме».
  3 — после подъёма руки плавно отдаются роботу.
Запуск: ssh -t g1-jetson "~/g1/run.sh rescue/standup_arm_test.py"
Проверка программы: venv/Scripts/python rescue/standup_arm_test.py --sim
Перед запуском: робот в 802, на подвесе (стопы на полу), вокруг 1 м пусто, страховка и пульт рядом.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import g1_podcast as p  # noqa: E402
from damp_grab import DT, Arms, wait_for  # noqa: E402
from floor_grab import STANDING, FsmPoll  # noqa: E402

ELBOW = p.LEFT_ARM[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.164")
    ap.add_argument("--sim", action="store_true", help="проверить программу в симуляции (sim_g1)")
    args = ap.parse_args()
    if args.sim:
        import sim_g1
        body = sim_g1.G1Sim(box_x=5.0)
        loco = body.loco

        def ask(text):
            print(text, "YES (симуляция)")
            return True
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

        def ask(text):
            return p.confirm(text + " Напечатайте YES:")

    fsm = loco.GetFsmId()[1]
    print("Режим робота:", p.FSM_NAMES.get(fsm, fsm))
    if fsm not in STANDING:
        sys.exit("Робот должен стоять в режиме ходьбы.")
    hot = body.full["temp"][:15].max()
    print(f"Самый горячий мотор ног/талии: {hot:.0f} °C")
    if hot > 70:
        sys.exit("Моторы ног горячие (> 70 °C) — дайте роботу остыть на подвесе в демпфировании.")
    waist_stand = float(body.full["q"][p.WAIST[2]])
    arms = Arms(body)
    body.log = []                                   # журнал команд и положения рук — для разбора
    result = None
    poll = None
    try:
        if not ask("\nШаг 1: присед 706, робот сам уйдёт в демпфирование (~7 с). Руками не управляю. "
                   "Робот на подвесе, страховка и пульт рядом?"):
            return
        loco.SetFsmId(706)
        poll = FsmPoll(loco)
        if not wait_for(lambda: poll.fsm in (0, 1), 12):
            raise RuntimeError("робот не ушёл в демпфирование за 12 с")
        time.sleep(1.0)
        s = body.full
        print(f"   сидит в демпфировании: колени {s['q'][3]:.2f}/{s['q'][9]:.2f}, талия {s['q'][p.WAIST[2]]:+.2f}, "
              f"корпус {math.degrees(s['rpy'][1]):+.0f}°", flush=True)
        if not ask("\nШаг 2: встать (706); во время подъёма — заберу руки и шевельну левым локтем на 0,15 рад."):
            raise RuntimeError("остановлено пользователем — робот сидит")
        loco.SetFsmId(706)
        t_up = time.time()
        if not wait_for(lambda: poll.fsm == 706, 3):
            raise RuntimeError("подъём не начался (режим не 706)")
        print(f"   начал вставать ({time.time() - t_up:.1f} с) — забираю руки", flush=True)
        arms.take(ramp_s=0.5)
        arms.monitor.MAX_TILT, arms.monitor.MAX_WAIST_DRIFT, arms.monitor.MAX_LAG = math.radians(60), 10.0, 0.6
        arms.monitor.SHAKE_FLIPS = 12
        # 01.12: запястье дёрнулось 1,35 рад/с сразу после захвата — сторож прервал, ответа нет. Первые 1,5 с скорость
        # только записываем (руки из обмякшего положения становятся жёсткими), прерываем лишь по отставанию/наклону
        arms.monitor.MAX_EXTRA_SPEED = 6.0
        waist_from = float(arms.cmd[p.WAIST[2]])
        t_take = time.time()

        def guide(extra=0.0):
            k = min(1.0, (time.time() - t_up) / 6.0)
            target = arms.cmd.copy()
            target[p.WAIST[2]] = waist_from + (waist_stand - waist_from) * k * k * (3 - 2 * k)
            target[ELBOW] = arms.rest[ELBOW] + extra
            arms.tick(target, 0.6)

        lag_max = 0.0
        while time.time() - t_take < 1.5:                               # руки забраны — пусть устоятся
            guide()
            if time.time() - t_take > 0.8:
                lag_max = max(lag_max, float(np.abs(body.full['q'][p.LEFT_ARM + p.RIGHT_ARM] - arms.cmd[p.LEFT_ARM + p.RIGHT_ARM]).max()))
        print(f'   руки держат нашу позу? наибольшее отставание за 0,8–1,5 с: {lag_max:.3f} рад', flush=True)
        arms.monitor.MAX_EXTRA_SPEED = 1.5
        q0 = float(body.full["q"][ELBOW])
        t_test = time.time()
        while time.time() - t_test < 1.2:                               # локоть +0,15
            guide(0.15)
        q1 = float(body.full["q"][ELBOW])
        err = abs(q1 - arms.cmd[ELBOW])
        moved = q1 - q0
        while time.time() - t_test < 2.4:                               # и обратно
            guide(0.0)
        ok = moved > 0.10 and err < 0.05
        result = ok
        print(f"\n   ИТОГ: во время подъёма (на {t_test - t_up:.1f}–{t_test - t_up + 1.2:.1f} с) локоть сдвинулся на "
              f"{moved:+.2f} рад из 0,15, ошибка {err:.3f} — "
              + ("РУКИ СЛУШАЮТСЯ при подъёме из демпфирования" if ok else "руки НЕ слушаются при подъёме"),
              flush=True)
        while time.time() - t_up < 12 and (poll.fsm not in STANDING or time.time() - t_up < 6.8):
            guide(0.0)
        print("   " + ("стоит" if poll.fsm in STANDING else f"НЕ встал (режим {poll.fsm})"), flush=True)
        back = arms.cmd.copy()
        while arms.weight > 0.0:
            arms.tick(back, 0.5, weight_target=0.0)
        print("Готово, руки отданы роботу.")
    except KeyboardInterrupt:
        if arms.cmd is not None:
            arms.release()
        print("\nОстановлено вручную — руки отданы роботу.")
    except RuntimeError as e:
        if arms.cmd is not None:
            arms.release()
        print("\nПРЕРВАНО:", e, "— руки отданы роботу.")
    finally:
        try:
            wait_for(lambda: loco.GetFsmId()[1] != 706, 10)              # подъём ещё идёт — дождаться, потом спрашивать
            fsm = loco.GetFsmId()[1]
            if fsm not in STANDING:
                print("Робот не стоит (режим", p.FSM_NAMES.get(fsm, fsm), ").")
                if ask("Поднять встроенным подъёмом (Damp → 706)? Страховка держит?"):
                    loco.Damp()
                    time.sleep(1.5)
                    loco.SetFsmId(706)
                    time.sleep(1 if args.sim else 8)
                    print("Режим:", p.FSM_NAMES.get(loco.GetFsmId()[1], loco.GetFsmId()[1]))
        except Exception as e:                                          # noqa: BLE001
            print("Не удалось проверить режим:", e)
        if result is not None and not args.sim:
            import json
            cfg = os.path.join(HERE, "config.json")
            with open(cfg, encoding="utf-8") as f:
                c = json.load(f)
            c["standup_arms_ok"] = bool(result)
            with open(cfg, "w", encoding="utf-8") as f:
                json.dump(c, f, ensure_ascii=False, indent=2)
            print("Записано в config.json: standup_arms_ok =", bool(result))
        if body.log and not args.sim:
            print('Журнал рук:', p.save_arm_log(body, 'standup_arm_test'))
        if args.sim:
            body.close()
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
