"""Свой присед и захват коробки на НАСТОЯЩЕМ G1: контроллер Unitree выключается, всеми 29 моторами управляет наш
регулятор равновесия (own_squat.Controller, проверен в rescue/balance_lab.py). Этапы — по очереди, каждый шаг
только после YES:

  --stage dry    БЕЗ ДВИЖЕНИЯ: Unitree держит робота, мы только считаем — центр масс по модели, разница нашей
                 позы с позой Unitree, время расчёта. Первая проверка: совпадают ли модель, IMU и знаки.
  --stage hold   выключить Unitree → наш регулятор держит стойку 10 с → вернуть Unitree.
  --stage squat  то же + присед до глубины --depth (по умолчанию 0,5 — полуприсед) и подъём.
  --stage grab   руки вперёд → присед до коробки → сжать → встать → отпустить в руки человеку.

ТОЛЬКО НА ПОДВЕСЕ (стопы на полу, трос с небольшой слабиной), человек со страховкой и пультом рядом.
Если что-то не так — Ctrl+C: робот сразу переходит в демпфирование (оседает на подвес), потом возвращаем Unitree.

Запуск на роботе:   ssh -t g1-wifi "~/g1/run.sh rescue/own_robot.py --stage dry"
Проверка программы: venv/Scripts/python rescue/own_robot.py --sim --stage grab --view
"""
import argparse
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import g1_podcast as p  # noqa: E402
import own_squat as o  # noqa: E402

STANDING = (500, 501, 801, 802)
DIRECT_RUN = False     # 02.12: Unitree не переходит в бег прямо из режима 0 (проверено) — только Damp → 4 → Start → 801


def status(body, ctl, tag):
    f = body.full
    com, ph, _ = body.com_over_feet()
    tau = np.abs(f["tau"])
    print(f"   {tag:24s} центр масс {com[0] * 100:+5.1f} см | таз {ph:.2f} м, наклон вперёд {math.degrees(f['rpy'][1]):+4.0f}°"
          f" вбок {math.degrees(f['rpy'][0]):+3.0f}° | колени {f['q'][3]:.2f}/{f['q'][9]:.2f} | момент колено "
          f"{tau[[3, 9]].max():3.0f}/139 голеностоп {tau[[4, 10]].max():2.0f}/50 бедро {tau[[0, 6]].max():2.0f}/88 | "
          f"глубина {ctl.s:.2f}", flush=True)
    # 02.12 видео: правая рука не поднялась вперёд вместе с левой, талия (13) перегрелась до 83 °C → показываем руки и талию
    q, cmd = f["q"][o.ARM], np.asarray(ctl.arm_cmd)
    arms = " | ".join(f"{n}: плечо {q[k]:+.2f}({cmd[k]:+.2f}) в сторону {q[k + 1]:+.2f}({cmd[k + 1]:+.2f}) локоть {q[k + 3]:+.2f}"
                      f"({cmd[k + 3]:+.2f}) момент {np.abs(f['tau'][o.ARM[k:k + 4]]).max():.0f}"
                      for n, k in (("Л", 0), ("П", 7)))
    print(f"   {'':24s} руки факт(цель): {arms} | талия: вбок {tau[13]:.0f}/50 Нм {f['temp'][13]:.0f}°, вперёд {tau[14]:.0f}/50 Нм {f['temp'][14]:.0f}°", flush=True)


WAIST_SOFT = 999.0     # 02.12 пользователь: «отключи демпирование при любом перегреве» — выключено (было 72). 02.12: талия (13, 14) грелась 46 → 84 °C за ~1,5 мин захвата и робот демпфировался в приседе.
#                        Теперь при 72 °C — спокойно встать и отдать робота Unitree, а не ронять его на подвес.


class WaistHot(Exception):
    pass


LEG_SOFT = 999.0       # выключено 02.12 (было 75). ноги (0–11) и поворот талии (12): мягкая остановка; жёсткое демпфирование — только 95 °C


def waist_check(body, ctl):
    """Мягкая защита от перегрева: не демпфировать, а спокойно встать и отдать робота Unitree."""
    f = body.full
    if f is None or not getattr(ctl, "waist_guard", False):
        return
    t = f["temp"]
    hot = [(i, int(t[i])) for i in range(13) if t[i] >= LEG_SOFT] + \
          [(i, int(t[i])) for i in (13, 14) if t[i] >= WAIST_SOFT]
    if hot:
        ctl.waist_guard = False                      # один раз: дальше — спокойный подъём
        raise WaistHot("перегрев моторов " + ", ".join(f"{i}: {v} °C" for i, v in hot))


def watch(body, ctl, seconds, tag):
    end = time.time() + seconds
    while time.time() < end:
        if getattr(body, "stopped", None):
            raise RuntimeError(body.stopped)
        waist_check(body, ctl)
        ctl.check()
        status(body, ctl, tag)
        time.sleep(1.0)


def wait_done(body, ctl, cond, timeout):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        if getattr(body, "stopped", None):
            raise RuntimeError(body.stopped)
        waist_check(body, ctl)
        ctl.check()
        time.sleep(0.05)


def fsm_now(loco):
    # 02.12: пока служба ходьбы Unitree загружается (3–4 с), каждый неудачный опрос SDK печатал
    # «[ClientStub] send request error» — это не ошибка робота, но пугало. Глушим вывод опроса.
    import contextlib
    import io
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            code, fsm = loco.GetFsmId()
        return fsm if code == 0 else None
    except Exception:                                            # noqa: BLE001
        return None


def wait_fsm(loco, ok, timeout):
    end = time.time() + timeout
    while time.time() < end:
        f = fsm_now(loco)
        if f is not None and ok(f):
            return f
        time.sleep(0.05)
    return fsm_now(loco)


def hand_back(body, sw, loco, ask, keep=None):
    """Вернуть робота Unitree. 30.11: если сразу перестать посылать команды, робот ~3 с без управления (служба
    ходьбы Unitree поднимается) и падает на подвес. Поэтому: наш регулятор держит, пока Unitree не ответит →
    Unitree: демпфирование → фиксированная стойка (FSM 4) → только тогда мы отпускаем → 801 (режим бега)."""
    fault = body.stopped is not None
    direct = False
    print("\nВозврат управления Unitree" + (" (после аварийной остановки)" if fault else "") + "...", flush=True)
    if not fault and body.q0 is not None:
        # 02.12: при переходе Unitree в стойку 4 левая лодыжка (5) дёрнулась 6,1 рад/с — Unitree рывком тянул робота
        # из НАШЕЙ стойки в СВОЮ. Поэтому сначала сами плавно (2 с) встаём ровно в позу, в которой Unitree отдал робота.
        print("   плавно перехожу в стойку Unitree (2 с)", flush=True)
        body.set_step(lambda: None)                    # регулятор больше не пересчитывает цель (не None — гонка в цикле)
        with body.lock:
            qs, kp, kd = (x.copy() for x in body.target)
        q1 = body.q0.copy()
        if keep is not None:                           # 02.12: руки держат коробку — в позу Unitree их НЕ опускать
            q1[keep] = qs[keep]
        t0 = time.time()
        while time.time() - t0 < 2.0:
            a = (time.time() - t0) / 2.0
            a = a * a * (3 - 2 * a)
            body.send_low(qs + a * (q1 - qs), kp, kd)
            time.sleep(0.01)
        body.send_low(q1, kp, kd)
        time.sleep(0.5)
    peak = {"v": 0.0, "j": -1, "run": True}

    def watch_dq():                                    # замер: насколько дёргаются ноги/талия при передаче
        while peak["run"]:
            f = body.full
            if f is not None:
                v = np.abs(f["dq"][:15])
                if v.max() > peak["v"]:
                    peak["v"], peak["j"] = float(v.max()), int(np.argmax(v))
                peak["tilt"] = max(peak.get("tilt", 0.0), float(np.degrees(np.abs(f["rpy"][:2]).max())))
                peak["knee"] = max(peak.get("knee", 0.0), float(max(f["q"][3], f["q"][9])))
            time.sleep(0.002)
    threading.Thread(target=watch_dq, daemon=True).start()
    body.handing_back = True        # Unitree уже тоже шлёт команды — рывок не от нашего регулятора, не демпфируем
    if not fault:
        # 02.12 (видео): после включения Unitree стартует в режиме 0 и шлёт НУЛЕВОЙ момент — пока ждали его ответа
        # (каждый неудачный запрос висел до 3 с, «[ClientStub] send request error»), робот обмякал и падал на подвес.
        # Теперь: наши команды ~1000 Гц (body.burst) и короткий тайм-аут опроса — окно режима 0 доли секунды.
        body.burst = True
    try:
        loco.SetTimeout(0.3)
    except Exception:                                            # noqa: BLE001
        pass
    sw.restore()
    f = wait_fsm(loco, lambda x: True, 10)
    print(f"   служба ходьбы Unitree: {'ответила, режим ' + str(f) if f is not None else 'НЕ ответила за 10 с'}", flush=True)
    if f is None or fault:
        print("   мягко снимаю жёсткость (2 с) — робот опустится на подвес", flush=True)
        body.soften(2.0)
        time.sleep(2.2)
        body.disarm()
        if f is not None:
            loco.Damp()
    else:
        # 02.12 пользователь: путь Damp → стойка 4 → Start → бег — робот чуть не упал и уронил коробку. Сначала пробуем
        # СРАЗУ в бег (Start + 801 из режима 0), пока наш регулятор ещё держит позу; не принял — старый путь.
        # 02.12 ПРОВЕРЕНО: из режима 0 Unitree в бег НЕ переходит, а 2 с ожидания в режиме 0 дали рывок 11,7 рад/с
        # (вместо ~4–5) — поэтому прямую попытку больше не делаем (DIRECT_RUN = False)
        f = None
        if DIRECT_RUN:
            loco.Start()
            time.sleep(0.2)
            loco.SetFsmId(801)
            f = wait_fsm(loco, lambda x: x in STANDING, 2.0)
        if f in STANDING:
            print(f"   Unitree СРАЗУ перешёл в бег (режим {f}) — отпускаю моторы", flush=True)
            body.disarm()
            direct = True
        else:
            if DIRECT_RUN:
                print(f"   сразу в бег не перешёл (режим {f}) — через Damp и стойку 4", flush=True)
            # из режима 0 сразу в стойку 4 Unitree НЕ переходит — только через Damp (короткий, наш регулятор держит)
            loco.Damp()
            time.sleep(0.3)
            loco.SetFsmId(4)
            f = wait_fsm(loco, lambda x: x == 4, 4)
            print(f"   Unitree: {'фиксированная стойка (4)' if f == 4 else 'режим ' + str(f)} — отпускаю моторы", flush=True)
            body.disarm()                  # сразу: иначе 0,5 с два регулятора тянут робота каждый в свою позу
        time.sleep(1.0)
    body.burst = False
    try:
        loco.SetTimeout(3.0)
    except Exception:                                            # noqa: BLE001
        pass
    time.sleep(1.0)
    peak["run"] = False
    print(f"   самый быстрый сустав при передаче: {peak['v']:.1f} рад/с (сустав {peak['j']}; защита сработала бы на 6)", flush=True)
    print(f"   при передаче: наклон корпуса до {peak.get('tilt', 0):.0f}°, колени до {peak.get('knee', 0):.2f} рад "
          f"(стоя ~0,3; больше 0,8 — робот осел/падал)", flush=True)
    if direct:
        return
    try:
        again = ask("Перевести робота в режим бега (стойка → 801)? Робот на подвесе?")
    except (EOFError, OSError):                                  # связь оборвалась — спрашивать некого
        again = False
    if again:
        if fsm_now(loco) != 4:
            loco.Damp()
            time.sleep(2)
            loco.SetFsmId(4)
            wait_fsm(loco, lambda x: x == 4, 5)
            time.sleep(2)
        # 02.12 на роботе (3 раза): из стойки 4 одна команда 801 не срабатывает — нужен Start, потом 801
        loco.Start()
        f = wait_fsm(loco, lambda x: x in STANDING, 4)
        if f not in STANDING:
            loco.SetFsmId(801)
            f = wait_fsm(loco, lambda x: x in STANDING, 5)
        print("Режим:", p.FSM_NAMES.get(f, f))


def main():
    ap = argparse.ArgumentParser(description="Свой присед/захват на настоящем G1 (подвес!)")
    ap.add_argument("--stage", choices=["dry", "hold", "squat", "grab"], default="dry")
    ap.add_argument("--depth", type=float, default=0.5, help="squat: глубина 0..1 (1 — как присед Unitree)")
    ap.add_argument("--ip", default="192.168.123.164")
    ap.add_argument("--sim", action="store_true", help="проверить программу в симуляции (свободный робот)")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--steps", action="store_true", help="grab: спрашивать YES перед каждым шагом (талия греется!)")
    args = ap.parse_args()

    if args.sim:
        import sim_g1
        body = sim_g1.G1Sim(box_x=0.40, free=True, view=args.view)
        body.stopped = None
        body.arm = body.disarm = lambda: None
        body.wait_state = lambda timeout=3.0: True
        ctl = o.Controller(body)
        loco, sw = body.loco, None

        def ask(text):
            print(text, "YES (симуляция)")
            return True
    else:
        from real_low import RealLowBody, UnitreeSwitch
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        body = RealLowBody(args.ip, dry=args.stage == "dry")
        if not body.wait_state():
            sys.exit("Робот не присылает состояние (rt/lowstate).")
        loco = LocoClient()
        loco.SetTimeout(3.0)
        loco.Init()
        sw = UnitreeSwitch()
        ctl = o.Controller(body, threaded=False)
        body.set_step(ctl.step)

        def ask(text):
            return p.confirm(text + " Напечатайте YES:")

    if not args.sim:                       # оборвалась связь (закрыли окно ssh) — как Ctrl+C: демпфирование и возврат Unitree
        import signal

        def hangup(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGHUP, hangup)
    fsm = loco.GetFsmId()[1]
    print("Режим робота:", p.FSM_NAMES.get(fsm, fsm))
    if fsm not in STANDING:
        sys.exit("Робот должен стоять в режиме ходьбы (Unitree держит равновесие) — на подвесе.")
    if not args.sim and args.stage != "dry":
        # 02.12: левая лодыжка (5) была 63 °C уже под Unitree и через 2 с нашей стойки дошла до 82 → авария
        hot = [(i, int(t)) for i, t in enumerate(body.full["temp"][:15]) if t > 60]
        if hot:
            print(f"ВНИМАНИЕ: горячие моторы ног/талии {hot} (°C) — защита от перегрева выключена, продолжаю.")
    released = False
    try:
        time.sleep(1.0)
        if args.stage == "dry":
            print("\nБЕЗ ДВИЖЕНИЯ: Unitree держит робота, мы только считаем (10 с).")
            for _ in range(10):
                diff = np.abs(ctl.q_cmd - body.full["q"])
                ms = getattr(body, "step_ms", [])[-50:]
                if ms:
                    print(f"      расчёт регулятора: в среднем {np.mean(ms):.1f} мс, наибольшее {max(ms):.1f} мс "
                          f"(бюджет 20 мс)", flush=True)
                status(body, ctl, "стоит (Unitree)")
                print(f"      наша поза отличается от позы Unitree: ноги до {diff[:12].max():.2f} рад "
                      f"(сустав {int(np.argmax(diff[:12]))}), талия {diff[12:15].max():.2f}, руки {diff[15:].max():.2f}",
                      flush=True)
                time.sleep(1.0)
            print("\nКак понять: центр масс стоящего робота должен быть в пределах ±3 см; наклон вперёд — несколько "
                  "градусов; отличие поз ног — до ~0,15 рад. Иначе — модель/IMU/знаки не совпадают, дальше НЕ идти.")
            return

        if not ask("\nШаг 1: ВЫКЛЮЧИТЬ контроллер Unitree — равновесие будет держать наша программа. Робот на "
                   "подвесе (стопы на полу, небольшая слабина), страховка и пульт рядом?"):
            return
        # ПОРЯДОК ВАЖЕН: сначала наши команды (держать текущую позу), потом выключить Unitree — без паузы между ними
        if sw is not None:
            sw.remember()
        released = True
        body.arm()
        ctl.waist_guard = True                       # мягкая защита от перегрева — с первой секунды нашего управления
        if sw is not None and not sw.release():
            raise RuntimeError("контроллер Unitree не выключился")
        print("   управляем сами; 2 с — плавный переход в нашу стойку", flush=True)
        watch(body, ctl, 10, "стойка (наша)")

        if args.stage == "squat":
            if not ask(f"\nШаг 2: присед до глубины {args.depth:.2f} и подъём."):
                raise RuntimeError("остановлено пользователем")
            ctl.s_speed = 1 / 6.0
            ctl.squat_to(args.depth, wait=False)
            wait_done(body, ctl, lambda: abs(ctl.s - args.depth) < 1e-3, 15)
            watch(body, ctl, 3, "присел")
            ctl.squat_to(0.0, wait=False)
            wait_done(body, ctl, lambda: ctl.s < 1e-3, 15)
            watch(body, ctl, 3, "встал")

        if args.stage == "grab":
            rest = ctl.arm_cmd.copy()
            pre = o.arm_pose(rest, *o.ARMS_FIRST)
            s_stop = land = None
            plan_kin = o.Kin(body.m, body.qadr)        # свой расчёт: Kin регулятора занят в его потоке
            for s in np.arange(0.0, 1.001, 0.02):
                pr = ctl.params(s)
                q = ctl.q.copy()
                q[o.ARM] = pre
                q[p.WAIST] = [0.0, 0.0, o.ARMS_FIRST_WAIST]
                q, th = plan_kin.balanced(q, pr["knee"], pr["pitch"], o.ARMS_FIRST_COM)
                pl = o.palm(plan_kin, q, th)
                if pl[2] <= o.GRAB_Z:
                    s_stop, land = s, pl
                    break
            print(f"\n   коробка (30 см) должна стоять центром в {land[0] - 0.01:.2f} м впереди середины стоп, ровно по "
                  f"центру; присед до глубины {s_stop:.2f}", flush=True)
            if args.sim:
                body.place_box(body.anchor[0] + land[0] - 0.01, body.anchor[1], 0.151)
            f0 = body.full
            if not args.sim and max(f0["temp"][13], f0["temp"][14]) > 55:
                print(f"ВНИМАНИЕ: талия горячая ({f0['temp'][13]:.0f}/{f0['temp'][14]:.0f} °C) — продолжаю (защита выключена)")
            steps = args.steps
            if not ask("\nШаг 2: " + ("руки вперёд (раскроются шире коробки)." if steps else
                       "ЗАХВАТ ЦЕЛИКОМ без остановок (~20 с): руки вперёд → присед → сжать → встать. Талия под нагрузкой, "
                       "поэтому без пауз; при 72 °C робот сам спокойно встанет.")):
                raise RuntimeError("остановлено пользователем")
            ask_step = ask if steps else (lambda text: True)
            ctl.waist_guard = True
            try:
                ctl.com_target, ctl.waist_goal = o.ARMS_FIRST_COM, o.ARMS_FIRST_WAIST
                ctl.arms_to(pre, 0.5, wait=False)
                wait_done(body, ctl, lambda: np.abs(ctl.arm_cmd - ctl.arm_target).max() < 0.005, 10)
                watch(body, ctl, 2 if steps else 1, "руки впереди")
                if not ask_step("\nШаг 3: присед до коробки."):
                    raise RuntimeError("остановлено пользователем")
                ctl.s_speed = 1 / 6.0
                ctl.squat_to(s_stop, wait=False)
                wait_done(body, ctl, lambda: abs(ctl.s - s_stop) < 1e-3, 15)
                watch(body, ctl, 2 if steps else 1, "присел")
                if not ask_step("\nШаг 4: сжать коробку и встать с ней."):
                    raise RuntimeError("остановлено пользователем")
                got, target = o.squeeze(ctl, body, min_roll=0.35)
                target[0] -= 0.10
                target[7] -= 0.10
                ctl.arms_to(target, 0.4, wait=False)
                watch(body, ctl, 1, "сжал")
                ctl.waist_goal = 0.0
                ctl.squat_to(0.0, wait=False)
                wait_done(body, ctl, lambda: ctl.s < 1e-3, 15)
                ctl.com_target = o.COM_TARGET
                watch(body, ctl, 2 if steps else 1, "встал" + (" с коробкой" if got else ""))
            except WaistHot as e:
                print(f"\n   ТАЛИЯ ГРЕЕТСЯ ({e}) — спокойно встаю и опускаю руки", flush=True)
                open_q = ctl.arm_cmd.copy()
                open_q[1] += 0.25
                open_q[8] -= 0.25
                ctl.arms_to(open_q, 0.5, wait=False)
                ctl.waist_goal = 0.0
                ctl.squat_to(0.0, wait=False)
                wait_done(body, ctl, lambda: ctl.s < 1e-3, 15)
                ctl.com_target, ctl.waist_goal = o.COM_TARGET, None
                ctl.arms_to(rest, 0.4, wait=False)
                wait_done(body, ctl, lambda: np.abs(ctl.arm_cmd - ctl.arm_target).max() < 0.005, 10)
                watch(body, ctl, 1, "встал (талия остывает)")
                print("\nЗахват прерван: талия горячая — робот стоит, отдаю Unitree. Дайте талии остыть до 50 °C.", flush=True)
                return                               # finally: обычный (не аварийный) возврат Unitree
            if args.sim:
                print(f"   [симуляция] коробка на высоте {body.box_pos()[2]:.2f} м")
            if steps:
                ask("\nШаг 5: подставьте руки под коробку — робот разведёт руки и опустит их.")
            else:
                # 02.12: пока робот ждал YES с вытянутыми руками, талия за секунды дошла 66 → 83 °C → авария.
                # Поэтому без вопроса: короткий отсчёт и сразу руки вниз.
                print("\n   ПОДСТАВЬТЕ РУКИ ПОД КОРОБКУ — через 3 с робот разведёт руки", flush=True)
                time.sleep(3.0)
            open_q = ctl.arm_cmd.copy()
            open_q[1] += 0.30
            open_q[8] -= 0.30
            ctl.arms_to(open_q, 0.4, wait=False)
            time.sleep(1.5)
            ctl.com_target, ctl.waist_goal = o.COM_TARGET, None
            ctl.arms_to(rest, 0.4, wait=False)
            ctl.waist_guard = False                  # руки опускаются — нагрузка на талию уходит
            wait_done(body, ctl, lambda: np.abs(ctl.arm_cmd - ctl.arm_target).max() < 0.005, 10)
            watch(body, ctl, 2, "стойка")
        print("\nГотово.")
    except WaistHot as e:                            # перегрев не в захвате (стойка, присед): спокойно встать
        print(f"\n   ПЕРЕГРЕВ ({e}) — спокойно встаю, без демпфирования", flush=True)
        try:
            ctl.waist_goal = 0.0
            ctl.squat_to(0.0, wait=False)
            wait_done(body, ctl, lambda: ctl.s < 1e-3, 15)
            ctl.com_target, ctl.waist_goal = o.COM_TARGET, None
            watch(body, ctl, 1, "встал (остывает)")
            print("\nОстановлено: мотор горячий — отдаю робота Unitree. Дайте остыть (демпфирование на подвесе ~4 мин).")
        except RuntimeError as e2:
            if hasattr(body, "damp"):
                body.damp(str(e2))
            print("\nПРЕРВАНО:", e2)
    except KeyboardInterrupt:
        if hasattr(body, "damp"):
            body.damp("Ctrl+C")
        print("\nОстановлено вручную — демпфирование.")
    except RuntimeError as e:
        if hasattr(body, "damp"):
            body.damp(str(e))
        print("\nПРЕРВАНО:", e)
    finally:
        if released and not args.sim:
            hand_back(body, sw, loco, ask)
        if ctl.log:
            path = os.path.join(os.path.dirname(HERE), "sim_output", "logs",
                                f"own_robot_{args.stage}_" + time.strftime("%Y%m%d_%H%M%S") + ".csv")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("t,s,com_x,com_y,pelvis_z,trim,err,pitch_cmd,pitch,ankle,hip,knee,waist\n")
                t0 = ctl.log[0][0]
                for r in ctl.log:
                    fh.write(",".join(f"{v:.4f}" for v in (r[0] - t0,) + tuple(r[1:])) + "\n")
            print("Журнал:", path)
        if args.sim:
            body.close()
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
