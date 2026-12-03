"""Захват коробки С ПОЛА через встроенный присед Unitree — одним непрерывным движением, без пауз.
Почему так: наклоном туловища кисти опускаются только до 53 см над полом (замер 24.11). Встроенный присед (FSM 706)
опускает робота почти до пола, но через ~7,9 с робот сам уходит в демпфирование — поэтому всё делается подряд:

  t=0     присесть (встроенный присед, равновесие держит контроллер Unitree)
  t≈3 с   забрать руки (0,7 с), руки вперёд-вниз и широко — снаружи коленей (упёрлись в пол/колени — стоп)
          ладони сводятся, каждая останавливается, упёршись в стенку коробки, и дожимает
          чуть приподнять коробку
  t≤6,3 с встать (встроенный подъём), руки держат коробку
Если робот всё же ушёл в демпфирование — руки сразу отдаются, программа спросит, поднимать ли робота.

Режим --no-box: то же без коробки, руки замирают внизу на ~1,5 с — посмотрите, где кисти касаются пола, и отметьте
это место скотчем: туда ставить коробку (центр коробки — между кистями).

Запуск на роботе:   ssh -t g1-wifi "~/g1/run.sh rescue/floor_grab.py --no-box"
                    ssh -t g1-wifi "~/g1/run.sh rescue/floor_grab.py"
Проверка программы: venv/Scripts/python rescue/floor_grab.py --sim  [--sim-damp 5]
Перед запуском: робот стоит в 802, вокруг 1 м пусто, человек держит страховку, пульт в руке.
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import g1_podcast as p  # noqa: E402
import g1_arm_stage_test as st  # noqa: E402
from squat_probe import FakeLoco, arms_pose, contact  # noqa: E402

ARM = st.ARM
DT = 0.02
CONFIG = os.path.join(HERE, "config.json")
STANDING = (500, 501, 801, 802)
STAND_S = 5.0                   # за сколько секунд вернуть талию из приседа в положение стоя


class FsmPoll:
    """Режим робота каждые 0,1 с (в своём потоке) — чтобы сразу заметить демпфирование."""

    def __init__(self, loco):
        self.loco, self.fsm, self.t0, self.events = loco, loco.GetFsmId()[1], time.time(), []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            time.sleep(0.1)
            try:
                fsm = self.loco.GetFsmId()[1]
            except Exception:
                continue
            if fsm != self.fsm:
                self.events.append((round(time.time() - self.t0, 2), self.fsm, fsm))
                print(f"   [{time.time() - self.t0:4.1f} с] режим {self.fsm} → {fsm}", flush=True)
                self.fsm = fsm


class SimLoco(FakeLoco):
    """Виртуальный присед; damp_after — через сколько секунд после приседа «обмякнуть»."""

    def __init__(self, damp_after=None):
        super().__init__()
        self.damp_after, self.t_squat = damp_after, None

    def SetFsmId(self, fsm):
        if fsm == 706 and self.fsm in STANDING:
            self.fsm, self.t_squat = 706, time.time()
        elif fsm == 706:
            self.fsm = 802

    def GetFsmId(self):
        if self.fsm == 706 and self.damp_after and self.t_squat and time.time() - self.t_squat > self.damp_after:
            self.fsm = 1
        return 0, self.fsm


class Grab:
    def __init__(self, body, poll, args):
        self.body, self.poll, self.args = body, poll, args
        self.cmd = self.weight = None
        self.monitor = None

    def tick(self, target, speed, weight_target=1.0, ramp_s=0.7):
        """Один шаг 50 Гц. Возвращает причину остановки (демпфирование/сторож) или None."""
        if self.poll.fsm in (0, 1):
            self.release()
            return "робот ушёл в демпфирование"
        self.weight += np.clip(weight_target - self.weight, -DT / ramp_s, DT / ramp_s)
        self.cmd = self.cmd + np.clip(target - self.cmd, -speed * DT, speed * DT)
        self.body.send_arm(self.cmd, self.weight)
        reason = self.monitor.check(self.cmd, self.weight)
        if reason:
            self.release()
            return reason
        time.sleep(DT)
        return None

    def release(self):
        for _ in range(5):
            self.body.send_arm(self.cmd, 0.0)
        self.weight = 0.0

    def take(self, ramp_s=0.5):
        """Забрать руки и талию, НЕ мешая роботу: пока вес растёт, команда = где суставы сейчас (повторяем за
        контроллером Unitree), и только при полном весе фиксируем. 26.11: присед ещё наклонял талию (0,24 → 0,40 рад),
        а программа держала её на месте — сторож принял это за уход талии."""
        self.cmd, self.weight = self.body.arm_state(), 0.0
        while self.weight < 1.0:
            if self.poll.fsm in (0, 1):
                self.release()
                raise RuntimeError("робот ушёл в демпфирование")
            q = self.body.arm_state()
            self.cmd[p.WAIST + ARM] = q[p.WAIST + ARM]
            self.weight = min(1.0, self.weight + DT / ramp_s)
            self.body.send_arm(self.cmd, self.weight)
            time.sleep(DT)
        self.rest = self.cmd.copy()
        self.monitor = p.ArmMonitor(self.body)
        self.monitor.MAX_TILT = math.radians(60)        # присед и подъём наклоняют корпус на ~25° — это не авария
        self.monitor.MAX_WAIST_DRIFT = 0.15
        self.monitor.MAX_LAG = 0.6                      # упор в пол/коробку — ожидаемое отставание

    def run_until(self, target, speed, until, deadline, **kw):
        while time.time() < deadline:
            reason = self.tick(target, speed, **kw)
            if reason:
                return reason
            if until():
                return None
        return "не успел (время приседа выходит)"


def main():
    ap = argparse.ArgumentParser(description="G1: взять коробку с пола через встроенный присед")
    ap.add_argument("--ip", default="192.168.123.164")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--physics", action="store_true", help="физическая симуляция MuJoCo (rescue/sim_g1.py)")
    ap.add_argument("--box-x", type=float, default=0.45, help="с --physics: центр коробки впереди стоп, м")
    ap.add_argument("--damp-arms", choices=["yes", "no"], default="yes",
                    help="с --physics: слушаются ли руки в демпфировании (на роботе пока неизвестно)")
    ap.add_argument("--sim-damp", type=float, help="с --sim: обмякнуть через столько секунд после приседа")
    ap.add_argument("--no-box", action="store_true", help="без коробки: показать, где кисти касаются пола")
    ap.add_argument("--settle", type=float, default=2.0, help="раньше этого (с от приседа) руки не забирать")
    ap.add_argument("--latest-take", type=float, default=4.8, help="позже этого забирать руки, даже если присед не закончен")
    ap.add_argument("--reach-pitch", type=float, default=-0.30, help="плечо вперёд-вниз, рад (меньше — выше)")
    ap.add_argument("--open-roll", type=float, default=0.35, help="руки в стороны перед сжатием, рад")
    ap.add_argument("--stand-at", type=float, default=6.8, help="когда (с от приседа) вставать в любом случае")
    args = ap.parse_args()
    with open(CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    lag_touch = max(cfg.get("contact_lag_rad", 0.06), 0.08)       # при движении сустав и так чуть отстаёт

    if args.physics:
        import sim_g1
        args.sim = True
        video = os.path.join(sim_g1.VIDEO_DIR, "floor_grab_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
        body = sim_g1.G1Sim(box_x=args.box_x if not args.no_box else 5.0, arm_sdk_in_damp=args.damp_arms == "yes", video=video)
        loco = body.loco
    elif args.sim:
        body, loco = st.VirtualSeatedBody(), SimLoco(args.sim_damp)
        body.hold_waist = True
    else:
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        p.init_dds(args.ip)
        loco = LocoClient()
        loco.SetTimeout(2.0)
        loco.Init()
        body = p.RobotBody(args.ip)
        time.sleep(1.0)
        if body.full is None:
            sys.exit("Робот не присылает состояние суставов.")
    fsm = loco.GetFsmId()[1]
    print("Режим робота:", p.FSM_NAMES.get(fsm, f"FSM {fsm}"))
    if fsm not in STANDING:
        sys.exit("Робот должен стоять в режиме ходьбы.")
    what = "БЕЗ коробки (покажу, где кисти касаются пола)" if args.no_box else "коробка стоит на отметке перед роботом"
    print(f"\nРобот присядет, опустит руки, {'' if args.no_box else 'возьмёт коробку и '}встанет — всё подряд, ~12 с. "
          f"{what}.")
    if not args.sim and not p.confirm("Вокруг 1 м пусто, страховка держит, пульт в руке? Напечатайте YES:"):
        return
    body.log = []
    waist_stand = body.full["q"][p.WAIST].copy()                        # талия стоя — к ней вернуть при подъёме
    grab = Grab(body, None, args)
    result, t0 = {}, time.time()
    try:
        loco.SetFsmId(706)                                                  # встроенный присед
        poll = FsmPoll(loco)
        grab.poll = poll
        t0 = poll.t0
        # ждать, пока присед закончится: талия и колени перестали двигаться (но не дольше --latest-take)
        quiet_since = None
        while time.time() - t0 < args.latest_take:
            time.sleep(0.02)
            if poll.fsm in (0, 1) or time.time() - t0 < args.settle:
                continue
            moving = np.abs(body.full["dq"][[3, 9] + p.WAIST]).max() > 0.05
            quiet_since = None if moving else (quiet_since or time.time())
            if quiet_since and time.time() - quiet_since > 0.25:
                break
        s = body.full
        print(f"   [{time.time() - t0:4.1f} с] присел{'' if quiet_since else ' (ещё двигается — беру как есть)'}: "
              f"колени {s['q'][3]:.2f}/{s['q'][9]:.2f} рад, талия {s['q'][p.WAIST[2]]:+.2f} рад, "
              f"корпус {math.degrees(s['rpy'][1]):+.0f}°", flush=True)
        if poll.fsm in (0, 1):
            raise RuntimeError("робот обмяк ещё до рук")
        deadline = t0 + args.stand_at
        grab.take()
        reach = arms_pose(grab.rest, args.reach_pitch, args.open_roll, 0.30)
        reach[p.WAIST] = grab.rest[p.WAIST]

        # 1) забрать руки и сразу вести вперёд-вниз, широко; упёрлись (пол/колени) — стоп
        touched = []

        def reached_or_touch():
            nonlocal touched
            touched = contact(body, grab.cmd, 0.15) if grab.weight > 0.9 else []
            return bool(touched) or np.abs(grab.cmd - reach)[ARM].max() < 0.01
        reason = grab.run_until(reach, 1.0, reached_or_touch, deadline)
        if reason:
            raise RuntimeError(reason)
        low = body.full["q"].copy()
        print(f"   [{time.time() - t0:4.1f} с] руки внизу ({'упор: ' + ', '.join(touched) if touched else 'до предела'}), "
              f"плечо {low[p.LEFT_ARM[0]]:+.2f} рад", flush=True)
        result["floor_reach_pitch"] = round(float(low[p.LEFT_ARM[0]]), 3)
        hold = grab.cmd.copy()
        hold[ARM] = low[ARM]                                                # замереть там, где руки сейчас
        grab.cmd = hold.copy()

        if args.no_box:
            show_until = min(time.time() + 1.5, deadline)
            grab.run_until(hold, 0.5, lambda: False, show_until)
            got = None
        else:
            # 2) свести ладони: каждая рука сама останавливается, упёршись в стенку коробки, и дожимает
            done = {"левая": False, "правая": False}
            target = hold.copy()
            roll_min = -0.20
            while not all(done.values()) and time.time() < deadline:
                for name, joints, sign in (("левая", p.LEFT_ARM, 1), ("правая", p.RIGHT_ARM, -1)):
                    if done[name]:
                        continue
                    r = target[joints[1]] * sign - 0.4 * DT                 # 0,4 рад/с внутрь
                    if r <= roll_min:
                        done[name] = "предел"
                        continue
                    target[joints[1]] = r * sign
                    if abs(body.full["q"][joints[1]] - grab.cmd[joints[1]]) > lag_touch:
                        done[name] = "касание"
                        target[joints[1]] = (grab.cmd[joints[1]] * sign - 0.08) * sign   # дожать
                reason = grab.tick(target, 0.8)
                if reason:
                    raise RuntimeError(reason)
            got = all(v == "касание" for v in done.values())
            print(f"   [{time.time() - t0:4.1f} с] ладони: {done}", flush=True)
            # 3) чуть приподнять (плечи вперёд-вверх) — чтобы коробка не волочилась при подъёме
            lift = target.copy()
            for joints in (p.LEFT_ARM, p.RIGHT_ARM):
                lift[joints[0]] -= 0.25
            reason = grab.run_until(lift, 0.8, lambda: np.abs(grab.cmd - lift)[ARM].max() < 0.01, deadline)
            if reason and "не успел" not in reason:
                raise RuntimeError(reason)
            hold = lift

        # 4) встать встроенным подъёмом, руки держат позу
        print(f"   [{time.time() - t0:4.1f} с] встаю", flush=True)
        loco.SetFsmId(706)
        # талию ведём из приседа к положению стоя вместе с подъёмом (подъём Unitree длится ~6 с) — иначе робот
        # вставал бы с туловищем, согнутым на ~23°
        grab.monitor.MAX_WAIST_DRIFT = 10.0
        waist_from, t_up = grab.cmd[p.WAIST].copy(), time.time()
        end = t_up + 12
        while time.time() < end and (poll.fsm not in STANDING or time.time() - t_up < STAND_S + 1.0):
            k = min(1.0, (time.time() - t_up) / STAND_S)
            hold[p.WAIST] = waist_from + k * (waist_stand - waist_from)
            reason = grab.tick(hold, 0.5)
            if not reason:
                lag = np.abs(body.full["q"][p.WAIST] - grab.cmd[p.WAIST]).max()
                reason = f"талия не успевает при подъёме ({lag:.2f} рад)" if lag > 0.25 else None
            if reason:
                grab.release()
                raise RuntimeError(reason)
        standing = poll.fsm in STANDING
        print(f"   [{time.time() - t0:4.1f} с] {'стоит' if standing else 'НЕ встал: режим ' + str(poll.fsm)}"
              + ("" if args.no_box else f", коробка {'в руках' if got else 'НЕ нащупана'}"), flush=True)
        result.update({"floor_grab_ok": bool(got), "floor_fsm_events": poll.events})

        if not args.no_box and got and not args.sim:
            p.confirm("Коробка у робота. Подставьте руки под коробку и напечатайте YES — робот её отпустит:")
        # 5) развести ладони, руки в исходную позу (стоя), отдать
        open_q = hold.copy()
        for joints, sign in ((p.LEFT_ARM, 1), (p.RIGHT_ARM, -1)):
            open_q[joints[1]] = (hold[joints[1]] * sign + 0.25) * sign
        grab.run_until(open_q, 0.8, lambda: np.abs(grab.cmd - open_q)[ARM].max() < 0.01, time.time() + 2)
        back = grab.rest.copy()
        back[p.WAIST] = grab.cmd[p.WAIST]
        grab.run_until(back, 0.6, lambda: np.abs(grab.cmd - back)[ARM].max() < 0.01, time.time() + 5)
        grab.run_until(back, 0.6, lambda: grab.weight <= 0.0, time.time() + 3, weight_target=0.0, ramp_s=1.5)
        print("Готово, руки отданы роботу.")
    except KeyboardInterrupt:
        grab.release() if grab.cmd is not None else None
        print("\nОстановлено вручную — руки отданы роботу.")
    except RuntimeError as e:
        if grab.cmd is not None:
            grab.release()
        print(f"\nПРЕРВАНО на {time.time() - t0:.1f} с: {e} — руки отданы роботу.")
    finally:
        try:
            fsm = loco.GetFsmId()[1]
            if fsm not in STANDING:
                print("Робот не стоит (режим", p.FSM_NAMES.get(fsm, fsm), ").")
                if args.sim or p.confirm("Поднять робота встроенным подъёмом? Страховка держит? Напечатайте YES:"):
                    loco.SetFsmId(706)
                    time.sleep(1 if args.sim and not args.physics else 8)
                    print("Режим:", p.FSM_NAMES.get(loco.GetFsmId()[1], loco.GetFsmId()[1]))
        except Exception as e:
            print("Не удалось проверить режим:", e)
        if result and not args.sim:
            with open(CONFIG, encoding="utf-8") as fh:
                c = json.load(fh)
            c.update(result)
            with open(CONFIG, "w", encoding="utf-8") as fh:
                json.dump(c, fh, ensure_ascii=False, indent=2)
        if body.log:
            print("Журнал рук:", p.save_arm_log(body, "floor_grab"))
        if args.physics:
            bz = body.box_pos()
            print(f"[физика] коробка: центр на высоте {bz[2]:.2f} м (на полу 0.15), касаются её: "
                  f"{', '.join(body.hand_box_contacts()) or 'ничто из рук'}")
            body.close()
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
