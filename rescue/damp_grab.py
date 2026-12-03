"""Захват коробки с пола, вариант 2: присесть → робот сам «отключается» (демпфирование) и сидит низко и устойчиво →
спокойно, без спешки, взять коробку → встать встроенным подъёмом Unitree (он работает именно из демпфирования).

Почему: 26.11 выяснилось, что встроенный присед (FSM 706) — это «сесть и отключиться»: через ~7,4 с робот сам уходит
в демпфирование, а команду «встать» до этого не выполняет. Успеть всё за 7 с нельзя — поэтому берём коробку ПОСЛЕ.
Главный вопрос — слушаются ли руки в демпфировании. Программа сначала проверяет это маленьким движением локтя.

Руки: сначала широко и вперёд-вверх (над коленями), потом медленно вниз, пока не упрутся (пол/коробка), потом ладони
сводятся до касания стенок коробки и дожимают. При подъёме талия плавно возвращается в положение стоя.

Запуск: ssh -t g1-wifi "~/g1/run.sh rescue/damp_grab.py --no-box"     (без коробки — где кисти внизу)
        ssh -t g1-wifi "~/g1/run.sh rescue/damp_grab.py"              (коробка на отметке)
Проверка программы: venv/Scripts/python rescue/damp_grab.py --sim
Перед запуском: робот стоит в 802, вокруг 1 м пусто, человек держит страховку, пульт в руке.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import g1_podcast as p  # noqa: E402
import g1_arm_stage_test as st  # noqa: E402
from floor_grab import STANDING, FsmPoll, SimLoco  # noqa: E402
from squat_probe import arms_pose, contact  # noqa: E402

ARM = st.ARM
DT = 0.02
CONFIG = os.path.join(HERE, "config.json")
REACH = (-0.70, 1.00, 0.20)       # плечо вперёд, в стороны, локоть — ладони перед коленями (симуляция)
OPEN_ROLL = 0.60
# ладонь Dex3 смотрит внутрь (на стенку коробки), если поворот запястья = −(плечо в сторону) — по модели
STAND_S = 6.0                    # подъём Unitree из демпфирования длится ~6,2 с (замер 26.11)


class Arms:
    """Руки и талия на 50 Гц со сторожем. Демпфирование здесь — НЕ причина останавливаться (в нём и работаем)."""

    def __init__(self, body):
        self.body, self.cmd, self.weight, self.monitor = body, None, 0.0, None

    def take(self, ramp_s=1.0):
        """Забрать, повторяя за текущим положением суставов (не дёргая), при полном весе — зафиксировать."""
        self.cmd, self.weight = self.body.arm_state(), 0.0
        while self.weight < 1.0:
            q = self.body.arm_state()
            self.cmd[p.WAIST + ARM] = q[p.WAIST + ARM]
            self.weight = min(1.0, self.weight + DT / ramp_s)
            self.body.send_arm(self.cmd, self.weight)
            time.sleep(DT)
        self.rest = self.cmd.copy()
        self.monitor = p.ArmMonitor(self.body)
        self.monitor.MAX_TILT = math.radians(60)
        self.monitor.MAX_WAIST_DRIFT = 0.15
        self.monitor.MAX_LAG = 0.6

    def tick(self, target, speed, weight_target=1.0, ramp_s=1.5):
        self.weight += np.clip(weight_target - self.weight, -DT / ramp_s, DT / ramp_s)
        self.cmd = self.cmd + np.clip(target - self.cmd, -speed * DT, speed * DT)
        self.body.send_arm(self.cmd, self.weight)
        reason = self.monitor.check(self.cmd, self.weight)
        if reason:
            self.release()
            raise RuntimeError(reason)
        time.sleep(DT)

    def go(self, target, speed, timeout=6.0, until=None):
        end = time.time() + timeout
        while time.time() < end:
            self.tick(target, speed)
            if until and until():
                return True
            if np.abs(self.cmd - target)[ARM + p.WAIST].max() < 0.01:
                return True
        return False

    def go_sync(self, target, speed):
        """Все суставы одновременно по прямой (в пространстве суставов), самый дальний — со скоростью speed.
        Так рука идёт ровно по рассчитанному пути, а не «сначала один сустав, потом другой»."""
        start = self.cmd.copy()
        dist = np.abs(target - start)[ARM + p.WAIST].max()
        n = max(1, int(dist / speed / DT))
        for i in range(1, n + 1):
            self.tick(start + (target - start) * (i / n), 10.0)

    def resync(self):
        """Команда рук = их фактическое положение (талию не трогаем)."""
        self.cmd[ARM] = self.body.full["q"][ARM]

    def hold(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            self.tick(self.cmd, 0.5)

    def release(self):
        for _ in range(5):
            self.body.send_arm(self.cmd, 0.0)
        self.weight = 0.0


def wait_for(cond, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def grab_from_floor(body, loco, arms, ask, lag_touch, waist_stand, result, no_box=False):
    """Шаги 1–5: присесть → дождаться демпфирования → проверить руки → путь рук над коленями → сжать коробку →
    встать с ней. Коробка должна быть в ~0,42 м впереди середины стоп. Возвращает (взял ли, поза рук, опрос режима);
    если взял — руки ДЕРЖАТ коробку (arms.cmd), робот стоит."""
    if not ask("\nШаг 1: робот присядет и сам отключится (сядет низко). Вокруг пусто, страховка держит?"):
        raise RuntimeError("остановлено пользователем")
    loco.SetFsmId(706)
    poll = FsmPoll(loco)
    t0 = poll.t0
    if not wait_for(lambda: poll.fsm in (0, 1), 12):
        raise RuntimeError("робот не перешёл в демпфирование за 12 с")
    time.sleep(1.0)                                                     # пусть сядет окончательно
    s = body.full
    print(f"   сидит: колени {s['q'][3]:.2f}/{s['q'][9]:.2f} рад, талия {s['q'][p.WAIST[2]]:+.2f} рад, "
          f"корпус {math.degrees(s['rpy'][1]):+.0f}°", flush=True)

    # Шаг 2: слушаются ли руки в демпфировании — левый локоть на 0,15 рад и обратно
    arms.take()
    test = arms.cmd.copy()
    test[p.LEFT_ARM[3]] += 0.15
    arms.go(test, 0.3, timeout=2)
    arms.hold(0.4)
    err = abs(body.full["q"][p.LEFT_ARM[3]] - arms.cmd[p.LEFT_ARM[3]])
    moved = body.full["q"][p.LEFT_ARM[3]] - arms.rest[p.LEFT_ARM[3]]
    arms.go(arms.rest, 0.3, timeout=2)
    ok = err < 0.05 and moved > 0.10
    print(f"   проверка рук: локоть сдвинулся на {moved:+.2f} рад из 0,15, ошибка {err:.3f} — "
          + ("РУКИ СЛУШАЮТСЯ в демпфировании" if ok else "руки НЕ слушаются в демпфировании"), flush=True)
    result["damp_arms_ok"] = bool(ok)
    if not ok:
        raise RuntimeError("в демпфировании руками управлять нельзя — этот способ не подходит")

    # Шаг 3: путь рук найден в физической симуляции (sim_g1, 29.11): в приседе плечи так низко, что прямо
    # вперёд-вниз кисти прошли бы сквозь пол. Поэтому: согнуть локти → развести руки в стороны и вверх →
    # пронести вперёд над коленями → опустить вперёд-вниз, почти прямые (ладони на высоте ~15 см, перед коленями)
    if not ask("\nШаг 3: руки согнутся, разойдутся в стороны, пройдут над коленями и опустятся вперёд-вниз"
               + (" (без коробки)." if no_box else " по бокам коробки.")):
        raise RuntimeError("остановлено пользователем")

    def pose(pitch, roll, elbow, wrist_roll=None):
        """Обе руки симметрично. wrist_roll=None — плечо yaw и запястья как в исходной позе (пока кисти у пола,
        крутить их нельзя — пальцы цепляют пол), иначе — явно (ладони внутрь, к стенкам коробки)."""
        q = arms_pose(arms.rest, pitch, roll, elbow)
        if wrist_roll is not None:
            left = np.array([pitch, roll, 0.0, elbow, wrist_roll, 0.0, 0.0])
            q[p.LEFT_ARM], q[p.RIGHT_ARM] = left, left * p.MIRROR
        q[p.WAIST] = arms.rest[p.WAIST]
        return q
    lp = arms.rest[p.LEFT_ARM]
    # путь найден поиском по сетке в симуляции с запасом 3 см до пола/колен/коробки и с учётом провисания руки
    path = [(lp[0], lp[1], 1.70), (0.30, OPEN_ROLL, 1.70), (0.40, 0.60, 1.50), (0.40, 0.80, 1.30),
            (0.00, 1.20, 0.90), (-0.20, 1.30, 0.70), (-0.50, 1.20, 0.40), REACH]
    for i, (pt, rl, el) in enumerate(path):
        arms.go_sync(pose(pt, rl, el, None if i < 2 else (-rl if i == len(path) - 1 else 0.0)), 0.35)
        arms.hold(0.3)
        hit = contact(body, arms.cmd, 0.15)
        if hit:
            raise RuntimeError(f"руки упёрлись на шаге пути {i + 1} из {len(path)}: {', '.join(hit)}")
    low = arms.cmd.copy()
    result["damp_reach"] = list(REACH)
    print(f"   руки внизу перед коленями: плечо {REACH[0]:+.2f}, в стороны {REACH[1]:+.2f}, локоть {REACH[2]:.2f}",
          flush=True)

    got = None
    if no_box:
        print("   держу 8 с — отметьте скотчем на полу место между кистями (туда ставить центр коробки)", flush=True)
        arms.hold(8.0)
        for pt, rl, el in reversed(path[:-1]):
            arms.go_sync(pose(pt, rl, el), 0.35)
        arms.go(arms.rest, 0.6)
        hold = arms.cmd.copy()
    else:
        # Шаг 4: свести ладони до касания стенок коробки, дожать, чуть приподнять
        target, done = low.copy(), {"левая": False, "правая": False}
        while not all(done.values()):
            for name, joints, sign in (("левая", p.LEFT_ARM, 1), ("правая", p.RIGHT_ARM, -1)):
                if done[name]:
                    continue
                r = target[joints[1]] * sign - 0.3 * DT
                if r <= 0.20:
                    done[name] = "предел"
                    continue
                target[joints[1]] = r * sign
                target[joints[4]] = -target[joints[1]]                  # ладонь продолжает смотреть внутрь
                if abs(body.full["q"][joints[1]] - arms.cmd[joints[1]]) > lag_touch:
                    done[name] = "касание"
                    target[joints[1]] = (arms.cmd[joints[1]] * sign - 0.08) * sign
            arms.tick(target, 0.6)
        arms.go(target, 0.4, timeout=1)
        got = all(v == "касание" for v in done.values())
        print(f"   ладони: {done}", flush=True)
        hold = target.copy()
        for joints in (p.LEFT_ARM, p.RIGHT_ARM):
            hold[joints[0]] -= 0.20                                     # приподнять коробку
        arms.go(hold, 0.4)
        if hasattr(body, "box_pos"):
            print(f"   [физика] после подъёма рук: коробка на высоте {body.box_pos()[2]:.3f} м (на полу 0.150), "
                  f"касаются её: {', '.join(body.hand_box_contacts()) or 'ничто из рук'}", flush=True)
        if not got:
            print("   коробку не нащупал — встаю без неё", flush=True)
            arms.go(arms.rest, 0.6)
            hold = arms.cmd.copy()

    # Шаг 5: встать встроенным подъёмом, талию плавно в положение стоя, руки держат позу
    if not ask("\nШаг 5: робот встанет" + (" с коробкой." if got else ".") + " Страховка держит?"):
        raise RuntimeError("остановлено пользователем — робот сидит")
    if not got:
        # без коробки руки не нужны: отдать их роботу ДО подъёма — встанет как обычно, сам (руки у бёдер
        # иначе трутся о ноги при подъёме — в симуляции это давало дрожь)
        arms.resync()
        while arms.weight > 0.0:
            arms.tick(arms.cmd, 0.5, weight_target=0.0)
        loco.SetFsmId(706)
        wait_for(lambda: poll.fsm in STANDING, 12)
        print("   " + ("стоит" if poll.fsm in STANDING else f"НЕ встал (режим {poll.fsm})"), flush=True)
        result["damp_grab_ok"] = False
        print("Готово, руки отданы роботу.")
        return False, None, poll
    arms.monitor.MAX_WAIST_DRIFT = 10.0
    loco.SetFsmId(706)
    waist_from, t_up = arms.cmd[p.WAIST].copy(), time.time()
    while time.time() - t_up < 12 and (poll.fsm not in STANDING or time.time() - t_up < STAND_S + 1.0):
        k = min(1.0, (time.time() - t_up) / STAND_S)
        hold[p.WAIST] = waist_from + k * (waist_stand - waist_from)
        arms.tick(hold, 0.5)
        if hasattr(body, "box_pos") and int((time.time() - t_up) * 50) % 50 == 0:
            print(f"   [физика] подъём {time.time() - t_up:3.1f} с: коробка на высоте {body.box_pos()[2]:.2f} м", flush=True)
        lag = np.abs(body.full["q"][p.WAIST] - arms.cmd[p.WAIST]).max()
        if lag > 0.25:
            arms.release()
            raise RuntimeError(f"талия не успевает при подъёме ({lag:.2f} рад)")
    standing = poll.fsm in STANDING
    print("   " + ("стоит" if standing else f"НЕ встал (режим {poll.fsm})")
          + ("" if got is None else f", коробка {'в руках' if got else 'не взята'}"), flush=True)
    result["damp_grab_ok"] = bool(got) and standing
    return got, hold, poll


def main():
    ap = argparse.ArgumentParser(description="G1: взять коробку с пола — присесть, в демпфировании взять, встать")
    ap.add_argument("--ip", default="192.168.123.164")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--physics", action="store_true", help="физическая симуляция MuJoCo (rescue/sim_g1.py)")
    ap.add_argument("--view", action="store_true", help="с --physics: живое окно MuJoCo")
    ap.add_argument("--box-x", type=float, default=0.45, help="с --physics: центр коробки впереди стоп, м")
    ap.add_argument("--damp-arms", choices=["yes", "no"], default="yes",
                    help="с --physics: слушаются ли руки в демпфировании (на роботе пока неизвестно)")
    ap.add_argument("--no-box", action="store_true", help="без коробки: показать, где кисти внизу")
    args = ap.parse_args()
    with open(CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    lag_touch = max(cfg.get("contact_lag_rad", 0.06), 0.08)

    if args.physics:
        import sim_g1
        args.sim = True
        video = os.path.join(sim_g1.VIDEO_DIR, "damp_grab_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
        body = sim_g1.G1Sim(box_x=args.box_x if not args.no_box else 5.0, arm_sdk_in_damp=args.damp_arms == "yes", video=video, view=args.view)
        loco = body.loco
    elif args.sim:
        body, loco = st.VirtualSeatedBody(), SimLoco(damp_after=2.0)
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

    def ask(text):
        if args.sim:
            print(text, "YES (виртуальный робот)")
            return True
        return p.confirm(text + " Напечатайте YES:")

    fsm = loco.GetFsmId()[1]
    print("Режим робота:", p.FSM_NAMES.get(fsm, f"FSM {fsm}"))
    if fsm not in STANDING:
        sys.exit("Робот должен стоять в режиме ходьбы.")
    body.log = []
    waist_stand = body.full["q"][p.WAIST].copy()
    arms, result, t0 = Arms(body), {}, time.time()
    try:
        got, hold, poll = grab_from_floor(body, loco, arms, ask, lag_touch, waist_stand, result, args.no_box)
        if not got:
            return
        if got and not args.sim:
            p.confirm("Подставьте руки под коробку и напечатайте YES — робот её отпустит:")
        arms.resync()                       # рука могла упираться (в бедро/коробку): команда = где она есть, без рывка
        if got:
            open_q = arms.cmd.copy()
            for joints, sign in ((p.LEFT_ARM, 1), (p.RIGHT_ARM, -1)):
                open_q[joints[1]] = (open_q[joints[1]] * sign + 0.25) * sign
            arms.go_sync(open_q, 0.4)
        back = arms.rest.copy()
        back[p.WAIST] = arms.cmd[p.WAIST]
        arms.go_sync(back, 0.4)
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
        print(f"\nПРЕРВАНО на {time.time() - t0:.1f} с: {e} — руки отданы роботу.")
    finally:
        try:
            fsm = loco.GetFsmId()[1]
            if fsm not in STANDING:
                print("Робот не стоит (режим", p.FSM_NAMES.get(fsm, fsm), ").")
                if ask("Поднять робота встроенным подъёмом? Страховка держит?"):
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
            print("Журнал рук:", p.save_arm_log(body, "damp_grab"))
        if args.physics:
            bz = body.box_pos()
            print(f"[физика] коробка: центр на высоте {bz[2]:.2f} м (на полу 0.15), касаются её: "
                  f"{', '.join(body.hand_box_contacts()) or 'ничто из рук'}")
            print("[физика] новые касания рук 7.5–12 с:", sorted({(t, pr) for t, _, pr in body.contact_log if 7.5 < t < 12})[:30])
            body.close()
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
