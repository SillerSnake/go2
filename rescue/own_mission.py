"""G1, полная миссия IT Fest RoboCup Rescue (02.12): сам найти коробку на полу, подойти, присесть СВОИМ равновесием
(без демпфирования Unitree), взять коробку, встать, вернуть ходьбу Unitree, НЕ выпуская коробку, найти человека,
подойти и отдать ему коробку.

Части:
  1. Unitree ходит (режим 802): камера ищет коробку, робот подходит и встаёт так, чтобы центр коробки был
     GRAB_X впереди середины стоп (последние ~0,8 м — вслепую: камера смотрит вниз и коробка уходит из кадра).
  2. Наше управление (rt/lowcmd, real_low + own_squat): руки вперёд → присед → сжать → встать (как own_robot grab).
  3. Руки держат коробку через rt/arm_sdk (ArmHold) ещё ДО включения Unitree → возврат Unitree → режим бега.
     НЕ ПРОВЕРЕНО на роботе: работает ли arm_sdk в стойке 4 и не выпадет ли коробка в короткий Damp (0,3 с).
  4. Unitree ходит, руки держат коробку: найти человека, подойти, «возьмите коробку», ждать, пока потянет, отпустить.

Запуск (на роботе, сначала на подвесе!):
  ~/g1/run.sh rescue/own_mission.py --dry      — только камера: что видит, куда бы пошёл (робот не двигается)
  ~/g1/run.sh rescue/own_mission.py --steps    — YES перед каждой частью (для первых проверок)
  ~/g1/run.sh rescue/own_mission.py            — одно YES в начале, дальше сам (соревнование)
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import cv2  # noqa: F401  — ПЕРВЫМ: на Jetson после mujoco/numpy-библиотек cv2 падает (libgomp: static TLS block)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))

GRAB_X = 0.33           # центр коробки впереди середины стоп для нашего захвата (own_robot grab, по модели)
CAM_X = 0.06            # камера головы впереди середины стоп (по модели G1; уточнить на роботе — см. --dry)
BOX_DEPTH = 0.30        # размер коробки вдоль взгляда робота (до центра — половина)
WAIST_SOFT_MISSION = 999.0  # 02.12 выключено по просьбе пользователя (было 85). 02.12: при 72 °C талия не успевала: присед+сжатие+подъём дают ~+30 °C. Жёсткий предел 95.
PRESS = 0.30            # симуляция 02.12: 0,30 + пальцы + CARRY — 4/4 при сдвиге ±3 см; 02.12: дожим после касания (рад плеча внутрь), сверх 0,08 из squeeze
THUMBS = (0.7, 1.3)     # большой палец Dex3 (суставы 1, 2) — обхватить коробку (g1_squat2: наклон коробки 10° → 0,3°)
CARRY = (-0.70, 1.4)    # прижать коробку к себе после подъёма (плечо, локоть); (-0,55; 1,5) — роняет в симуляции
GIVE_PULL = 0.18        # рад: насколько человек должен сдвинуть руки, тянущие коробку (0,10 — ложные срабатывания)
HOLD_RAMP_S = 0.3      # arm_sdk: вес 0→1 (пока Unitree выключен, он ни на что не влияет — можно быстро)


def clip(x, lo, hi):
    return max(lo, min(hi, x))


class ArmHold:
    """Держать руки (и талию) через rt/arm_sdk, пока ходит Unitree. Состояние берём из RealLowBody (отдельный
    процесс-приёмник), своего подписчика rt/lowstate не заводим (он съедал 77 % ядра)."""

    def __init__(self, body):
        import g1_podcast as p
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        self.p, self.body = p, body
        self.crc = CRC()
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self.pub.Init()
        self.lock = threading.Lock()
        self.q, self.target, self.weight, self.weight_target = None, None, 0.0, 0.0
        self.speed, self.running = 0.4, False
        self.trace = []

    def report(self, t0, tag):
        """Сколько руки отходили от позы удержания после t0 (по секундам)."""
        pts = [(t - t0, d) for t, d in self.trace if t >= t0]
        if not pts:
            return
        by_s = {}
        for t, d in pts:
            by_s[int(t)] = max(by_s.get(int(t), 0.0), d)
        print(f"   руки при «{tag}»: отклонение от удержания по секундам: "
              + " ".join(f"{k}с:{v:.2f}" for k, v in sorted(by_s.items())), flush=True)

    def _send(self, q, weight):
        p = self.p
        for j in p.WAIST + p.LEFT_ARM + p.RIGHT_ARM:
            m = self.cmd.motor_cmd[j]
            kp, kd = (p.WAIST_KP, p.WAIST_KD) if j in p.WAIST else (p.ARM_KP, p.ARM_KD)
            m.q, m.dq, m.tau, m.kp, m.kd = float(q[j]), 0.0, 0.0, kp, kd
        self.cmd.motor_cmd[p.ARM_SDK_WEIGHT].q = float(weight)
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)

    def start(self, q29):
        """Сразу держать позу q29 (вес 1 за HOLD_RAMP_S)."""
        with self.lock:
            self.q, self.target = np.array(q29, float), np.array(q29, float)
            self.weight_target, self.running = 1.0, True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        dt, nxt = 0.02, time.perf_counter()
        while self.running:
            with self.lock:
                self.weight += clip(self.weight_target - self.weight, -dt / HOLD_RAMP_S, dt / HOLD_RAMP_S)
                self.q = self.q + np.clip(self.target - self.q, -self.speed * dt, self.speed * dt)
                q, w = self.q.copy(), self.weight
            self._send(q, w)
            f = self.body.full                       # замер: насколько руки отходят от позы удержания (уронил ли)
            if f is not None and w > 0.5:
                arms = self.p.LEFT_ARM + self.p.RIGHT_ARM
                dev = float(np.abs(f["q"][arms] - q[arms]).max())
                self.trace.append((time.time(), dev))
                if len(self.trace) > 3000:
                    del self.trace[:1000]
            if w == 0.0 and self.weight_target == 0.0:
                self.running = False
            nxt += dt
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def go(self, q29, speed=0.4, timeout=4.0):
        with self.lock:
            self.target, self.speed = np.array(q29, float), speed
        end = time.time() + timeout
        while time.time() < end and np.abs(self.q - self.target).max() > 0.01:
            time.sleep(0.02)

    def release(self, rest29):
        """Развести руки (коробка остаётся у человека), опустить, отдать руки Unitree."""
        p = self.p
        q = self.q.copy()
        q[p.LEFT_ARM[1]] += 0.30
        q[p.RIGHT_ARM[1]] -= 0.30
        self.go(q, 0.8, 2.0)
        self.go(rest29, 0.6, 5.0)
        with self.lock:
            self.weight_target = 0.0
        end = time.time() + 2.0
        while self.running and time.time() < end:
            time.sleep(0.02)


class Hands:
    """Кисти Dex3 (rt/dex3/<side>/cmd): поток 50 Гц шлёт цель. Работают независимо от контроллера Unitree —
    держат коробку и в короткий Damp при возврате ходьбы."""

    def __init__(self):
        import g1_podcast as p
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__MotorCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_
        self.p, self.HandCmd_, self.new_motor = p, HandCmd_, unitree_hg_msg_dds__MotorCmd_
        self.pub = {s: ChannelPublisher(f"rt/dex3/{s}/cmd", HandCmd_) for s in ("left", "right")}
        for pub in self.pub.values():
            pub.Init()
        self.target, self.running = {}, False

    def _send(self, side, q, release):
        motors = []
        for i in range(7):
            m = self.new_motor()
            m.mode = (i & 0x0F) | (0x01 << 4) | ((1 if release else 0) << 7)
            m.q = 0.0 if release else float(q[i])
            m.kp, m.kd = (0.0, 0.0) if release else (self.p.HAND_KP, self.p.HAND_KD)
            motors.append(m)
        self.pub[side].Write(self.HandCmd_(motor_cmd=motors, reserve=[0, 0, 0, 0]))

    def set(self, side, q):
        self.target[side] = np.array(q, float)
        if not self.running:
            self.running = True
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            for side, q in list(self.target.items()):
                self._send(side, q, False)
            time.sleep(0.02)

    def relax(self):
        self.running = False
        time.sleep(0.05)
        for side in ("left", "right"):
            self._send(side, np.zeros(7), True)


class OwnMission:
    def __init__(self, args, cfg):
        self.args, self.cfg = args, cfg
        self.timeline, self.t0 = [], time.time()
        self.released = False
        self.hands = None

    def step(self, name, fn):
        t = time.time()
        print(f"\n== {name}", flush=True)
        r = fn()
        self.timeline.append((name, time.time() - t))
        print(f"   {name}: {time.time() - t:.1f} с", flush=True)
        return r

    def ask_part(self, text):
        if self.args.steps and not self.p.confirm("\n" + text + " Напечатайте YES:"):
            raise RuntimeError("остановлено пользователем")

    # ---------- 1. найти коробку и встать напротив ----------

    def horizontal(self, det):
        """Горизонтальное расстояние от камеры до передней грани коробки — по НИЖНЕМУ краю рамки на полу.
        02.12: у камеры головы (videohub) нет глубины, расстояние по ширине коробки врало (1,32 м при ~1 м: коробка
        больше 0,30 м и обрезана краем кадра). None — нижний край ушёл за кадр (коробка ближе ~1,05 м)."""
        intr = self.mission.intr_source.intr
        x, y, w, h = det.box
        if y + h >= intr.height - 4:
            return None
        down = math.radians(self.cfg["camera_pitch_deg"]) + math.atan2(y + h - intr.cy, intr.fy)
        return self.cfg["camera_height_m"] / math.tan(down)

    def approach_box(self):
        m = self.mission
        box = self.step("поиск коробки", lambda: m.search("box", self.cfg["search_timeout_s"]))
        if box is None:
            raise RuntimeError("коробка не найдена")
        print("   коробка:", box, flush=True)
        # подойти по камере, пока нижний край коробки ещё в кадре (камера видит пол дальше ~1,05 м), точно на неё
        far = 1.15
        box = self.step("подход к коробке", lambda: self.walk_to(far)) or m.last_box
        if box is None:
            raise RuntimeError("коробка ближе ~1,05 м (камера не видит её нижний край) — поставьте её в 1,5–2 м от робота")
        front = self.horizontal(box)
        if front is None:
            raise RuntimeError("коробка слишком близко (нижний край за кадром) — отойдите роботом на 1,5 м и повторите")
        need = GRAB_X - CAM_X - BOX_DEPTH / 2                 # где должна оказаться передняя грань от камеры
        print(f"   передняя грань в {front:.2f} м от камеры, направление {math.degrees(box.bearing):+.1f}° → "
              f"шагнуть вслепую на {front - need:.2f} м", flush=True)
        if self.args.dry:
            return box
        self.step("последний шаг (вслепую)", lambda: m.blind_forward(front - need))
        time.sleep(1.0)                                       # дать роботу встать ровно перед захватом
        return box

    def walk_to(self, stop_horizontal):
        """Mission.approach, но остановка по горизонтальному расстоянию (approach считает по лучу камеры)."""
        m, cfg = self.mission, self.cfg
        lost, last = None, None
        end = time.time() + 60
        while time.time() < end:
            det = m.look("box")
            if det is None:
                lost = lost or time.time()
                if time.time() - lost > 1.5:
                    m.stop()
                    return last
                m.move(0, 0, 0)
                time.sleep(0.1)
                continue
            hz = self.horizontal(det)
            if hz is None:                                    # нижний край ушёл за кадр — ближе нельзя по камере
                m.stop()
                if self.args.dry:
                    print("    [без движения] коробка ближе ~1,05 м (нижний край за кадром)", flush=True)
                return last
            lost, last = None, det
            m.last_box = det
            err = hz - stop_horizontal
            turn = clip(cfg["walk_turn_gain"] * det.bearing, -cfg["walk_max_turn"], cfg["walk_max_turn"])
            if abs(err) < 0.05 and abs(math.degrees(det.bearing)) < cfg["grasp_center_tol_deg"]:
                m.stop()
                return det
            facing = max(0.0, math.cos(det.bearing * 2.5))
            vx = cfg["walk_max_speed"] * clip(err / cfg["slowdown_dist_m"], -0.3, 1.0) * facing
            vx = 0.0 if facing < 0.3 or abs(err) <= 0.05 else math.copysign(max(abs(vx), 0.12), vx)
            if self.args.dry:
                print(f"    [без движения] vx={vx:+.2f} поворот={turn:+.2f} (до точки {err:+.2f} м)", flush=True)
                return det
            m.move(vx, 0, turn)
            time.sleep(0.1)
        m.stop()
        raise RuntimeError("не удалось подойти к коробке")

    # ---------- 2. свой присед и захват ----------

    def grab(self):
        R, o, p = self.R, self.o, self.p
        body = self.body
        f = body.full
        if f is None or not body._proc.is_alive() or time.time() - body.state_t > 0.1:
            raise RuntimeError("данные датчиков робота не приходят — управление НЕ забираю (Unitree держит робота)")
        hot =[(i, int(t)) for i, t in enumerate(f["temp"][:15]) if t > 70]   # 02.12: 60 → 70 по просьбе (мягкая остановка 75)
        if hot:
            print(f"   ВНИМАНИЕ: горячие моторы ног/талии {hot} °C — защита от перегрева выключена, продолжаю", flush=True)
        # регулятор — по СВЕЖЕМУ состоянию (робот только что шёл), как в own_robot перед взятием управления
        ctl = o.Controller(body, threaded=False)
        body.set_step(ctl.step)
        self.ctl = ctl
        time.sleep(0.3)
        rest = ctl.arm_cmd.copy()
        self.rest_arms = rest.copy()
        pre = o.arm_pose(rest, *o.ARMS_FIRST)
        s_stop = self.s_stop
        self.sw.remember()
        self.released = True
        body.arm()
        ctl.waist_guard = True
        if not self.sw.release():
            raise RuntimeError("контроллер Unitree не выключился")
        print("   управляем сами; 2 с — плавный переход в нашу стойку", flush=True)
        R.watch(body, ctl, 3, "стойка (наша)")
        try:
            ctl.com_target, ctl.waist_goal = o.ARMS_FIRST_COM, o.ARMS_FIRST_WAIST
            ctl.arms_to(pre, 0.5, wait=False)
            R.wait_done(body, ctl, lambda: np.abs(ctl.arm_cmd - ctl.arm_target).max() < 0.005, 10)
            R.status(body, ctl, "руки впереди")
            ctl.s_speed = 1 / 6.0
            ctl.squat_to(s_stop, wait=False)
            R.wait_done(body, ctl, lambda: abs(ctl.s - s_stop) < 1e-3, 15)
            R.status(body, ctl, "присел")
            got, target = o.squeeze(ctl, body, min_roll=0.35)
            # 02.12 «прижать коробку силой»: после касания свести руки ещё на PRESS (руки kp 60 → ~12 Нм на плечо,
            # предел мотора 25 — сторож момента не сработает) + большими пальцами Dex3 обхватить коробку
            target[1] -= PRESS
            target[4] += PRESS
            target[8] += PRESS
            target[11] -= PRESS
            target[0] -= 0.10
            target[7] -= 0.10
            ctl.arms_to(target, 0.4, wait=False)
            self.thumbs(True)
            R.watch(body, ctl, 1, "сжал")
            ctl.waist_goal = 0.0
            ctl.squat_to(0.0, wait=False)
            R.wait_done(body, ctl, lambda: ctl.s < 1e-3, 15)
            ctl.com_target = o.COM_TARGET
            if CARRY is not None:                              # прижать коробку к себе (ближе к корпусу)
                carry = ctl.arm_cmd.copy()
                carry[0] = carry[7] = CARRY[0]
                carry[3] = carry[10] = CARRY[1]
                ctl.arms_to(carry, 0.3, wait=False)
                R.wait_done(body, ctl, lambda: np.abs(ctl.arm_cmd - ctl.arm_target).max() < 0.005, 10)
            R.watch(body, ctl, 1, "встал" + (" с коробкой" if got else ""))
        except R.WaistHot as e:
            print(f"\n   ПЕРЕГРЕВ ({e}) — разжимаю руки и спокойно встаю", flush=True)
            q = ctl.arm_cmd.copy()
            q[1] += 0.25
            q[8] -= 0.25
            ctl.arms_to(q, 0.5, wait=False)
            ctl.waist_goal = 0.0
            ctl.squat_to(0.0, wait=False)
            R.wait_done(body, ctl, lambda: ctl.s < 1e-3, 15)
            ctl.com_target, ctl.waist_goal = o.COM_TARGET, None
            ctl.arms_to(rest, 0.4, wait=False)
            R.wait_done(body, ctl, lambda: np.abs(ctl.arm_cmd - ctl.arm_target).max() < 0.005, 10)
            return False
        ctl.waist_guard = False
        return True

    def thumbs(self, close):
        k1, k2 = THUMBS if close else (0.0, 0.0)
        left = np.array([0.0, k1, k2, 0.0, 0.0, 0.0, 0.0])
        right = np.array([0.0, -k1, -k2, 0.0, 0.0, 0.0, 0.0])
        if hasattr(self.body, "send_hand"):                  # симуляция
            self.body.send_hand("left", left)
            self.body.send_hand("right", right)
        elif getattr(self, "hands", None) is not None:
            self.hands.set("left", left)
            self.hands.set("right", right)

    # ---------- 3. вернуть ходьбу Unitree, не выпуская коробку ----------

    def hand_back_holding(self):
        q = self.body.full["q"].copy()
        q[self.o.ARM] = self.ctl.arm_cmd                       # руки — как сжимает наш регулятор (с дожимом)
        q[self.p.WAIST] = self.body.full["q"][self.p.WAIST]
        self.hold.start(q)                                    # arm_sdk ещё до включения Unitree
        time.sleep(HOLD_RAMP_S + 0.1)
        t0 = time.time()
        self.R.hand_back(self.body, self.sw, self.loco.client, lambda text: True, keep=self.o.ARM)
        self.released = False
        fsm = self.R.fsm_now(self.loco.client)
        print("   Unitree:", self.p.FSM_NAMES.get(fsm, fsm), flush=True)
        time.sleep(2.0)
        self.hold.report(t0, "возврат ходьбы")
        if fsm not in self.R.STANDING:
            raise RuntimeError(f"Unitree не перешёл в ходьбу (режим {fsm})")

    # ---------- 4. отнести человеку ----------

    def give_in_place(self):
        """Робот стоит (наш баланс) с коробкой; человек подходит и тянет её на себя → разжать пальцы и руки,
        опустить руки, стоять. Рывок: руки отошли от позы удержания больше GIVE_PULL дольше 0,4 с."""
        R, o, body, ctl = self.R, self.o, self.body, self.ctl
        print("\n   >>> ПОДОЙДИТЕ К РОБОТУ И ПОТЯНИТЕ КОРОБКУ НА СЕБЯ <<<", flush=True)
        self.mission.say("Возьмите, пожалуйста, коробку.")
        R.watch(body, ctl, 2, "держу коробку")            # руки успокоились после подъёма (ложное «взял» в симуляции)
        q0 = body.full["q"][o.ARM].copy()
        end, since, taken = time.time() + 60.0, None, False
        while time.time() < end:
            if body.stopped:
                raise RuntimeError(body.stopped)
            dev = float(np.abs(body.full["q"][o.ARM] - q0).max())
            if dev > GIVE_PULL:
                since = since or time.time()
                if time.time() - since > 0.4:
                    taken = True
                    break
            else:
                since = None
            time.sleep(0.02)
        print("   человек взял коробку — отпускаю" if taken else "   никто не взял за 60 с — отпускаю", flush=True)
        self.thumbs(False)
        time.sleep(0.4)
        q = ctl.arm_cmd.copy()
        q[1] += 0.30
        q[8] -= 0.30
        ctl.arms_to(q, 0.6, wait=False)
        R.wait_done(body, ctl, lambda: np.abs(ctl.arm_cmd - ctl.arm_target).max() < 0.005, 5)
        ctl.waist_goal = None
        ctl.arms_to(self.rest_arms, 0.4, wait=False)
        R.wait_done(body, ctl, lambda: np.abs(ctl.arm_cmd - ctl.arm_target).max() < 0.005, 10)
        if self.hands is not None:
            self.hands.relax()
        R.watch(body, ctl, 2, "стоит, руки опущены")

    def deliver(self):
        m, cfg = self.mission, self.cfg
        if self.args.give_here:
            print("   --give-here: без поиска человека — подойдите к роботу и потяните коробку на себя", flush=True)
        else:
            judge = self.step("поиск человека", lambda: m.search("person", cfg["search_timeout_s"]))
            if judge is None:
                raise RuntimeError("человек не найден")
            print("   человек:", judge, flush=True)
            self.step("подход к человеку", lambda: m.approach("person", cfg["handover_dist_m"]))
        m.say("Возьмите, пожалуйста, коробку.")
        # 02.12: «взял» срабатывало сразу — руки ещё доезжали после возврата ходьбы. Теперь: 1,5 с успокоиться,
        # затем рывок дольше 0,3 с; ждать до 30 с (на показе человек может подойти не сразу)
        time.sleep(1.5)
        q0 = self.body.full["q"].copy()
        end, taken, since = time.time() + 30.0, False, None
        while time.time() < end:
            if np.abs(self.body.full["q"][self.o.ARM] - q0[self.o.ARM]).max() > max(cfg["taken_pull_rad"], 0.10):
                since = since or time.time()
                if time.time() - since > 0.3:
                    taken = True
                    break
            else:
                since = None
            time.sleep(0.02)
        print("   человек взял коробку" if taken else "   не дождался — отпускаю", flush=True)
        self.thumbs(False)
        time.sleep(0.4)
        self.hold.release(self.rest29)
        if self.hands is not None:
            self.hands.relax()
        m.blind_backward(0.25)

    # ---------- всё вместе ----------

    def run(self):
        args, cfg = self.args, self.cfg
        import own_robot as R
        import own_squat as o
        import g1_podcast as p
        self.R, self.o, self.p = R, o, p
        R.WAIST_SOFT = R.LEG_SOFT = WAIST_SOFT_MISSION
        body = None
        if not args.dry:
            from real_low import RealLowBody, UnitreeSwitch
            body = RealLowBody(args.ip)                       # ПЕРВЫМ: форк приёмника до init_dds и потоков камеры
            if not body.wait_state():
                sys.exit("Робот не присылает состояние (rt/lowstate).")
        # 02.12: vision/mission ТОЛЬКО ПОСЛЕ RealLowBody — если импортировать их раньше, процесс-приёмник состояния
        # сразу падает (TypeError), данные датчиков перестают приходить → защита демпфирует робота
        import vision
        import mission as M
        if body is not None:
            time.sleep(0.5)
            body.full                                         # обновить state_t (он меняется только при чтении)
            if not body._proc.is_alive() or time.time() - body.state_t > 0.1:
                sys.exit("Приём состояния робота остановился — управление НЕ забираю.")
        cam = vision.open_camera(args.camera if args.camera in ("realsense", "videohub") else "opencv", args.ip,
                                 int(args.camera) if args.camera.isdigit() else args.camera, cfg["camera_hfov_deg"])
        grabber = vision.FrameGrabber(cam)
        for _ in range(50):
            if grabber.latest()[0] is not None and cam.intr is not None:
                break
            time.sleep(0.1)
        else:
            sys.exit("Камера не даёт кадров.")
        loco = M.Loco(args.ip)
        self.loco = loco
        print("Режим робота:", loco.mode, flush=True)
        speaker = None if args.no_voice else M.make_speaker(args.ip)
        self.mission = M.Mission(cfg, grabber, cam, None if args.dry else loco, None, speaker, args.dry)
        if args.dry:
            box = self.approach_box()
            print("\n[--dry] Готово: робот не двигался.", box)
            return
        fsm = R.fsm_now(loco.client)
        if fsm not in R.STANDING:
            sys.exit("Робот должен стоять в режиме ходьбы (802), на подвесе или с пультом рядом.")
        self.body, self.sw = body, UnitreeSwitch()
        self.hold = ArmHold(body)
        self.hands = Hands()
        ctl = o.Controller(body, threaded=False)          # только для расчёта глубины; управлять будет новый (grab)
        self.rest29 = body.full["q"].copy()
        # заранее: на какой глубине приседа ладони дойдут до высоты захвата
        rest = ctl.arm_cmd.copy()
        self.rest_arms = rest.copy()
        pre = o.arm_pose(rest, *o.ARMS_FIRST)
        kin = o.Kin(body.m, body.qadr)
        self.s_stop = 0.86
        for s in np.arange(0.0, 1.001, 0.02):
            pr = ctl.params(s)
            q = ctl.q.copy()
            q[o.ARM] = pre
            q[p.WAIST] = [0.0, 0.0, o.ARMS_FIRST_WAIST]
            q, th = kin.balanced(q, pr["knee"], pr["pitch"], o.ARMS_FIRST_COM)
            if o.palm(kin, q, th)[2] <= o.GRAB_Z:
                self.s_stop = s
                break
        print("МИССИЯ: найти коробку → подойти → присесть и взять → вернуть ходьбу с коробкой → отдать человеку.")
        if not p.confirm("Робот на подвесе / вокруг пусто, пульт в руке? Напечатайте YES:"):
            return

        import signal

        def hangup(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGHUP, hangup)
        try:
            if self.args.here:
                print("   --here: коробка уже стоит перед роботом (центр в 0,33 м от середины стоп) — без поиска и подхода")
            else:
                self.approach_box()
            self.ask_part("Часть 2: выключить Unitree, присесть и взять коробку.")
            got = self.step("захват (своё равновесие)", self.grab)
            if not got:
                raise RuntimeError("коробку не взял")
            if self.args.carry:                            # старый путь: ходьба Unitree с коробкой к человеку
                self.ask_part("Часть 3: вернуть ходьбу Unitree, руки держат коробку.")
                self.step("возврат ходьбы с коробкой", self.hand_back_holding)
                self.ask_part("Часть 4: найти человека и отдать коробку.")
                self.deliver()
            else:
                # 03.12: передать коробку на месте, под НАШИМ управлением (без возврата Unitree с коробкой в руках —
                # там Damp и стойка 4, робот качался и ронял коробку); потом просто стоять
                self.step("передача на месте", self.give_in_place)
                if self.p.confirm("\nВернуть управление Unitree (руки пустые)? Напечатайте YES:"):
                    self.R.hand_back(body, self.sw, loco.client, lambda text: True)
                    self.released = False
        except KeyboardInterrupt:
            print("\nОстановлено вручную.", flush=True)
            if self.released:
                body.damp("Ctrl+C")
        except RuntimeError as e:
            print("\nЗАДАНИЕ ПРЕРВАНО:", e, flush=True)
        finally:
            loco.stop()
            if self.released:                                   # сломались в нашей части — вернуть Unitree
                R.hand_back(body, self.sw, loco.client, lambda text: True)
            if self.hold.running:
                self.thumbs(False)
                time.sleep(0.4)
                self.hold.release(self.rest29)
            if self.hands.running:
                self.hands.relax()
        total = time.time() - self.t0
        print("\nИТОГ: " + " | ".join(f"{n} {s:.1f} с" for n, s in self.timeline) + f" | ВСЕГО {total:.1f} с")


def main():
    ap = argparse.ArgumentParser(description="G1: найти коробку на полу, взять своим приседом, отдать человеку")
    ap.add_argument("--camera", default="videohub", help="на G1 — videohub (камера головы; pyrealsense2 на роботе нет)")
    ap.add_argument("--ip", default="192.168.123.164")
    ap.add_argument("--dry", action="store_true", help="только камера и план подхода, робот не двигается")
    ap.add_argument("--steps", action="store_true", help="YES перед каждой частью")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--here", action="store_true",
                    help="коробка уже перед роботом: без поиска/подхода к коробке (человека робот ищет и идёт к нему)")
    ap.add_argument("--give-here", action="store_true", help="не искать человека: отдать тому, кто подойдёт сам")
    ap.add_argument("--carry", action="store_true", help="после захвата вернуть ходьбу Unitree и нести к человеку (старый путь)")
    args = ap.parse_args()
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    OwnMission(args, cfg).run()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
