"""Настоящий G1 на нашем низкоуровневом управлении (rt/lowcmd, все 29 моторов) — тот же интерфейс, что у
sim_g1.G1Sim(free=True), чтобы own_squat.Controller работал без изменений.

ОПАСНО: при выключенном контроллере Unitree равновесие держит ТОЛЬКО наша программа. Первые испытания — на подвесе.

Безопасность (в цикле 200 Гц, независимо от остальной программы):
  * состояние робота не приходит дольше 0,1 с → демпфирование (kp 0, kd 3: робот мягко оседает на подвес);
  * корпус наклонён: вбок > 20° или вперёд/назад > 50° → демпфирование;
  * момент мотора > 95 % предела дольше 0,5 с или температура > 75 °C → демпфирование;
  * расчёт регулятора упал с ошибкой → демпфирование; Ctrl+C → демпфирование;
  * цели суставов всегда обрезаются по пределам модели (с запасом 0,05 рад);
  * в первые 2 с после включения цель плавно переходит от фактической позы к позе регулятора (без рывка).
"""
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "examples"))
MODEL = os.path.join(ROOT, "vendor", "mujoco_menagerie", "unitree_g1", "g1_with_hands.xml")

TAU_LIMIT = np.array([88, 88, 88, 139, 50, 50] * 2 + [88, 50, 50] + [25, 25, 25, 25, 25, 5, 5] * 2, float)
RATE = 200.0
BLEND_S = 2.0


STATE_LEN = 3 + 29 * 4 + 6          # номер записи, время, mode_machine; q, dq, tau, temp; rpy, gyro


def _receiver(local_ip, buf):
    """Отдельный процесс: принимает rt/lowstate и пишет в общую память (seqlock: номер нечётный во время записи)."""
    import g1_podcast as p
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    p.init_dds(local_ip)
    a = np.frombuffer(buf, dtype=np.float64)
    parent = os.getppid()

    def cb(msg):
        ms = msg.motor_state[:29]
        vals = ([m.q for m in ms] + [m.dq for m in ms] + [m.tau_est for m in ms] + [max(m.temperature) for m in ms]
                + list(msg.imu_state.rpy) + list(msg.imu_state.gyroscope))
        a[0] += 1
        a[1], a[2] = time.time(), msg.mode_machine
        a[3:] = vals
        a[0] += 1

    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(cb, 10)
    while os.getppid() == parent:                              # основная программа закрылась — выйти
        time.sleep(0.5)
    os._exit(0)


class RealLowBody:
    def __init__(self, local_ip, dry=False):
        import mujoco
        import sim_g1
        self.m = mujoco.MjModel.from_xml_path(MODEL)
        jid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.qadr = np.array([self.m.jnt_qposadr[jid(n)] for n in sim_g1.BODY_JOINTS])
        self.vadr = np.array([self.m.jnt_dofadr[jid(n)] for n in sim_g1.BODY_JOINTS])
        rng = np.array([self.m.jnt_range[jid(n)] for n in sim_g1.BODY_JOINTS])
        self.q_lo, self.q_hi = rng[:, 0] + 0.05, rng[:, 1] - 0.05
        self.dry = dry
        self._msg, self._full, self._full_of, self.mode_machine, self.state_t = None, None, None, 0, 0.0
        self.step_ms = []                                     # время расчёта шагов регулятора (для проверки)
        self.target, self.armed, self.stopped = None, False, None
        self.arm_t, self.q0 = 0.0, None
        self.soft_t, self.soft_s = None, 2.0
        self.step_fn, self.step_every, self.step_err = None, int(RATE / 50), None
        self.over_tau_since, self.hot_since = None, None
        self.heat_limit, self.hot_warned = None, 0.0     # None — перегрев не демпфирует (02.12, решение пользователя)
        self.blend_s = BLEND_S                           # переход к нашей цели после arm(); OpenHomie — 0,5 (03.12)
        self.burst = False                               # частая отправка на время возврата Unitree (см. _loop)
        self.dq_limit = 6.0                              # предел скорости ног/талии (рад/с); ходьба нейросетью — 20
        self.handing_back = False          # Unitree уже включён и тоже шлёт команды → рывки суставов не наши
        self.lock = threading.Lock()
        self.log = []
        # Приём состояния — в ОТДЕЛЬНОМ процессе (30.11: приём ~1000 сообщений/с в Python занимал 77 % ядра и
        # тормозил регулятор до 90 мс на шаг). Он пишет свежие значения в общую память. Запускается ДО init_dds.
        import multiprocessing as mp
        self._buf = mp.get_context("fork").RawArray("d", STATE_LEN)
        self._arr = np.frombuffer(self._buf, dtype=np.float64)
        self._seen = -1
        self._proc = mp.get_context("fork").Process(target=_receiver, args=(local_ip, self._buf), daemon=True)
        self._proc.start()
        import g1_podcast as p
        from unitree_sdk2py.core.channel import ChannelPublisher
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        p.init_dds(local_ip)
        self.crc = CRC()
        if sys.platform != "linux":
            self.crc._crc_py = p.fast_crc
        self.cmd = unitree_hg_msg_dds__LowCmd_()
        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()
        self.kin, self.kin_lock = None, threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    # ---------- состояние (из общей памяти) ----------

    @property
    def full(self):
        a = self._arr
        for _ in range(20):                                   # seqlock: нечётный номер — идёт запись, повторить
            seq = a[0]
            if seq <= 0 or int(seq) % 2:
                time.sleep(0.0002)
                continue
            if seq == self._seen:
                return self._full
            data = a.copy()
            if a[0] != seq:                                   # пока копировали, началась новая запись — повторить
                continue
            self._seen = seq
            self.state_t, self.mode_machine = data[1], int(data[2])
            o = 3
            parts = [data[o + 29 * k: o + 29 * (k + 1)] for k in range(4)]
            o += 116
            self._full = {"q": parts[0], "dq": parts[1], "tau": parts[2], "temp": parts[3], "rpy": data[o:o + 3],
                          "gyro": data[o + 3:o + 6], "time": self.state_t}
            return self._full
        return self._full

    def wait_state(self, timeout=3.0):
        end = time.time() + timeout
        while self.full is None and time.time() < end:
            time.sleep(0.02)
        return self.full is not None

    def com_over_feet(self):
        """Центр масс относительно середины стоп — по модели из фактических углов и наклона (IMU)."""
        with self.kin_lock:                              # вызывается и из цикла регулятора, и из основной программы
            if self.kin is None:
                import own_squat
                self.kin = own_squat.Kin(self.m, self.qadr)
            f = self.full
            d = self.kin.fk(f["q"], f["rpy"][1], f["rpy"][0])
            zs = [d.geom_xpos[g][2] for g in self.kin.soles]
            return np.array([self.kin.com_dx(d), 0.0]), float(d.xpos[self.kin.pelvis][2] - min(zs)), 0.0

    # ---------- команды ----------

    def send_low(self, q, kp, kd):
        with self.lock:
            self.target = (np.clip(np.array(q, float), self.q_lo, self.q_hi), np.array(kp, float), np.array(kd, float))

    def arm(self):
        """Начать управлять моторами (контроллер Unitree уже выключен): держать фактическую позу, затем плавно — цель."""
        if self.dry:
            print("   [без движения] моторами не управляю")
            return
        f = self.full
        with self.lock:
            self.q0 = f["q"].copy()
            if self.target is None:
                import sim_g1
                self.target = (self.q0.copy(), sim_g1.LOW_KP.copy(), sim_g1.LOW_KD.copy())
            self.arm_t, self.armed = time.time(), True

    def damp(self, reason):
        if self.stopped is None:
            self.stopped = reason
            print(f"\n!!! ДЕМПФИРОВАНИЕ: {reason}", flush=True)

    def soften(self, seconds):
        """Плавно убрать жёсткость за seconds (вязкость остаётся) — робот мягко опускается на подвес."""
        self.soft_t, self.soft_s = time.time(), seconds

    def disarm(self):
        """Перестать посылать команды (перед возвратом управления Unitree)."""
        self.armed = False

    def set_step(self, fn):
        self.step_fn = fn

    # ---------- цикл 200 Гц: расчёт регулятора (50 Гц), проверки, отправка ----------

    def _safety(self):
        f = self.full
        if f is None or time.time() - self.state_t > 0.1:
            return "робот не присылает состояние (> 0,1 с)"
        r = f["rpy"]
        if abs(r[0]) > math.radians(20) or abs(r[1]) > math.radians(50):
            return f"корпус наклонён: вбок {math.degrees(r[0]):+.0f}°, вперёд {math.degrees(r[1]):+.0f}°"
        # только ноги и талия: руки, сжимающие коробку «силой» (02.12, дожим 0,30 рад), законно упираются в предел
        over = np.abs(f["tau"][:15]) > 0.95 * TAU_LIMIT[:15]
        if over.any():
            self.over_tau_since = self.over_tau_since or time.time()
            if time.time() - self.over_tau_since > 0.5:
                return f"момент на пределе, моторы {list(np.nonzero(over)[0])}"
        else:
            self.over_tau_since = None
        fast = np.abs(f["dq"][:15]) > (99.0 if self.handing_back else self.dq_limit)  # ходьба: шаг ноги — до ~10 рад/с;                  # ноги/талия дёргаются (вибрация от жёсткости) → стоп
        if fast.any():
            return f"слишком быстрое движение суставов {list(np.nonzero(fast)[0])}: до {np.abs(f['dq'][:15]).max():.1f} рад/с"
        # перегрев: 02.12 пользователь (робот его, решение его): «отключи демпирование при любом перегреве» — главное,
        # чтобы показ прошёл. Перегрев больше НЕ демпфирует, только предупреждение раз в 5 с. heat_limit = число °C
        # включает старое поведение обратно. Собственная защита моторов Unitree (порог неизвестен) остаётся.
        hot = f["temp"].max()
        if self.heat_limit is not None and hot > self.heat_limit:
            self.hot_since = self.hot_since or time.time()
            if time.time() - self.hot_since > 1.0:
                return f"перегрев мотора {int(np.argmax(f['temp']))}: {hot:.0f} °C (дольше 1 с)"
        else:
            self.hot_since = None
        if hot > 85 and time.time() - self.hot_warned > 5.0:
            self.hot_warned = time.time()
            print(f"\n   ВНИМАНИЕ: мотор {int(np.argmax(f['temp']))} {hot:.0f} °C (защита от перегрева выключена)", flush=True)
        if self.step_err:
            return f"ошибка регулятора: {self.step_err}"
        return None

    def _loop(self):
        n, nxt = 0, time.perf_counter()
        while True:
            n += 1
            if self.step_fn is not None and n % self.step_every == 0 and self.full is not None and self.stopped is None:
                t0 = time.perf_counter()
                try:
                    self.step_fn()
                except Exception as e:                       # noqa: BLE001
                    self.step_err = repr(e)
                self.step_ms.append((time.perf_counter() - t0) * 1000)
                if len(self.step_ms) > 500:
                    del self.step_ms[:250]
            if self.armed:
                reason = self._safety()
                if reason:
                    self.damp(reason)
                self._publish()
                if self.burst and self.stopped is None:
                    # 02.12: при возврате Unitree его режим 0 шлёт моторам нулевой момент (~500 Гц) — робот обмякал и
                    # падал на подвес. Пока он не встал в стойку 4, шлём ту же готовую команду ещё 4 раза за такт
                    # (~1000 Гц): мотор выполняет последнюю пришедшую, наших становится большинство
                    for _ in range(4):
                        time.sleep(0.001)
                        self.pub.Write(self.cmd)
            nxt += 1 / RATE
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def _publish(self):
        with self.lock:
            q, kp, kd = self.target
        if self.stopped is not None:                         # демпфирование: без жёсткости, только вязкость
            q, kp, kd = self.full["q"], np.zeros(29), np.full(29, 3.0)
        else:
            a = min(1.0, (time.time() - self.arm_t) / self.blend_s) if self.blend_s > 0 else 1.0
            a = a * a * (3 - 2 * a)
            q = self.q0 + a * (q - self.q0)
        if self.soft_t is not None:                          # плавное снятие жёсткости
            k = max(0.0, 1.0 - (time.time() - self.soft_t) / self.soft_s)
            kp, kd = kp * k, np.maximum(kd, 3.0)
        c = self.cmd
        c.mode_pr, c.mode_machine = 0, self.mode_machine     # голеностоп: pitch/roll
        for i in range(29):
            mc = c.motor_cmd[i]
            mc.mode, mc.q, mc.dq, mc.tau, mc.kp, mc.kd = 1, float(q[i]), 0.0, 0.0, float(kp[i]), float(kd[i])
        c.crc = self.crc.Crc(c)
        self.pub.Write(c)


class UnitreeSwitch:
    """Выключить / снова включить встроенный контроллер Unitree (служба motion switcher)."""

    def __init__(self):
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        self.msc = MotionSwitcherClient()
        self.msc.SetTimeout(5.0)
        self.msc.Init()
        self.name = None

    def current(self):
        code, data = self.msc.CheckMode()
        return (data or {}).get("name", "") if code == 0 else None

    def release(self):
        """Выключить Unitree. Наши команды к этому моменту УЖЕ идут (body.arm() вызывается ДО release):
        30.11 программа ждала 0,5 с после ReleaseMode, прежде чем включить свои моторы, — робот за это время начал
        падать, защита сработала, он обмяк на подвесе."""
        print(f"   контроллер Unitree сейчас: {self.name!r}", flush=True)
        self.msc.ReleaseMode()
        for _ in range(20):
            if not self.current():
                return True
            time.sleep(0.1)
            self.msc.ReleaseMode()
        return not self.current()

    def remember(self):
        self.name = self.current()
        return self.name

    def restore(self):
        """Включить Unitree снова; 30.11 первая попытка вернула 7002 — повторять, пока режим не включится."""
        name = self.name or "ai"
        for _ in range(10):
            code, _ = self.msc.SelectMode(name)
            for _ in range(10):                               # 02.12: опрашивать часто (было: ждать 1 с) — каждая
                time.sleep(0.1)                               # секунда в режиме 0 Unitree = робот обмякает
                if self.current() == name:
                    print(f"   контроллер Unitree снова включён ({name!r})", flush=True)
                    return True
            print(f"   включение Unitree: ответ {code}, повторяю", flush=True)
            time.sleep(1.0)
        print("   НЕ удалось включить Unitree — нужен перезапуск робота", flush=True)
        return False
