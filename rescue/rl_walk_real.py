"""Проверка НАШЕЙ ходьбы на G1: нейросеть Unitree (rl_walk.py) управляет ногами через rt/lowcmd, Unitree выключен.
Стоит и берёт/отдаёт управление НАШ баланс (own_squat.Controller — проверен на роботе), нейросеть — только шаги:
  1. YES: выключить Unitree, наш баланс держит стойку (как own_robot --stage hold);
  2. YES: нейросеть: на месте 4 с, вперёд --fwd м/с --secs с, на месте 3 с;
  3. остановка, когда ноги на одной высоте → снова наш баланс → вернуть робота Unitree.

  ~/g1/run.sh rescue/rl_walk_real.py               — на подвесе!
  python rescue/rl_walk_real.py --sim              — то же в симуляции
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
import rl_walk as W  # noqa: E402

ARM_KP = np.array([100, 100, 50, 50, 20, 20, 20] * 2, float)     # как в deploy_real/configs/g1.yaml Unitree
ARM_KD = np.array([2, 2, 2, 2, 1, 1, 1] * 2, float)
WAIST_KP, WAIST_KD = 300.0, 3.0
WAIST_WALK = 0.20       # наклон талии при ходьбе (рад): подбор в симуляции — ЦМ корпуса как в модели обучения
FREEZE_S = 1.0         # с: замереть после шагов перед нашим балансом
KEEP_WAIST = True      # после остановки талия остаётся как при ходьбе (баланс её потом медленно ведёт)
BUMPLESS_S = 3.0       # с: безударный переход шаги → наш баланс
BLEND_STOP = 0.5       # с: переход от шагов к нашему балансу (2 с — баланс не успевает, падает вперёд)
WROLL_WALK = -0.15      # талия вбок: в симуляции убирает увод вправо (на роботе может быть не нужно — проверить)


class WalkCtl:
    """Нейросеть шагает ногами; талия и руки держат upper (коробку)."""

    def __init__(self, body, upper29):
        self.body, self.walker = body, W.Walker()
        self.upper = np.array(upper29, float)
        self.kp, self.kd = np.zeros(29), np.zeros(29)
        self.kp[:12], self.kd[:12] = W.KPS, W.KDS
        self.kp[12:15], self.kd[12:15] = WAIST_KP, WAIST_KD
        self.kp[15:], self.kd[15:] = ARM_KP, ARM_KD
        self.target = self.upper.copy()
        self.target[:12] = body.full["q"][:12]
        self.cmd = np.zeros(3)
        self.stats = []
        self.walker.reset()

    def step(self):
        f = self.body.full
        if f is None:
            return
        self.walker.cmd = self.cmd
        quat = W.quat_from_rpy(f["rpy"][0], f["rpy"][1])
        self.target[:12] = self.walker.step(f["q"][:12], f["dq"][:12], f["gyro"], quat)
        self.body.send_low(self.target, self.kp, self.kd)
        self.stats.append((math.degrees(f["rpy"][0]), math.degrees(f["rpy"][1]), float(np.abs(f["dq"][:12]).max())))
        if len(self.stats) > 500:
            del self.stats[:250]

    def report(self, tag):
        if not self.stats:
            return
        s = np.array(self.stats[-50:])
        f = self.body.full
        print(f"   {tag:16s} вбок {s[:, 0].min():+4.0f}..{s[:, 0].max():+4.0f}° вперёд {s[:, 1].min():+4.0f}..{s[:, 1].max():+4.0f}° "
              f"| ноги до {s[:, 2].max():4.1f} рад/с | колени {f['q'][3]:.2f}/{f['q'][9]:.2f} "
              f"| голеностоп {np.abs(f['tau'][[4, 10]]).max():.0f}/50 Нм", flush=True)
        self.stats.clear()


def walk_upper(q_now, waist=WAIST_WALK, wroll=WROLL_WALK, arms_down=False):
    """Цели талии и рук при ходьбе. arms_down — как в проверенном Unitree deploy_real: руки и талия в 0
    (наша симуляция с этим падает вперёд, но она не точная копия робота — проверить на подвесе)."""
    u = np.array(q_now, float).copy()
    u[12:15] = [0.0, wroll, waist]
    if arms_down:
        u[12:] = 0.0
    return u


def feet_level(f):
    """Стопы рядом и на полу: колени и бёдра (вперёд-назад) обеих ног почти одинаковы, колени не согнуты для шага.
    Наш баланс (own_squat) считает обе ноги одинаковыми — переходить на него можно только так (иначе падение)."""
    q = f["q"]
    return abs(q[3] - q[9]) < 0.06 and abs(q[0] - q[6]) < 0.06 and max(q[3], q[9]) < 0.45


class Bumpless:
    """Обёртка тела для регулятора: к его командам ног и талии прибавляется (текущая поза − первая команда),
    убывающая до нуля за decay секунд. Остальное — как у настоящего тела."""

    def __init__(self, body, now, decay):
        self._b, self._now, self._decay = body, now, decay
        self._off, self._t0 = None, None

    def __getattr__(self, name):
        return getattr(self._b, name)

    def send_low(self, q, kp, kd):
        q = np.array(q, float)
        if self._off is None:
            self._off = np.zeros(29)
            idx = list(range(15))
            self._off[idx] = self._b.full["q"][idx] - q[idx]
            self._t0 = self._now()
        k = max(0.0, 1.0 - (self._now() - self._t0) / self._decay)
        k = k * k * (3 - 2 * k)
        self._b.send_low(q + k * self._off, kp, kd)


class Session:
    """Одинаковый сценарий для симуляции и робота. body: full / send_low / set_step; clock: ждать секунды."""

    def __init__(self, body, wait, report_every=1.0):
        self.body, self.wait = body, wait
        import mujoco
        import own_squat as o
        self.o = o
        self.walk = None
        self.kin = o.Kin(body.m, body.qadr)
        foot = {s: mujoco.mj_name2id(body.m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")}
        self.sole = {s: [g for g in self.kin.soles if body.m.geom_bodyid[g] == foot[s]] for s in foot}
        self.blend = None                                  # симуляция: плавный переход (на роботе — RealLowBody)

    def soles(self):
        """Высота и положение вперёд обеих стоп (по модели из углов и наклона IMU): (zl, zr, xl, xr)."""
        f = self.body.full
        d = self.kin.fk(f["q"], f["rpy"][1], f["rpy"][0])
        z = {s: min(d.geom_xpos[g][2] for g in gs) for s, gs in self.sole.items()}
        x = {s: float(np.mean([d.geom_xpos[g][0] for g in gs])) for s, gs in self.sole.items()}
        return z["left"], z["right"], x["left"], x["right"]

    def balance(self, blend=False):
        """Наш баланс (стойка) по текущему состоянию. blend — после шагов: «безударный» переход — обратная связь
        баланса сразу в полную силу, а разница между его симметричной стойкой и текущей позой ног (после шагов
        колени разные: 0,36/0,55) прибавляется к командам и плавно уходит в ноль за BUMPLESS_S."""
        body = self.body
        if blend:
            body = Bumpless(self.body, self.wait.now, BUMPLESS_S)
        ctl = self.o.Controller(body, clock=self.wait.now, threaded=False)
        self.body.set_step(ctl.step)
        return ctl

    def start_walk(self, upper=None):
        self.walk = WalkCtl(self.body, upper if upper is not None else walk_upper(self.body.full["q"]))
        self.body.set_step(self.walk.step)

    def stop_walk(self, timeout=6.0):
        """Команда 0 (шаги на месте), дождаться момента, когда стопы рядом и неподвижны, и только тогда наш баланс."""
        self.walk.cmd = np.zeros(3)
        self.wait(1.6)                                    # два шага на месте — скорость гасится
        t0 = self.wait.now()
        ok = False
        while self.wait.now() - t0 < timeout:
            zl, zr, xl, xr = self.soles()
            if abs(zl - zr) < 0.008 and abs(xl - xr) < 0.05:        # обе стопы на полу и рядом
                ok = True
                break
            self.wait(0.02)
        print(f"   остановка: {'обе стопы на полу рядом' if ok else 'НЕ дождался'} через {self.wait.now() - t0:.1f} с",
              flush=True)
        # 03.12: сразу на наш баланс — падал вперёд (робот ещё качается после шагов, баланс не гасит скорость).
        # Сначала «замереть»: ноги жёстко в текущей позе FREEZE_S с, качание гасит трение о пол; потом наш баланс.
        import sim_g1
        qf = self.body.full["q"].copy()
        qf[12:] = self.walk.upper[12:]
        kp, kd = sim_g1.LOW_KP.copy(), sim_g1.LOW_KD.copy()
        self.body.set_step(lambda: self.body.send_low(qf, kp, kd))
        self.walk = None
        self.wait(FREEZE_S)
        ctl = self.balance(blend=True)
        if KEEP_WAIST:                                    # корпус не выпрямлять резко — талия как при ходьбе
            ctl.waist_goal = float(qf[14])
        return ctl

    def phase(self, seconds, tag):
        t0 = self.wait.now()
        while self.wait.now() - t0 < seconds:
            self.wait(min(1.0, seconds - (self.wait.now() - t0)))
            if self.walk is not None:
                self.walk.report(tag)


def run_sim(args):
    import sim_g1
    sim = sim_g1.G1Sim(box_x=5.0, free=True, threaded=False)
    holder = {"fn": None}
    sim.set_step = lambda fn: holder.update(fn=fn)
    x0 = sim.d.qpos[:2].copy()

    class Wait:
        def __call__(self, dt):
            for _ in range(max(1, int(round(dt / 0.02)))):
                if holder["fn"] is not None:
                    holder["fn"]()
                sim.advance(0.02)
                if sim.d.qpos[2] < 0.5:
                    raise RuntimeError("упал")

        def now(self):
            return sim.sim_t
    ses = Session(sim, Wait())
    raw_send = sim.send_low

    def send_low(q, kp, kd):                              # плавный переход, как RealLowBody._publish
        if ses.blend is not None:
            q0, t0 = ses.blend
            a = min(1.0, (ses.wait.now() - t0) / BLEND_STOP)
            a = a * a * (3 - 2 * a)
            q = q0 + a * (np.asarray(q) - q0)
            if a >= 1.0:
                ses.blend = None
        raw_send(q, kp, kd)
    sim.send_low = send_low

    def where(tag):
        p = sim.d.qpos[:2] - x0
        print(f"      {tag}: вперёд {p[0]:+.2f} м, вбок {p[1]:+.2f} м, таз {sim.d.qpos[2]:.2f} м", flush=True)
    ses.balance()
    ses.phase(3, "стойка (наш баланс)")
    where("стойка")
    ses.start_walk(walk_upper(sim.full["q"], args.waist, args.wroll))
    ses.phase(4, "на месте")
    where("на месте")
    ses.walk.cmd = np.array([args.fwd, 0.0, 0.0])
    ses.phase(args.secs, "вперёд")
    where("вперёд")
    ses.walk.cmd = np.zeros(3)
    ses.phase(3, "на месте")
    ses.stop_walk()
    ses.walk = None
    ses.phase(3, "стоп")
    where("стоп (наш баланс)")


def run_real(args):
    import g1_podcast as p
    import own_robot as R
    from real_low import RealLowBody, UnitreeSwitch
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    body = RealLowBody(args.ip)
    if not body.wait_state():
        sys.exit("Робот не присылает состояние.")
    loco = LocoClient()
    loco.SetTimeout(3.0)
    loco.Init()
    fsm = R.fsm_now(loco)
    print("Режим робота:", p.FSM_NAMES.get(fsm, fsm))
    if fsm not in R.STANDING:
        sys.exit("Робот должен стоять в режиме ходьбы Unitree (802), на подвесе.")
    sw = UnitreeSwitch()
    ask = lambda text: p.confirm(text + " Напечатайте YES:")  # noqa: E731

    class Wait:
        def __call__(self, dt):
            end = time.time() + dt
            while time.time() < end:
                if body.stopped:
                    raise RuntimeError(body.stopped)
                time.sleep(0.02)

        def now(self):
            return time.time()
    ses = Session(body, Wait())
    released = False
    import signal

    def hangup(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP, hangup)
    try:
        if not ask("\nШаг 1: ВЫКЛЮЧИТЬ Unitree — стойку держит наш баланс. Робот на подвесе, стопы на полу?"):
            return
        ses.balance()
        sw.remember()
        released = True
        body.arm()
        if not sw.release():
            raise RuntimeError("Unitree не выключился")
        Wait()(4.0)
        R.status(body, ses.o.Controller(body, threaded=False), "стойка (наш баланс)")
        if not ask(f"\nШаг 2: ШАГИ нейросетью: на месте 4 с, вперёд {args.fwd} м/с {args.secs:.0f} с, на месте 3 с "
                   "(подвес ведите за роботом)."):
            raise RuntimeError("остановлено пользователем")
        body.dq_limit = 20.0                               # шаг ноги — быстрое движение, это не авария
        ses.start_walk(walk_upper(body.full["q"], args.waist, args.wroll, args.unitree_pose))
        ses.phase(4, "на месте")
        if args.fwd > 0:
            ses.walk.cmd = np.array([args.fwd, 0.0, 0.0])
            ses.phase(args.secs, "вперёд")
            ses.walk.cmd = np.zeros(3)
            ses.phase(3, "на месте")
        print("\nОстанавливаюсь (ноги на одной высоте → наш баланс).", flush=True)
        ses.stop_walk()
        ses.walk = None
        body.dq_limit = 6.0
        Wait()(2.0)
        print("\nГотово.")
    except KeyboardInterrupt:
        body.damp("Ctrl+C")
        print("\nОстановлено вручную.")
    except RuntimeError as e:
        print("\nПРЕРВАНО:", e)
    finally:
        if released:
            if ses.walk is not None and body.stopped is None:
                ses.stop_walk()
                body.dq_limit = 6.0
                time.sleep(1.0)
            R.hand_back(body, sw, loco, ask)


def main():
    ap = argparse.ArgumentParser(description="Своя ходьба G1 нейросетью Unitree (подвес!)")
    ap.add_argument("--ip", default="192.168.123.164")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--waist", type=float, default=WAIST_WALK)
    ap.add_argument("--wroll", type=float, default=WROLL_WALK)
    ap.add_argument("--unitree-pose", action="store_true", help="руки и талия в 0 — как в примере Unitree для робота")
    ap.add_argument("--fwd", type=float, default=0.2)
    ap.add_argument("--secs", type=float, default=4.0)
    args = ap.parse_args()
    (run_sim if args.sim else run_real)(args)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
