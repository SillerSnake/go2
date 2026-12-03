"""OpenHomie на НАСТОЯЩЕМ G1: ноги — нейросеть OpenHomie (numpy, homie_walk), руки и талия — наши. Без Unitree
во время работы: управление принимаем у стоящего робота (режим ходьбы Unitree) и в конце — садимся (по умолчанию)
или возвращаем Unitree.

Ступени (каждое движение — только после YES):
  dry    — БЕЗ ДВИЖЕНИЯ: Unitree держит робота, мы читаем датчики, гоняем сеть, печатаем, что бы она сделала.
  stand  — принять управление, постоять на OpenHomie (--secs), сесть.
  grab   — принять управление, присесть и взять коробку с пола (коробка по рулетке: --box-x перед тазом),
           встать, ждать, пока человек потянет коробку → разжать руки, руки вниз, сесть.

Проверка того же кода в симуляции (физика идёт шагами, переход от «Unitree» — как на роботе):
  python rescue/homie_robot.py --sim --stage grab
На роботе:
  ~/g1/run.sh rescue/homie_robot.py --stage dry

Безопасность (кроме защит real_low.RealLowBody: нет состояния 0,1 с, наклон вбок > 20° / вперёд > 50°,
момент ног на пределе 0,5 с, ошибка регулятора, Ctrl+C → демпфирование):
  * скорость суставов ног/талии — предел DQ_LIMIT (по замеру в симуляции: × запас);
  * чёрный ящик: каждые 20 мс — время, команда, наклон, гироскоп, q, dq, моменты, температуры, цели →
    sim_output/logs/homie_robot_*.npz (и при аварии);
  * в конце — «сесть»: таз плавно вниз до 0,30 м, затем жёсткость плавно в 0 за 3 с (страхующие держат).
"""
import argparse
import math
import os
import sys
import time

try:                       # Jetson: cv2 ПЕРВЫМ, до mujoco (иначе libgomp: «cannot allocate memory in static TLS block»)
    import cv2  # noqa: F401
except ImportError:
    pass
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "examples"))
import homie_grab_lab as G  # noqa: E402
import homie_walk as H  # noqa: E402

# с: переход от позы Unitree к целям сети. 03.12 симуляция: 0 / 0,3 / 1,0 с — стоит, 2,0 с (как было в RealLowBody)
# — падает вперёд: пока цель «размазана», сеть не видит результата своих действий
BLEND_S = float(os.environ.get("BLEND_S", 0.5))
DQ_LIMIT = 20.0           # рад/с, ноги и талия: шаг сети, когда человек тянет коробку, — до 14,6 (симуляция 03.12)
START_TILT = 15.0         # °: при старте корпус должен быть почти вертикально (вбок < 15°, вперёд < 25°)
STAND_UP_V = 0.08         # м/с: подъём таза из приседа сетью
H0_MAX = 0.82             # м: выше сеть не просим (обучена на 0,74 и ниже — проверено dry)
SIT_H = 0.30              # м: высота таза «сесть» перед снятием жёсткости
GIVE_PULL = 0.06          # рад: человек тянет — сумма отклонений плеч от цели выросла на столько
GIVE_CLOSE = 0.05         # рад: коробку вынули из рук — обе руки сошлись внутрь (плечо вбок) на столько
GIVE_KP = float(os.environ.get("GIVE_KP", 60.0))           # жёсткость плеча вперёд-назад на время ожидания передачи
GIVE_HOLD_S = 0.25
GIVE_WAIT_S = 90.0
PALMS = {"stub": 0.10, "dex3": 0.08}   # середина кисти от wrist_yaw_link (заглушка / ладонь Dex3)
WRIST = [19, 20, 21, 26, 27, 28]


def grab_args(a):
    """Параметры захвата с пола — те же, что в симуляции (homie_sweep 03.12: 6/6 с кистями-заглушками)."""
    return argparse.Namespace(mode="floor", table=0.75, h=0.30, h_table=0.74, waist=0.5, x=a.box_x, y=0.0, mass=0.6,
                              ik=True, gap=0.06, squeeze=float(os.environ.get("SQUEEZE", 0.04)), zoff=0.07, up_s=2.5, chest=0.0, chest_z=0.85,
                              lift_z=0.08, pitch=-1.0, open=0.6, elbow=0.6, press=0.15, close_lim=-0.15, lift=-0.15,
                              edge=0.15, pre_pitch=-1.3, wrist_kp=60.0, turn_w=0.8)


class KinView:
    """Кинематика для обратной кинематики рук по ФАКТИЧЕСКИМ углам робота, в системе ТАЗА: таз в (0, 0, h),
    курс 0 (вперёд — x), крен/тангаж — по IMU, h — высота таза над подошвами. Повторяет то, что G.ik_arm/ik_both
    берут у симуляции (m, d.qpos, qadr, vadr, full)."""

    def __init__(self, body):
        import mujoco
        self.mj, self.body, self.m = mujoco, body, body.m
        self.qadr, self.vadr = body.qadr, body.vadr
        self._d = mujoco.MjData(self.m)
        self.feet = [g for g in range(self.m.ngeom) if "ankle_roll" in (mujoco.mj_id2name(
            self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[g]) or "") and self.m.geom_contype[g]]

    @property
    def full(self):
        f = dict(self.body.full)
        f["rpy"] = np.array([f["rpy"][0], f["rpy"][1], 0.0])
        return f

    @property
    def d(self):
        mj, d, f = self.mj, self._d, self.body.full
        d.qpos[:] = self.m.qpos0
        d.qpos[0:3] = 0.0
        r, p = f["rpy"][0], f["rpy"][1]
        q = np.zeros(4)
        mj.mju_euler2Quat(q, np.array([r, p, 0.0]), "xyz")
        d.qpos[3:7] = q
        d.qpos[self.qadr] = f["q"]
        mj.mj_kinematics(self.m, d)
        low = min(d.geom_xpos[g][2] - (self.m.geom_size[g][0] if self.m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE else 0)
                  for g in self.feet) if self.feet else -0.75
        d.qpos[2] = -low
        mj.mj_kinematics(self.m, d)
        return d

    def toe_x(self):
        """Где носки стоп (м перед тазом) — чтобы поставить коробку по рулетке."""
        d = self.d
        return max(d.geom_xpos[g][0] + (self.m.geom_size[g][0] if self.m.geom_type[g] == self.mj.mjtGeom.mjGEOM_SPHERE else 0)
                   for g in self.feet)


class Rig:
    """То, что G.Lab.go_ik берёт у «лаборатории», но для робота: часы, контроллер, кинематика, журнал."""

    def __init__(self, a, ctl, kin, clock):
        self.a, self.ctl, self.sim, self.clock = a, ctl, kin, clock
        self.t = 0.0
        self.walk_upper = None

    def run(self, secs, fn=None):
        end = self.t + secs
        while self.t < end - 1e-6:
            if fn:
                fn(self.t)
            self.clock.tick(0.02)
            self.t += 0.02

    def box(self):
        return (0.0, 0.0, 0.0)          # go_ik сразу заменяет это на box_xy (коробку задаём явно)


class RealClock:
    """Робот: регулятор крутится в потоке RealLowBody (50 Гц), мы только ждём и проверяем аварию."""

    def __init__(self, body):
        self.body = body

    def tick(self, dt):
        time.sleep(dt)
        if self.body.stopped is not None:
            raise RuntimeError(f"авария: {self.body.stopped}")


class SimClock:
    """Симуляция: шаг регулятора + шаг физики (как Lab.run)."""

    def __init__(self, sim, ctl, log):
        self.sim, self.ctl, self.log = sim, ctl, log

    def tick(self, dt):
        self.ctl.step()
        self.log()
        pull = getattr(self.sim, "pull_box_after", None)
        if pull is not None and self.sim.sim_t > pull:      # «человек» тянет коробку: 0 → 30 Н за 2 с, пока она у робота
            import mujoco
            b = mujoco.mj_name2id(self.sim.m, mujoco.mjtObj.mjOBJ_BODY, "box")
            d = self.sim.box_pos()[:2] - self.sim.d.qpos[:2]
            near = np.linalg.norm(d) < 0.75
            d = d / (np.linalg.norm(d) + 1e-9)
            fz = min(1.0, (self.sim.sim_t - pull) / 2.0) * 30.0 if near else 0.0
            self.sim.d.xfrc_applied[b, :3] = [fz * d[0], fz * d[1], 0.0]
            if os.environ.get("SIM_DEBUG") and int(self.sim.sim_t * 50) % 100 == 0:
                print(f"   dbg тянут: t {self.sim.sim_t:.1f} коробка {np.round(self.sim.box_pos(), 3)} "
                      f"сила {self.sim.d.xfrc_applied[b, :3].round(1)}", flush=True)
        self.sim.advance(dt)
        f = self.sim.full
        if abs(f["rpy"][0]) > math.radians(20) or abs(f["rpy"][1]) > math.radians(50):
            raise RuntimeError(f"наклон {np.degrees(f['rpy'][:2]).round(0)} — на роботе тут было бы демпфирование")
        dq = np.abs(f["dq"][:15]).max()
        self.log.max_dq = max(self.log.max_dq, dq)
        if dq > DQ_LIMIT:
            raise RuntimeError(f"скорость суставов {dq:.1f} рад/с > {DQ_LIMIT} — на роботе было бы демпфирование")


class BlackBox:
    def __init__(self, body, ctl):
        self.body, self.ctl, self.rows, self.t0, self.max_dq = body, ctl, [], time.time(), 0.0

    def __call__(self):
        f = self.body.full
        if f is None:
            return
        self.rows.append(np.concatenate([[time.time() - self.t0], self.ctl.cmd, f["rpy"], f["gyro"], f["q"], f["dq"],
                                         f.get("tau", np.zeros(29)), f.get("temp", np.zeros(29)), self.ctl.target]))

    def save(self, tag):
        if not self.rows:
            return None
        path = os.path.join(ROOT, "sim_output", "logs", f"homie_robot_{tag}_" + time.strftime("%Y%m%d_%H%M%S") + ".npz")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path, data=np.array(self.rows),
                            columns="t,cmd4,rpy3,gyro3,q29,dq29,tau29,temp29,target29")
        return path


def status(body, ctl, tag):
    f = body.full
    r = np.degrees(f["rpy"][:2])
    print(f"   [{tag}] наклон вбок {r[0]:+.1f}° вперёд {r[1]:+.1f}° | высота-команда {ctl.cmd[3]:.2f} | "
          f"ноги dq до {np.abs(f['dq'][:12]).max():.1f} рад/с | горячее {f['temp'].max():.0f} °C "
          f"(мотор {int(np.argmax(f['temp']))})", flush=True)


def to_height(rig, h, secs):
    ctl, h0 = rig.ctl, rig.ctl.cmd[3]
    t0 = rig.t

    def f(t):
        k = min(1.0, (t - t0) / secs)
        ctl.cmd[3] = h0 + (k * k * (3 - 2 * k)) * (h - h0)
    rig.run(secs + 0.5, f)


def move_upper(rig, u1, secs):
    ctl, u0, t0 = rig.ctl, rig.ctl.upper.copy(), rig.t

    def f(t):
        k = min(1.0, (t - t0) / secs)
        ctl.upper = u0 + (k * k * (3 - 2 * k)) * (u1 - u0)
    rig.run(secs + 0.3, f)


def give(rig, body, hold_upper):
    """Ждать, пока человек потянет коробку, потом разжать руки и опустить.
    Плечо вперёд-назад (15, 22) на время ожидания мягче (kp 200 → GIVE_KP): при 200 рывок в 25 Н сдвигал плечи
    всего на 0,03 рад (симуляция 03.12) — человеку пришлось бы тянуть с силой >100 Н. Сжатие держат другие суставы.
    Признак: сумма отклонений обоих плеч от цели (со знаком) ушла от исходной на GIVE_PULL дольше GIVE_HOLD_S."""
    ctl = rig.ctl
    kp0 = ctl.kp[[15, 22]].copy()
    t_s = rig.t

    def soften(t):
        k = min(1.0, (t - t_s) / 1.0)
        ctl.kp[[15, 22]] = kp0 + k * (GIVE_KP - kp0)
    rig.run(1.2, soften)
    rig.run(1.0)

    def dev():                                     # со знаком: тянут вперёд — провис плеч уменьшается, вниз — растёт
        q = body.full["q"]
        return (q[15] - ctl.target[15]) + (q[22] - ctl.target[22])
    base, rolls = [], []
    for _ in range(10):
        base.append(dev())
        rolls.append(body.full["q"][[16, 23]].copy())
        rig.run(0.1)
    base = float(np.median(base))
    roll0 = np.median(np.array(rolls), axis=0)
    print(f"\n   ЖДУ: возьмите коробку и потяните к себе (до {GIVE_WAIT_S:.0f} с; плечи сейчас {base:.3f} рад от цели)",
          flush=True)
    t0, since = rig.t, None
    pulled = False
    while rig.t - t0 < GIVE_WAIT_S:
        r = body.full["q"][[16, 23]] - roll0          # коробку вынули — кисти сошлись (левое плечо в сторону −, правое +)
        closed = r[0] < -GIVE_CLOSE and r[1] > GIVE_CLOSE
        if abs(dev() - base) > GIVE_PULL or closed:
            since = since if since is not None else rig.t
            if rig.t - since > GIVE_HOLD_S:
                pulled = True
                break
        else:
            since = None
        rig.run(0.1)
    ctl.kp[[15, 22]] = kp0
    print("   " + ("человек тянет — отпускаю" if pulled else f"за {GIVE_WAIT_S:.0f} с никто не взял — отпускаю"),
          flush=True)
    u = ctl.upper.copy()
    u[16] += 0.35
    u[23] -= 0.35
    move_upper(rig, u, 0.8)
    move_upper(rig, rig.walk_upper, 1.5)


def sit(rig, body, real):
    """Конец: опустить таз до SIT_H, руки вниз, плавно убрать жёсткость (страхующие держат)."""
    print("\n   САЖУСЬ: таз вниз, потом мягко отпускаю моторы", flush=True)
    move_upper(rig, rig.walk_upper, 1.0)
    to_height(rig, SIT_H, 4.0)
    rig.run(1.0)
    if real:
        body.soften(3.0)
        time.sleep(3.5)
        body.damp("конец работы (сел)")
    else:
        rig.run(1.0)


def main():
    ap = argparse.ArgumentParser(description="OpenHomie на настоящем G1")
    ap.add_argument("--stage", choices=["dry", "stand", "grab", "walk", "mission"], default="dry")
    ap.add_argument("--box-dist", type=float, default=2.0, help="симуляция mission: коробка впереди, м")
    ap.add_argument("--box-y", type=float, default=0.3, help="симуляция mission: коробка вбок, м")
    ap.add_argument("--ip", default="192.168.123.164")
    ap.add_argument("--sim", action="store_true", help="тот же код в симуляции")
    ap.add_argument("--secs", type=float, default=10.0, help="stand: сколько стоять")
    ap.add_argument("--box-x", type=float, default=0.45, help="grab: центр коробки, м перед тазом (симуляция: 0,41–0,48 берёт, 0,40 — нет)")
    ap.add_argument("--hands", choices=list(PALMS), default="stub", help="какие кисти стоят на роботе")
    ap.add_argument("--h0", type=float, default=None, help="высота-команда в момент перехода (по умолчанию — фактическая)")
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    G.PALM = (PALMS[a.hands], 0.0, 0.0)

    if a.sim:
        import sim_g1
        if a.stage == "mission":                      # камера как у НАСТОЯЩЕЙ головы G1 (калибровка 02.12): наклон 36,9°,
            sim_g1.CAM_PITCH = math.radians(36.9)     # 41,9° по горизонтали; симуляция рисует 640×480 — fovy под это,
            fx = 320 / math.tan(math.radians(41.9) / 2)   # а зрение берёт середину 640×360 (как кадр робота)
            sim_g1.CAM_FOVY = math.degrees(2 * math.atan(240 / fx))
        video = os.path.join(sim_g1.VIDEO_DIR, f"homie_robot_{a.stage}_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4") \
            if a.video else None
        # «Unitree держит» = таз приварен (free=False), как стоящий робот до нашего управления
        sim = sim_g1.G1Sim(box_x=a.box_x if a.stage == "grab" else 5.0, box_y=0.0, box_size=G.BOX, box_mass=0.6,
                           free=False, threaded=False, video=video, camera=a.stage == "mission")
        if a.stage == "mission":
            sim.cam_fovy = sim_g1.CAM_FOVY
        body = SimBlendBody(sim)
        sim.advance(1.0)
        if os.environ.get("SIT_START"):               # как после прошлого запуска: сидит, моторы отпущены, корпус держат
            sim.set_free(True)
            tmp = H.HomieCtl(sim)
            for i in range(250):                      # присесть сетью до 0,30 (как «сесть» в конце работы)
                k = min(1.0, i / 200)
                tmp.cmd[3] = H.H_STAND + (k * k * (3 - 2 * k)) * (SIT_H - H.H_STAND)
                tmp.step()
                sim.advance(0.02)
            eq = mujoco_id(sim, "pelvis_hold")
            pb = sim.pelvis_body
            sim.d.mocap_pos[sim.mocap] = sim.d.xpos[pb].copy()
            sim.d.mocap_quat[sim.mocap] = sim.d.xquat[pb].copy()
            sim.d.eq_active[eq] = 1                   # страхующие держат таз
            sim.low = (sim.full["q"].copy(), np.zeros(29), np.full(29, 3.0))     # моторы отпущены (демпфирование)
            sim.advance(2.0)
            print(f"   [симуляция] сидит: таз {sim.d.qpos[2]:.2f} м, колени {sim.full['q'][3]:.2f}", flush=True)
        if os.environ.get("REAL_Q"):                  # стойка как у НАСТОЯЩЕГО робота под Unitree (углы с робота)
            q_real = np.array([float(v) for v in os.environ["REAL_Q"].split(",")])
            eq = mujoco_id(sim, "pelvis_hold")
            sim.free = True                           # суставы — наши цели, таз пока держит «Unitree» (сварка)
            sim.d.eq_active[eq] = 1
            sim.low = (q_real, sim_g1.LOW_KP.copy() * 2, sim_g1.LOW_KD.copy())
            sim.advance(2.0)
            print(f"   [симуляция] стойка как у робота: колени {q_real[3]:.2f}/{q_real[9]:.2f}, "
                  f"сейчас {sim.full['q'][3]:.2f}/{sim.full['q'][9]:.2f}", flush=True)
    else:
        from real_low import RealLowBody, UnitreeSwitch
        import g1_podcast as p
        body = RealLowBody(a.ip, dry=a.stage == "dry")
        if not body.wait_state():
            sys.exit("Робот не присылает состояние (rt/lowstate).")
        body.dq_limit = DQ_LIMIT
        body.blend_s = BLEND_S
        sw = UnitreeSwitch()
        import signal

        def hangup(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGHUP, hangup)

    ctl = H.HomieCtl(body)
    f = body.full
    ctl.upper[12:] = f["q"][12:]                     # руки и талия — как стоят сейчас (без рывка)
    ctl.upper[[13, 14]] = 0.0
    ctl.target = ctl.upper.copy()
    if a.stage in ("grab", "mission"):
        ctl.kp[WRIST], ctl.kd[WRIST] = 60.0, 1.5
    log = BlackBox(body, ctl)
    kin = KinView(body)
    eyes = None
    if a.stage == "mission":                      # камеру проверить ДО того, как робот поедет
        import homie_mission as M
        if a.sim:
            eyes = M.sim_eyes(kin, sim)
        else:
            import json
            with open(os.path.join(HERE, "config.json"), encoding="utf-8") as fh:
                eyes = M.real_eyes(kin, json.load(fh), a.ip)
            s0 = eyes.look()
            print("Камера головы: кадры идут; коробка", s0 if s0 is not None else "НЕ видна (робот будет искать поворотом)",
                  flush=True)
    clock = SimClock(sim, ctl, log) if a.sim else RealClock(body)
    rig = Rig(grab_args(a), ctl, kin, clock)
    rig.walk_upper = G.arms29(ctl.upper, 0.0, 0.15, 1.0)
    rig.walk_upper[12:15] = [0.0, 0.0, 0.0]

    if a.sim:
        def ask(text):
            print(text, "YES (симуляция)", flush=True)
            return True
    else:
        def ask(text):
            return p.confirm(text + " Напечатайте YES:")

    released = False
    try:
        # 03.12 пользователь: Unitree для движения НЕ используем — ни режим бега, ни возврат. Начинаем из любого
        # положения: стоит под Unitree (тогда выключаем его) или сидит после прошлого запуска (моторы отпущены,
        # страхующие держат корпус вертикально). Встаёт сама сеть: h от фактической высоты таза до 0,74.
        r0 = body.full["rpy"]
        if abs(r0[0]) > math.radians(START_TILT) or abs(r0[1]) > math.radians(START_TILT + 10):
            print(f"\nНЕ НАЧИНАЮ: корпус наклонён (вбок {math.degrees(r0[0]):+.0f}°, вперёд {math.degrees(r0[1]):+.0f}°; "
                  f"можно до ±{START_TILT:.0f}° вбок и ±{START_TILT + 10:.0f}° вперёд). Поставьте робота — стопы на полу, "
                  f"корпус вертикально (страхующие держат) — и запустите снова.", flush=True)
            return
        if not a.sim:
            print("Контроллер Unitree:", repr(sw.current()) or "выключен", flush=True)
        # 03.12 робот: при h = 0,74 цели сети ниже стойки Unitree (колени +0,45, голеностоп −0,55 рад) — резкий
        # «присед» в момент перехода. Поэтому начинаем с h = фактической высоте таза (стойка Unitree ~0,79 м) и после
        # перехода плавно опускаем до 0,74 за 3 с.
        h_now = float(np.clip(kin.d.qpos[2], H.H_MIN, H0_MAX))
        ctl.cmd[3] = h_now if a.h0 is None else a.h0
        if a.stage == "dry":                          # какое h ближе всего к стойке Unitree
            for h in (0.74, 0.76, 0.78, 0.80, 0.82):
                ctl.policy.reset()
                cmd = np.array([0.0, 0.0, 0.0, h])
                for _ in range(50):
                    f = body.full
                    legs = ctl.policy.step(cmd, f["q"], f["dq"], f["gyro"], f["rpy"])
                    time.sleep(0.02) if not a.sim else sim.advance(0.02)
                df = legs - body.full["q"][:12]
                print(f"   h {h:.2f}: цели − поза до {np.abs(df).max():.2f} рад | {np.round(df, 2)}", flush=True)
            ctl.policy.reset()
        # прогреть историю сети фактическими данными (1 с), ничего не посылая
        hist_steps = 50
        for _ in range(hist_steps):
            f = body.full
            legs = ctl.policy.step(ctl.cmd, f["q"], f["dq"], f["gyro"], f["rpy"])
            if a.sim:
                sim.advance(0.02)
            else:
                time.sleep(0.02)
        diff = np.abs(legs - body.full["q"][:12])
        print(f"\nСеть на фактических данных: цели ног отличаются от позы до {diff.max():.2f} рад "
              f"(сустав {int(np.argmax(diff))}); высота таза над стопами {kin.d.qpos[2]:.2f} м; "
              f"носки стоп в {kin.toe_x():.2f} м перед тазом", flush=True)
        if a.stage == "dry":
            t0 = time.perf_counter()
            for _ in range(100):
                f = body.full
                ctl.policy.step(ctl.cmd, f["q"], f["dq"], f["gyro"], f["rpy"])
            print(f"время шага сети: {(time.perf_counter() - t0) / 100 * 1000:.2f} мс (бюджет 20 мс)")
            for _ in range(5):
                f = body.full
                legs = ctl.policy.step(ctl.cmd, f["q"], f["dq"], f["gyro"], f["rpy"])
                print(f"   цели ног − поза: {np.round(legs - f['q'][:12], 2)} | наклон {np.degrees(f['rpy'][:2]).round(1)}°",
                      flush=True)
                time.sleep(0.5) if not a.sim else sim.advance(0.5)
            print("\nКак понять: стойка OpenHomie ниже, чем у Unitree: колени/голеностопы отличаются на ~0,4–0,55 рад "
                  "(03.12 робот: 0,55; переход из ТАКИХ углов проверен в симуляции — стоит). Наклон — 1–2°. "
                  "Если отличие больше 0,7 рад или наклон больше 5° — НЕ переходить к stand.")
            return

        if not a.sim:                                 # сеть считает всё время (история свежая), посылать начнём с arm()
            body.set_step(lambda: (ctl.step(), log()))
        if not ask("\nШаг 1: ВКЛЮЧИТЬ наше управление (OpenHomie): Unitree выключается, робот встаёт и стоит сам. "
                   "Страхующие держат, пульт у вас?"):
            return
        released = True
        if a.sim:
            body.arm()
        else:
            sw.remember()
            body.arm()
            if not sw.release():
                raise RuntimeError("контроллер Unitree не выключился")
        print(f"   управляет OpenHomie (h {ctl.cmd[3]:.2f}); плавный переход {BLEND_S} с, потом h → {H.H_STAND} за 3 с",
              flush=True)
        rig.run(max(1.0, BLEND_S + 0.5))
        up_s = max(3.0, (H.H_STAND - ctl.cmd[3]) / STAND_UP_V)     # из приседа — медленно (STAND_UP_V м/с)
        if ctl.cmd[3] < H.H_STAND - 0.05:
            print(f"   встаю сам: таз {ctl.cmd[3]:.2f} → {H.H_STAND} м за {up_s:.0f} с", flush=True)
        to_height(rig, H.H_STAND, up_s)
        status(body, ctl, "стоит (OpenHomie)")
        move_upper(rig, rig.walk_upper, 2.0)          # руки вниз, как при ходьбе
        if a.stage == "stand":
            for _ in range(int(a.secs)):
                rig.run(1.0)
                status(body, ctl, "стоит")
        if a.stage == "walk":
            import homie_mission as M
            if not ask("\nШаг 2: ПРОБА ХОДЬБЫ — вперёд ~0,6 м, разворот, обратно на старт (места 1,5 м вокруг, коробку убрать)."):
                raise RuntimeError("остановлено пользователем")
            M.walk_test(rig, body, lambda t: status(body, ctl, t))
        if a.stage == "mission":
            if a.sim:                                 # коробка в box_dist м впереди, box_y вбок (поставили до старта)
                px, py = sim.d.qpos[:2]
                yw = sim.full["rpy"][2]
                c, sn = math.cos(yw), math.sin(yw)
                sim.place_box(px + c * a.box_dist - sn * a.box_y, py + sn * a.box_dist + c * a.box_y, G.BOX[2] / 2 + 0.001)
                rig.run(0.5)
            if not ask("\nШаг 2: ЗАЕЗД — найти коробку, подойти, взять с пола, вернуться к человеку на старт, отдать."):
                raise RuntimeError("остановлено пользователем")
            M.mission(rig, body, eyes, lambda: give(rig, body, ctl.upper.copy()), lambda t: status(body, ctl, t),
                      sim if a.sim else None)
            status(body, ctl, "отдал")
        if a.stage == "grab":
            bx = a.box_x
            print(f"\n   коробка: центр в {bx:.2f} м перед тазом = {100 * (bx - kin.toe_x()):.0f} см от носков, ровно "
                  f"по центру между стоп", flush=True)
            if not ask("\nШаг 2: присесть и взять коробку с пола (~12 с), встать с ней. Коробка стоит по рулетке?"):
                raise RuntimeError("остановлено пользователем")
            if a.sim:                                   # как на роботе: коробку ставят по рулетке, когда робот уже стоит
                px, py = sim.d.qpos[:2]
                yw = sim.full["rpy"][2]
                sim.place_box(px + bx * math.cos(yw), py + bx * math.sin(yw), G.BOX[2] / 2 + 0.001)
                rig.run(0.5)
                dx, dy = sim.box_pos()[:2] - sim.d.qpos[:2]
                print(f"   [симуляция] коробка от таза: вперёд {math.cos(yw) * dx + math.sin(yw) * dy:.3f}, "
                      f"вбок {-math.sin(yw) * dx + math.cos(yw) * dy:+.3f}", flush=True)
            _, held, _ = G.Lab.go_ik(rig, box_xy=(bx, 0.0), carry=False)
            status(body, ctl, "встал с коробкой")
            if a.sim:
                print(f"   [симуляция] коробка на высоте {sim.box_pos()[2]:.2f} м", flush=True)
                sim.pull_box_after = sim.sim_t + 6.0             # «человек» тянет, когда робот уже ждёт
            give(rig, body, ctl.upper.copy())
            status(body, ctl, "отдал")
        sit(rig, body, not a.sim)
        print("\nГотово.", flush=True)
    except KeyboardInterrupt:
        if hasattr(body, "damp"):
            body.damp("Ctrl+C")
        print("\nОстановлено вручную — демпфирование.")
    except RuntimeError as e:
        if hasattr(body, "damp"):
            body.damp(str(e))
        print("\nПРЕРВАНО:", e)
    finally:
        print(f"наибольшая скорость суставов ног/талии: {log.max_dq:.1f} рад/с" if a.sim else "", flush=True)
        path = log.save(a.stage + ("_sim" if a.sim else ""))
        if path:
            print("Чёрный ящик:", path)
        if a.sim:
            sim.close()
        sys.stdout.flush()
        os._exit(0)


def mujoco_id(sim, name):
    import mujoco
    return mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_EQUALITY, name)


class SimBlendBody:
    """Симуляция «как робот»: до arm() таз приварен (Unitree держит); arm() — отпустить и, как RealLowBody,
    2 с плавно вести цель от фактической позы к нашей. Человек в конце тянет коробку (pull_box_after)."""

    def __init__(self, sim):
        self.sim, self.m, self.qadr, self.vadr = sim, sim.m, sim.qadr, sim.vadr
        self.q0, self.arm_t, self.stopped = None, None, None
        self.pull_box_after = None

    @property
    def full(self):
        return self.sim.full

    def arm(self):
        self.q0 = self.sim.full["q"].copy()
        self.arm_t = self.sim.sim_t
        self.sim.set_free(True)

    def send_low(self, q, kp, kd):
        if self.arm_t is None:
            return
        a = min(1.0, (self.sim.sim_t - self.arm_t) / BLEND_S) if BLEND_S > 0 else 1.0
        a = a * a * (3 - 2 * a)
        self.sim.send_low(self.q0 + a * (np.asarray(q) - self.q0), kp, kd)

    def damp(self, reason):
        self.stopped = reason


if __name__ == "__main__":
    main()
