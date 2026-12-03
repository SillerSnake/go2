"""Найти коробку → понять, где она (на полу или на подставке) → подойти точно → взять (с пола — присед, с подставки —
стоя) → найти место сдачи (зелёный стол) → отнести → поставить → отойти. Всё по камере робота (цвет + глубина).

Пока только в физической симуляции (rescue/sim_g1.py): на настоящем роботе ещё не проверены захват с пола
(слушаются ли руки в демпфировании) и камера с глубиной (на Jetson нет pyrealsense2).

Запуск:  venv/Scripts/python rescue/fetch.py --scene floor --view     (коробка на полу)
         venv/Scripts/python rescue/fetch.py --scene table --view     (коробка на подставке 0,65 м)
Как это устроено:
  * зрение: коробка — оранжевое пятно (BoxDetector из vision.py), стол — зелёное; по глубине каждая точка пятна
    переводится в координаты робота (вперёд, влево, вверх) → известно, где коробка, какая у неё высота и как
    она повёрнута (по верхней грани);
  * высота центра коробки < floor_box_max_height_m (0,45 м) — «на полу», иначе «на подставке»;
  * подход: сначала повернуться и идти к коробке, потом встать точно напротив её грани (вперёд/вбок/поворот),
    в полушаге — дальше коробка уходит из кадра вниз, последний шаг вслепую;
  * с пола — damp_grab.grab_from_floor (присед → демпфирование → руки над коленями → сжать → встать);
    с подставки — руки раскрываются на высоте коробки (позы из модели), шаг вперёд, сжать до касания, приподнять;
  * несёт, держа руки (поток 50 Гц), ходит встроенной ходьбой; у стола опускает руки до упора, разводит, отходит.
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import g1_podcast as p  # noqa: E402
import vision  # noqa: E402
from damp_grab import ARM, DT, Arms, grab_from_floor  # noqa: E402
from floor_grab import STANDING, FsmPoll  # noqa: E402

FLOOR_GRAB_X = 0.42     # центр коробки впереди середины стоп для захвата с пола (подобрано в симуляции 29.11)
STAND_GRAB_X = 0.31     # для захвата стоя (ладони на этом расстоянии, см. STAND_POSES)
PRE = 0.25              # останавливаемся на столько дальше, раскрываем руки, последний шаг вслепую
# Захват с пола приседом Unitree: поза рук ДО приседа (плечо вперёд, в стороны, локоть; запястье = −в сторону) —
# найдена по модели 01.12: в конце приседа ладони в 0,43 м впереди стоп, на 0,20 м от пола, по бокам коробки 30 см;
# по пути вниз — без касаний колен/пола/коробки; касание коробки при сжатии до 0,75.
SQUAT_ARMS = (-0.80, 0.90, 0.30)
SQUAT_WAIST = 0.42      # талия в приседе — как ставит сам Unitree
SQUAT_SETTLE_S = 4.7    # присед Unitree заканчивается к ~4,5–4,8 с
SQUAT_DEADLINE_S = 7.0  # к этому времени сжатие должно закончиться (демпфирование ~7,4 с)
SQUAT_PRESS = 0.25      # дожим после касания: 0,08 мало (выскальзывает), 0,25–0,5 держит (balance_lab 30.11)
CARRY_LIFT = 0.0        # поднимать выше НЕ надо: 01.12 поднятая коробка закрыла камере стол и выскользнула на ходу
DROP_HSV = [((40, 80, 40), (85, 255, 255))]                  # зелёный стол — место сдачи
# Захват стоя: высота центра коробки → (наклон талии, плечо вперёд, плечо в сторону, локоть); ладони на
# 0,31 м впереди стоп и 0,21 м от середины (коробка 30 см). Рассчитано по модели G1 (MuJoCo) 30.11.
# Ниже 0,65 м стоя не достать даже с наклоном талии 0,5 рад.
STAND_POSES = [(0.65, 0.35, -0.662, 0.230, 1.269), (0.70, 0.15, -0.564, 0.216, 1.219),
               (0.75, 0.00, -0.408, 0.212, 0.993), (0.80, 0.00, -0.222, 0.237, 0.550),
               (0.85, 0.00, -0.141, 0.277, 0.272), (0.90, 0.00, -0.115, 0.342, 0.070),
               (0.95, 0.00, -0.130, 0.438, -0.079), (1.00, 0.00, -0.182, 0.569, -0.181)]
SCENES = {   # что где стоит (м, рад) — робот в начале в (0, 0), смотрит по оси x
    "floor": dict(box=(1.6, 1.3, 0.0, 0.35), drop=(-1.4, 1.6, 1.6)),        # drop высотой > 1 м — «судья»
    "table": dict(box=(1.8, -1.0, 0.65, -0.25), drop=(-1.2, -1.8, 1.6)),
}


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def stand_pose(h):
    """Поза захвата стоя для центра коробки на высоте h (линейно между рассчитанными)."""
    hs = [r[0] for r in STAND_POSES]
    if not hs[0] - 0.02 <= h <= hs[-1] + 0.05:
        return None
    h = clip(h, hs[0], hs[-1])
    return tuple(float(np.interp(h, hs, [r[k] for r in STAND_POSES])) for k in range(1, 5))


# ---------------- зрение ----------------

class Seen:
    """Что нашли, в координатах робота (м): x вперёд от середины стоп, y влево, z вверх от пола."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return (f"<центр x {self.x:+.2f} y {self.y:+.2f} | верх {self.top:.2f} м | ближний край {self.near:.2f} м"
                + (f" | поворот {math.degrees(self.yaw):+.0f}°" if self.yaw is not None else "") + ">")


class Eyes:
    def __init__(self, camera, cfg):
        self.camera, self.cfg = camera, cfg
        self.box_det = vision.BoxDetector(cfg)
        self.drop_ranges = [(np.array(lo, np.uint8), np.array(hi, np.uint8)) for lo, hi in DROP_HSV]
        self.stamp, self.view = 0.0, None

    def frame(self, timeout=1.0):
        """Новый кадр: (цвет, глубина, положение камеры, поворот камеры) — в системе робота."""
        end = time.time() + timeout
        while time.time() < end:
            f = self.camera.head_frame
            if f is not None and f[4] > self.stamp:
                self.stamp = f[4]
                return f
            time.sleep(0.01)
        return None

    def points(self, mask, depth, pos, rot):
        fy = (depth.shape[0] / 2) / math.tan(math.radians(self.camera.cam_fovy) / 2)
        cy, cx = depth.shape[0] / 2, depth.shape[1] / 2
        vs, us = np.nonzero(mask)
        if len(vs) > 4000:
            k = np.random.default_rng(0).choice(len(vs), 4000, replace=False)
            vs, us = vs[k], us[k]
        d = depth[vs, us]
        ok = (d > 0.1) & (d < 8.0)
        vs, us, d = vs[ok], us[ok], d[ok]
        cam = np.stack([(us - cx) / fy * d, -(vs - cy) / fy * d, -d])     # оси камеры MuJoCo: x вправо, y вверх, −z вперёд
        return (pos[:, None] + rot @ cam).T

    def look(self, what, size=0.30):
        f = self.frame()
        if f is None:
            return None
        img, depth, pos, rot, _ = f
        view = img.copy()
        if what == "box":
            det = self.box_det.detect(img, depth, None if depth is None else vision.Intrinsics(img.shape[1], img.shape[0]))
            if det is None:
                self.view = view
                return None
            x0, y0, w, h = det.box
            mask = np.zeros(img.shape[:2], bool)
            mask[y0:y0 + h, x0:x0 + w] = self.box_det.mask(img)[y0:y0 + h, x0:x0 + w] > 0
            color = (0, 140, 255)
        else:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            m = np.zeros(img.shape[:2], np.uint8)
            for lo, hi in self.drop_ranges:
                m |= cv2.inRange(hsv, lo, hi)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = [c for c in cnts if cv2.contourArea(c) > 600]
            if not cnts:
                self.view = view
                return None
            c = max(cnts, key=cv2.contourArea)
            x0, y0, w, h = cv2.boundingRect(c)
            mask = np.zeros(img.shape[:2], np.uint8)
            cv2.drawContours(mask, [c], -1, 255, -1)
            mask = mask > 0
            color = (60, 220, 60)
        pts = self.points(mask, depth, pos, rot)
        if len(pts) < 30:
            return None
        top = float(np.percentile(pts[:, 2], 97))
        topf = pts[pts[:, 2] > top - 0.03]                     # верхняя грань
        yaw = None
        if what == "box" and len(topf) > 30:
            (_, _), (_, _), ang = cv2.minAreaRect((topf[:, :2] * 1000).astype(np.float32))
            yaw = math.radians(ang)
        if what == "box":
            cx_, cy_ = np.median(topf[:, 0]), np.median(topf[:, 1]) if len(topf) > 30 else (None, None)
            # центр — середина верхней грани (она видна целиком, коробка маленькая)
            lo = np.percentile(topf[:, :2], 3, axis=0)
            hi = np.percentile(topf[:, :2], 97, axis=0)
            cx_, cy_ = (lo + hi) / 2
            if yaw is not None:                                 # повёрнутая — центр по габариту верхней грани
                rect = cv2.minAreaRect((topf[:, :2] * 1000).astype(np.float32))
                cx_, cy_ = rect[0][0] / 1000, rect[0][1] / 1000
            near = float(np.percentile(pts[:, 0], 3))
            s = Seen(x=float(cx_), y=float(cy_), top=top, near=near, yaw=yaw, z=top - size / 2, kind=what)
        else:
            mid = pts[np.abs(pts[:, 1] - np.median(pts[:, 1])) < 0.15]
            near = float(np.percentile(mid[:, 0], 2)) if len(mid) > 20 else float(np.percentile(pts[:, 0], 2))
            s = Seen(x=near, y=float(np.median(pts[:, 1])), top=top, near=near, yaw=None, z=top, kind=what)
        # 03.12: объект обрезан краем кадра (низ или бок) — центр по видимой части смещён (замер: +11 см дальше)
        s.cut = y0 + h >= img.shape[0] - 2 or x0 <= 1 or x0 + w >= img.shape[1] - 2
        cv2.rectangle(view, (x0, y0), (x0 + w, y0 + h), color, 3)
        cv2.putText(view, f"{'BOX' if what == 'box' else 'DROP'} x{s.x:.2f} y{s.y:+.2f} h{s.top:.2f}",
                    (x0, max(20, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        self.view = view
        return s


# ---------------- руки во время ходьбы ----------------

class Holder:
    """Держит руки (arms.cmd → цель) в своём потоке, пока робот идёт."""

    def __init__(self, arms, target=None):
        self.arms, self.target, self.err, self.on = arms, (arms.cmd if target is None else target).copy(), None, True
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while self.on:
            try:
                self.arms.tick(self.target, 0.5)
            except RuntimeError as e:
                self.err, self.on = e, False

    def stop(self):
        self.on = False
        self.t.join(1.0)
        if self.err:
            raise RuntimeError(f"руки при ходьбе: {self.err}")


# ---------------- задание ----------------

class Fetch:
    def __init__(self, body, loco, cfg, sim=None):
        self.body, self.loco, self.cfg, self.sim = body, loco, cfg, sim
        self.eyes = Eyes(body, cfg)
        self.arms = Arms(body)
        self.holder = None
        self.timeline = []
        self.lag_touch = max(cfg.get("contact_lag_rad", 0.06), 0.08)

    def caption(self, text):
        if self.sim is not None:
            self.sim.caption = text

    def look(self, what):
        s = self.eyes.look(what)
        if self.sim is not None and self.eyes.view is not None:
            self.sim.overlay = self.eyes.view
        return s

    def step(self, name, fn):
        self.caption(name)
        t = time.time()
        print(f"\n== {name}", flush=True)
        r = fn()
        self.timeline.append((name, time.time() - t))
        print(f"   {name}: {time.time() - t:.1f} с", flush=True)
        return r

    # ---------- ходьба ----------

    def move(self, vx, vy, vyaw):
        self.loco.Move(float(vx), float(vy), float(vyaw))

    def stop(self):
        self.loco.StopMove()

    def walk(self, dx, dy=0.0, v=0.2):
        """Вслепую (по счёту времени) — когда цель ушла из кадра."""
        dist = math.hypot(dx, dy)
        if dist < 0.01:
            return
        end = time.time() + dist / v
        while time.time() < end:
            self.move(v * dx / dist, v * dy / dist, 0)
            time.sleep(0.05)
        self.stop()
        time.sleep(0.3)

    def search(self, what, timeout=40):
        seen, end = 0, time.time() + timeout
        while time.time() < end:
            s = self.look(what)
            seen = seen + 1 if s else 0
            if seen >= 3:
                self.stop()
                return s
            self.move(0, 0, 0.5)
        self.stop()
        raise RuntimeError(("коробка" if what == "box" else "место сдачи") + " не найдено")

    def approach(self, what, x_goal, aligned=True, timeout=60):
        """Встать так, чтобы цель была ровно впереди: центр коробки (или ближний край стола) на x_goal.
        aligned — ещё и развернуться лицом к грани коробки (чтобы ладони легли на боковые грани)."""
        end, lost, last = time.time() + timeout, 0, None
        while time.time() < end:
            s = self.look(what)
            if s is None:
                lost += 1
                self.stop()
                if lost > 25:
                    raise RuntimeError("цель пропала из кадра")
                continue
            lost, last = 0, s
            dist = math.hypot(s.x, s.y)
            bearing = math.atan2(s.y, s.x)
            if dist > x_goal + 0.8 or not aligned or s.yaw is None:
                # далеко — повернуться на цель и идти
                ex = s.x - x_goal if dist <= x_goal + 0.8 else dist - x_goal
                if abs(ex) < 0.025 and abs(s.y) < 0.02:
                    self.stop()
                    return s
                vyaw = clip(1.5 * bearing, -0.6, 0.6)
                vx = clip(0.7 * ex, -0.2, 0.5) * max(0.0, math.cos(2 * bearing))
                vy = clip(0.8 * s.y, -0.15, 0.15) if dist < x_goal + 0.8 else 0.0
                self.move(vx, vy, vyaw)
                continue
            # рядом — встать напротив ближайшей грани коробки
            th = s.yaw
            th = (th + math.pi / 4) % (math.pi / 2) - math.pi / 4              # грань, ближайшая к «прямо»
            tx, ty = s.x - x_goal * math.cos(th), s.y - x_goal * math.sin(th)   # где должна быть середина стоп
            if abs(tx) < 0.02 and abs(ty) < 0.015 and abs(th) < math.radians(2.5):
                self.stop()
                return s
            self.move(clip(0.8 * tx, -0.15, 0.25), clip(0.8 * ty, -0.15, 0.15), clip(1.0 * th, -0.35, 0.35))
        raise RuntimeError("не удалось подойти")

    # ---------- захват ----------

    def squeeze(self, target, min_roll, deadline=None, press=0.08):
        """Свести ладони (плечо в сторону внутрь, запястье следом), пока каждая не упрётся; дожать на press."""
        done = {"левая": False, "правая": False}
        while not all(done.values()):
            if deadline is not None and time.time() > deadline:
                for k in done:
                    done[k] = done[k] or "не успел"
                break
            for name, joints, sign in (("левая", p.LEFT_ARM, 1), ("правая", p.RIGHT_ARM, -1)):
                if done[name]:
                    continue
                r = target[joints[1]] * sign - 0.3 * DT
                if r <= min_roll:
                    done[name] = "предел"
                    continue
                target[joints[1]] = r * sign
                target[joints[4]] = -target[joints[1]]
                if abs(self.body.full["q"][joints[1]] - self.arms.cmd[joints[1]]) > self.lag_touch:
                    done[name] = "касание"
                    target[joints[1]] = (self.arms.cmd[joints[1]] * sign - press) * sign
                    target[joints[4]] = -target[joints[1]]
            self.arms.tick(target, 0.6)
        self.arms.go(target, 0.4, timeout=1)
        print(f"   ладони: {done}", flush=True)
        return all(v == "касание" for v in done.values()), target

    def grab_standing(self, box):
        pose = stand_pose(box.z)
        if pose is None:
            raise RuntimeError(f"коробку на высоте {box.z:.2f} м стоя не достать")
        waist, pitch, roll, elbow = pose
        print(f"   поза: талия {waist:.2f}, плечо {pitch:+.2f}, в сторону {roll:.2f}, локоть {elbow:.2f}", flush=True)
        a = self.arms
        a.take()

        def q(pt, rl, el, wr):
            out = a.rest.copy()
            left = np.array([pt, rl, 0.0, el, wr, 0.0, 0.0])
            out[p.LEFT_ARM], out[p.RIGHT_ARM] = left, left * p.MIRROR
            out[p.WAIST[2]] = a.rest[p.WAIST[2]] + waist
            return out
        lp = a.rest[p.LEFT_ARM]
        a.go_sync(q(lp[0], roll + 0.30, lp[3], lp[4]), 0.5)                 # руки в стороны
        a.go_sync(q(pitch, roll + 0.30, elbow, -(roll + 0.30)), 0.5)         # вперёд, ладони внутрь — шире коробки
        a.hold(0.3)
        self.walk(PRE)                                                       # шаг: ладони по бокам коробки
        got, target = self.squeeze(a.cmd.copy(), min_roll=-0.15)
        if not got:
            return False
        lift = target.copy()
        for j in (p.LEFT_ARM, p.RIGHT_ARM):
            lift[j[0]] -= 0.20                                               # приподнять
        lift[p.WAIST[2]] = a.rest[p.WAIST[2]]                                # и выпрямиться
        a.go_sync(lift, 0.3)
        a.hold(0.3)
        self.walk(-0.30)                                                     # отойти от подставки
        return True

    def grab_floor(self, box):
        """С пола — встроенным приседом Unitree (706), с учётом того, как он работает на нашем роботе:
        через ~7,4 с сам уходит в демпфирование, в демпфировании руки НЕ слушаются, встать (706) можно только из него.
          1. руки заранее, стоя: вперёд-вниз, раскрыты шире коробки, ладони внутрь (SQUAT_ARMS — по модели, без касаний
             колен/пола/коробки на всём пути приседа);
          2. 706: робот садится, ладони сами опускаются по бокам коробки; талия — как у Unitree (0 → 0,42);
          3. пока он сидит и ещё не отключился (~4,6…7,0 с) — сжать до касания и дожать; коробка стоит на полу;
          4. демпфирование: руки обмякают, коробка остаётся на полу между ладонями;
          5. сразу 706 (встать): руки снова слушаются — та же команда сжатия — коробка поднимается вместе с роботом."""
        a = self.arms
        self.walk(PRE)                                                       # шаг вплотную (коробка уже не видна)
        waist0 = float(self.body.full["q"][p.WAIST[2]])
        a.take()
        a.monitor.MAX_TILT = math.radians(60)
        a.monitor.SHAKE_FLIPS = 12                     # руки вытянуты: при приседе покачиваются (до 0,4 рад/с) — не дрожь

        def q(pt, rl, el, wr, waist):
            out = a.rest.copy()
            left = np.array([pt, rl, 0.0, el, wr, 0.0, 0.0])
            out[p.LEFT_ARM], out[p.RIGHT_ARM] = left, left * p.MIRROR
            out[p.WAIST[2]] = waist
            return out
        pt, rl, el = SQUAT_ARMS
        lp = a.rest[p.LEFT_ARM]
        a.go_sync(q(lp[0], rl, lp[3], lp[4], waist0), 0.5)                  # руки в стороны
        pre = q(pt, rl, el, -rl, waist0)
        a.go_sync(pre, 0.5)                                                  # вперёд-вниз, ладони внутрь
        a.hold(0.5)
        print("   руки готовы — присед Unitree (706)", flush=True)
        self.loco.SetFsmId(706)
        poll = FsmPoll(self.loco)
        t0 = time.time()
        target = pre.copy()
        a.monitor.MAX_WAIST_DRIFT = 10.0                                    # талию двигаем сами, вслед за Unitree
        while time.time() - t0 < SQUAT_SETTLE_S:
            k = min(1.0, (time.time() - t0) / 4.5)
            target[p.WAIST[2]] = waist0 + SQUAT_WAIST * k * k * (3 - 2 * k)
            a.tick(target, 2.0)
            if poll.fsm in (0, 1):
                raise RuntimeError("Unitree отключился раньше, чем робот сел")
        print(f"   сел за {time.time() - t0:.1f} с — сжимаю (до {SQUAT_DEADLINE_S:.1f} с, потом он отключится)", flush=True)
        a.monitor.MAX_LAG = 1.0                                              # упор в коробку — нормальное отставание
        got, target = self.squeeze(a.cmd.copy(), min_roll=0.35, deadline=t0 + SQUAT_DEADLINE_S, press=SQUAT_PRESS)
        print(f"   сжал за {time.time() - t0:.1f} с; жду демпфирования (руки обмякнут, коробка останется на полу)", flush=True)
        while poll.fsm not in (0, 1) and time.time() - t0 < 12:
            a.tick(target, 1.0)
        t_damp = time.time() - t0
        # в демпфировании руки не слушаются и обмякают: сторож бы решил, что это авария — шлём команду без сторожа
        self.loco.SetFsmId(706)
        print(f"   демпфирование на {t_damp:.1f} с — сразу встаю (706); руки снова держат", flush=True)
        t_up = time.time()
        hold = target.copy()
        while time.time() - t_up < 1.0:                                      # руки возвращаются к команде — без сторожа
            a.body.send_arm(hold, 1.0)
            time.sleep(DT)
        a.monitor = p.ArmMonitor(self.body)
        a.monitor.MAX_TILT, a.monitor.MAX_WAIST_DRIFT, a.monitor.MAX_LAG = math.radians(60), 10.0, 1.0
        a.monitor.MAX_EXTRA_SPEED, a.monitor.SHAKE_FLIPS = 3.0, 12
        while time.time() - t_up < 12 and (poll.fsm not in STANDING or time.time() - t_up < 6.5):
            k = min(1.0, (time.time() - t_up) / 6.0)
            hold[p.WAIST[2]] = waist0 + SQUAT_WAIST * (1 - k * k * (3 - 2 * k))   # талия — обратно, как встаёт Unitree
            a.tick(hold, 1.0)
        bz = self.sim.box_pos()[2] if self.sim is not None else None
        print(f"   встал ({'режим ' + str(poll.fsm)})" + (f", коробка на высоте {bz:.2f} м" if bz is not None else ""),
              flush=True)
        return got and (bz is None or bz > 0.35)

    # ---------- сдача ----------

    def held_box(self):
        """Где коробка в руках (по камере): нужно, чтобы поставить её точно на стол."""
        for _ in range(10):
            s = self.look("box")
            if s is not None:
                return s
        return None

    def put_down_squat(self):
        """Поставить коробку на пол перед судьёй — тем же приседом Unitree, зеркально захвату: руки держат коробку →
        706 → робот сел, коробка встала на пол → развести руки (успеть до ~7 с) → демпфирование → встать (706) →
        отойти, руки в покой. Наклон коробки в руках не мешает: она опускается до пола в той же позе рук."""
        a = self.arms
        target = a.cmd.copy()
        waist0 = float(target[p.WAIST[2]])
        mon = a.monitor
        mon.MAX_TILT, mon.MAX_WAIST_DRIFT, mon.MAX_LAG, mon.MAX_EXTRA_SPEED, mon.SHAKE_FLIPS = \
            math.radians(60), 10.0, 1.0, 6.0, 12   # коробка касается пола: запястье на миг проворачивается (до 2,7 рад/с)
        self.loco.SetFsmId(706)
        poll = FsmPoll(self.loco)
        t0 = time.time()
        while time.time() - t0 < SQUAT_SETTLE_S:
            k = min(1.0, (time.time() - t0) / 4.5)
            target[p.WAIST[2]] = waist0 + SQUAT_WAIST * k * k * (3 - 2 * k)
            a.tick(target, 2.0)
            if poll.fsm in (0, 1):
                raise RuntimeError("Unitree отключился раньше, чем робот сел")
        open_q = target.copy()
        for j, sign in ((p.LEFT_ARM, 1), (p.RIGHT_ARM, -1)):
            open_q[j[1]] = (open_q[j[1]] * sign + 0.35) * sign           # развести — отпустить коробку
            open_q[j[4]] = -open_q[j[1]]
        a.go_sync(open_q, 0.8)
        print(f"   сел, развёл руки за {time.time() - t0:.1f} с — коробка на полу", flush=True)
        while poll.fsm not in (0, 1) and time.time() - t0 < 12:
            a.tick(open_q, 1.0)
        self.loco.SetFsmId(706)
        t_up = time.time()
        while time.time() - t_up < 1.0:                                    # демпфирование — руки обмякли, без сторожа
            a.body.send_arm(open_q, 1.0)
            time.sleep(DT)
        a.monitor = p.ArmMonitor(self.body)
        a.monitor.MAX_TILT, a.monitor.MAX_WAIST_DRIFT, a.monitor.MAX_LAG = math.radians(60), 10.0, 1.0
        a.monitor.MAX_EXTRA_SPEED, a.monitor.SHAKE_FLIPS = 3.0, 12
        up = open_q.copy()
        while time.time() - t_up < 12 and (poll.fsm not in STANDING or time.time() - t_up < 6.5):
            k = min(1.0, (time.time() - t_up) / 6.0)
            up[p.WAIST[2]] = waist0 + SQUAT_WAIST * (1 - k * k * (3 - 2 * k))
            a.tick(up, 1.0)
        print(f"   встал (режим {poll.fsm})", flush=True)
        self.walk(-0.30)
        back = a.rest.copy()
        back[p.WAIST] = a.cmd[p.WAIST]
        a.go_sync(back, 0.5)
        while a.weight > 0.0:
            a.tick(back, 0.5, weight_target=0.0)

    def put_down(self):
        a = self.arms
        target = a.cmd.copy()
        start = target.copy()
        print("   опускаю руки до упора в стол...", flush=True)
        shoulders = (p.LEFT_ARM[0], p.RIGHT_ARM[0])
        lag_of = lambda: np.array([self.body.full["q"][j] - a.cmd[j] for j in shoulders])
        base = lag_of()                       # плечи и так отстают под весом коробки — считаем прибавку к этому
        while True:
            for j in shoulders:
                target[j] += 0.15 * DT
            a.tick(target, 1.0)
            grow = float(np.max(base - lag_of()))   # стол держит коробку снизу → плечо отстаёт сильнее (вверх)
            if grow > 0.05 or target[p.LEFT_ARM[0]] - start[p.LEFT_ARM[0]] > 0.8:
                break
        lag = 0.07 if grow > 0.05 else 0.0
        print(f"   {'упёрлась в стол' if lag > 0.06 else 'до стола не дошла'} "
              f"(опустил плечи на {target[p.LEFT_ARM[0]] - start[p.LEFT_ARM[0]]:.2f} рад)", flush=True)
        a.resync()
        open_q = a.cmd.copy()
        for j, sign in ((p.LEFT_ARM, 1), (p.RIGHT_ARM, -1)):
            open_q[j[1]] = (open_q[j[1]] * sign + 0.30) * sign                # развести — отпустить
        a.go_sync(open_q, 0.4)
        self.walk(-0.35)
        back = a.rest.copy()
        back[p.WAIST] = a.cmd[p.WAIST]
        a.go_sync(back, 0.5)
        while a.weight > 0.0:
            a.tick(back, 0.5, weight_target=0.0)

    def run(self):
        cfg, t0 = self.cfg, time.time()
        box = self.step("поиск коробки", lambda: self.search("box"))
        print("   вижу:", box)
        box = self.step("подход к коробке", lambda: self.approach("box", max(box.x, 0) * 0 + 1.2, aligned=False))
        on_floor = box.z < cfg["floor_box_max_height_m"]
        where = "на полу" if on_floor else f"на подставке (центр на {box.z:.2f} м)"
        print(f"   коробка {where}: {box}", flush=True)
        grab_x = FLOOR_GRAB_X if on_floor else STAND_GRAB_X
        box = self.step("точно напротив коробки", lambda: self.approach("box", grab_x + PRE))
        print("   стою:", box)
        if on_floor:
            got = self.step("захват с пола (присед)", lambda: self.grab_floor(box))
        else:
            got = self.step("захват стоя", lambda: self.grab_standing(box))
        if not got:
            raise RuntimeError("коробку не взял")
        # после захвата с пола коробка висит с наклоном (держат в основном большие пальцы); поднимать её выше нельзя
        # (закрывает камере стол, выскальзывает) — поэтому стол сдачи низкий (0,50 м), коробка проходит над краем
        if CARRY_LIFT:
            lift = self.arms.cmd.copy()
            for j in (p.LEFT_ARM, p.RIGHT_ARM):
                lift[j[0]] -= CARRY_LIFT
            self.arms.go_sync(lift, 0.3)
        self.arms.hold(0.5)
        held = self.held_box()
        carry_x = held.x if held is not None else 0.35
        print(f"   коробка в руках: {held}", flush=True)

        # при ходьбе (особенно на поворотах) коробка своей инерцией качает руки: 01.12 рука 0,87 рад/с при пороге 0,8 →
        # сторож отпустил руки, коробка упала. Для переноски — мягче; настоящую дрожь/рывок он поймает
        mon = self.arms.monitor
        mon.MAX_EXTRA_SPEED, mon.SHAKE_FLIPS, mon.MAX_LAG = 2.5, 12, 1.0
        mon.MAX_TILT, mon.MAX_WAIST_DRIFT = math.radians(60), 10.0
        self.holder = Holder(self.arms)
        try:
            self.step("поиск судьи", lambda: self.search("drop"))
            # встать так, чтобы коробка (центр в ~carry_x впереди) опустилась на пол в ~15 см перед судьёй
            self.step("подход к судье", lambda: self.approach("drop", carry_x + 0.15 + 0.15))
        finally:
            self.holder.stop()
            self.holder = None
        self.step("поставить перед судьёй", self.put_down_squat)
        total = time.time() - t0
        self.caption(f"готово за {total:.0f} с")
        print("\nИТОГ: " + " | ".join(f"{n} {s:.1f} с" for n, s in self.timeline) + f" | ВСЕГО {total:.1f} с")
        return total


def main():
    ap = argparse.ArgumentParser(description="G1 в симуляции: найти коробку (пол/подставка), взять, отнести на стол")
    ap.add_argument("--scene", choices=sorted(SCENES), default="floor")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X", "Y", "ВЫСОТА_ПОДСТАВКИ", "ПОВОРОТ"),
                    help="своё место коробки: x y (м), высота подставки (0 — на полу), поворот (рад)")
    ap.add_argument("--view", action="store_true", help="живое окно")
    args = ap.parse_args()
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    import sim_g1
    sc = dict(SCENES[args.scene])
    if args.box:
        sc["box"] = tuple(args.box)
    bx, by, bh, byaw = sc["box"]
    video = os.path.join(sim_g1.VIDEO_DIR, f"fetch_{args.scene}_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    sim = sim_g1.G1Sim(box_x=bx, box_y=by, box_z=bh + 0.15, box_yaw=byaw, stand=bh > 0, drop=sc["drop"],
                       camera=True, video=video, view=args.view)
    sim.cam_fovy = sim_g1.CAM_FOVY
    fetch = Fetch(sim, sim.loco, cfg, sim)
    try:
        time.sleep(0.5)
        fetch.run()
        time.sleep(1.0)
    except RuntimeError as e:
        print("\nЗАДАНИЕ ПРЕРВАНО:", e)
        fetch.caption("прервано: " + str(e))
        if fetch.arms.cmd is not None:
            fetch.arms.release()
        time.sleep(1.0)
    finally:
        sim.loco.StopMove()
        bp = sim.box_pos()
        dx, dy, dh = sc["drop"]
        dist = math.hypot(bp[0] - dx, bp[1] - dy)
        ok = 0.18 < dist < 0.80 and 0.10 < bp[2] < 0.20                   # стоит на полу у ног судьи
        print(f"[физика] коробка в конце: ({bp[0]:.2f}, {bp[1]:.2f}), высота центра {bp[2]:.2f} м, до судьи "
              f"{dist:.2f} м — " + ("СТОИТ У СУДЬИ" if ok else "НЕ у судьи"))
        sim.close()
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
