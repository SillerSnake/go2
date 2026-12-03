"""Заезд на НАСТОЯЩЕМ G1 целиком на OpenHomie (и тот же код в симуляции): найти коробку камерой → подойти → взять
с пола → развернуться и вернуться к человеку на старте → отдать. Запускается из homie_robot.py (--stage mission / walk).

Камера: только цвет (на роботе videohub без глубины). Где коробка — по НИЖНЕМУ краю её рамки на полу: луч из камеры
через эту точку до пола. Положение и наклон камеры считаются каждый раз из углов суставов и наклона корпуса (IMU),
поэтому верно в любой позе. Крепление камеры на роботе выведено из калибровки 02.12 (высота 1,20 м, наклон 36,9° в
стойке Unitree), в симуляции — из модели.

Путь робота: курс — IMU, расстояние — команды скорости × поправка, которую робот САМ меряет на подходе по камере
(коробка видна, идёт ровно 0,30 м/с — насколько быстро она приближается). Последний шаг к коробке — вслепую
(вблизи коробка уходит за нижний край кадра) по этой же поправке.
"""
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

BOX_D = 0.24              # глубина коробки вдоль взгляда (правила: 24×24×20 см)
BOX_H = 0.20              # высота коробки
GRAB_X = 0.45             # центр коробки перед тазом для захвата с пола (homie_robot: 0,41–0,48 берёт)
LEAN = 0.35               # рад: наклон талии, чтобы увидеть коробку у ног (камера головы не наклоняется)
FIX_X, FIX_Y = 0.035, 0.05   # м: если после шага коробка дальше от места захвата — поправочный шаг
APPROACH_V = 0.30         # м/с: на этой скорости сеть идёт ровно (меньше 0,22 — топчется)
WZ = 0.7                  # рад/с: поворот на месте (медленнее сеть почти не поворачивает)
ACC_V, ACC_W = 0.3, 0.8   # плавность команд: м/с², рад/с²
PERSON_STOP = 0.70        # м: остановиться, не дойдя до точки старта (там стоит человек)
SIM_SPEED = 0.315         # м/с при команде 0,30 (симуляция) — пока робот не измерил свою
REAL_Q_CALIB = [-0.1034, -0.0619, 0.0207, 0.2340, -0.1271, 0.0270, -0.0911, -0.0433, 0.0248, 0.2385, -0.1220, 0.0189,
                -0.0179, -0.0141, -0.0637, 0.1675, 0.1212, 0.0114, 1.2145, -0.0466, -0.0370, 0.1161, 0.1885, -0.1361,
                -0.0283, 1.2527, 0.1125, -0.0041, -0.2036]   # стойка Unitree 03.12 (с робота) — для крепления камеры


def clip(x, lo, hi):
    return max(lo, min(hi, x))


# ---------------- камера: геометрия ----------------

class CamGeom:
    """Камера на torso_link: смещение mount (м, в системе торса) и наклон вниз pitch (рад)."""

    def __init__(self, kin, mount, pitch, fx, fy, cx, cy, w, h):
        self.kin, self.mount, self.pitch = kin, np.asarray(mount, float), pitch
        self.fx, self.fy, self.cx, self.cy, self.w, self.h = fx, fy, cx, cy, w, h
        import mujoco
        self.torso = mujoco.mj_name2id(kin.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    def pose(self):
        """Положение камеры и оси (вперёд, вправо, вниз по кадру) в системе таза (курс 0, z от пола)."""
        d = self.kin.d
        R = d.xmat[self.torso].reshape(3, 3)
        pos = d.xpos[self.torso] + R @ self.mount
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        fwd = R @ np.array([c, 0.0, -s])
        right = R @ np.array([0.0, -1.0, 0.0])
        down = np.cross(fwd, right)
        return pos, fwd, right, down

    def ground(self, u, v, z_plane):
        """Точка на плоскости z = z_plane, куда смотрит пиксель (u, v); None — луч не идёт вниз."""
        pos, fwd, right, down = self.pose()
        ray = fwd + (u - self.cx) / self.fx * right + (v - self.cy) / self.fy * down
        if ray[2] > -1e-3:
            return None
        t = (z_plane - pos[2]) / ray[2]
        return pos + t * ray


class Seen:
    def __init__(self, x, y, cut, front):
        self.x, self.y, self.cut, self.front = x, y, cut, front

    def __repr__(self):
        return f"<коробка {self.x:+.2f} вперёд, {self.y:+.2f} вбок{' (обрезана)' if self.cut else ''}>"


class Eyes:
    """Коробка по цвету (vision.BoxDetector) → центр коробки в системе таза по нижнему краю рамки."""

    def __init__(self, geom, detector, grab_frame, z_floor=0.0):
        self.g, self.det, self.grab, self.z = geom, detector, grab_frame, z_floor
        self.view = None

    def look(self):
        img = self.grab()
        if img is None:
            return None
        d = self.det.detect(img, None, _Intr(self.g))
        self.view = img
        if d is None:
            return None
        x, y, w, h = d.box
        side_cut = x <= 2 or x + w >= img.shape[1] - 3
        bottom_cut = y + h >= img.shape[0] - 3
        if bottom_cut and not side_cut and y > 3:
            # низ за кадром (вблизи, с наклоном корпуса), но верх виден: верхний край рамки = дальнее ребро крышки
            # (смотрим сверху) на высоте BOX_H → центр на полглубины БЛИЖЕ по лучу
            p = self.g.ground(x + w / 2, y, self.z + BOX_H)
            if p is None:
                return None
            hd = np.array([p[0], p[1]]) - self.g.pose()[0][:2]
            hd = hd / (np.linalg.norm(hd) + 1e-9)
            c = np.array([p[0], p[1]]) - hd * BOX_D / 2
            return Seen(float(c[0]), float(c[1]), False, float(np.hypot(c[0], c[1])) - BOX_D / 2)
        cut = bottom_cut or side_cut
        p = self.g.ground(x + w / 2, y + h, self.z)          # середина нижнего края = низ передней грани
        if p is None:
            return None
        hd = np.array([p[0], p[1]]) - self.g.pose()[0][:2]
        hd = hd / (np.linalg.norm(hd) + 1e-9)
        c = np.array([p[0], p[1]]) + hd * BOX_D / 2           # центр — на полглубины дальше по лучу
        return Seen(float(c[0]), float(c[1]), cut, float(np.hypot(p[0], p[1])))


class _Intr:
    def __init__(self, g):
        self.fx, self.fy, self.cx, self.cy, self.width, self.height = g.fx, g.fy, g.cx, g.cy, g.w, g.h


def real_eyes(kin, cfg, ip):
    """Камера головы G1 (videohub) — крепление выведено из калибровки 02.12: высота 1,20 м, наклон 36,9° в стойке
    Unitree (углы REAL_Q_CALIB, корпус ровно), камера на CAM_X = 0,06 м впереди середины стоп."""
    import vision
    cam = vision.open_camera("videohub", ip, 0, cfg["camera_hfov_deg"])
    grabber = vision.FrameGrabber(cam)
    t_end = time.time() + 5
    while grabber.latest()[0] is None and time.time() < t_end:
        time.sleep(0.05)
    img = grabber.latest()[0]
    if img is None:
        raise RuntimeError("камера головы (videohub) не даёт кадров")
    intr = cam.intr
    mount, pitch = calib_mount(kin, cfg["camera_height_m"], math.radians(cfg["camera_pitch_deg"]), 0.06)
    g = CamGeom(kin, mount, pitch, intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height)
    return Eyes(g, vision.BoxDetector(cfg), lambda: grabber.latest()[0])


def calib_mount(kin, cam_h, cam_pitch, cam_x_feet):
    """Крепление камеры к торсу из калибровки: в стойке REAL_Q_CALIB (корпус ровно) камера на высоте cam_h,
    смотрит вниз на cam_pitch, на cam_x_feet впереди середины стоп."""
    import mujoco
    m = kin.m
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    d.qpos[0:3] = 0
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[kin.qadr] = REAL_Q_CALIB
    mujoco.mj_kinematics(m, d)
    low = min(d.geom_xpos[g][2] - (m.geom_size[g][0] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE else 0)
              for g in kin.feet)
    feet_x = np.mean([d.geom_xpos[g][0] for g in kin.feet])
    torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    R = d.xmat[torso].reshape(3, 3)
    world = np.array([feet_x + cam_x_feet, 0.0, cam_h + low])
    mount = R.T @ (world - d.xpos[torso])
    tp = math.atan2(-R[2, 0], R[0, 0])                         # наклон торса вперёд в стойке калибровки
    return mount, cam_pitch - tp


def sim_eyes(kin, sim):
    """Симуляция: та же геометрия по картинке камеры головы (глубину симуляции НЕ используем). Кадр симуляции
    640×480 обрезается до середины 640×360 — тогда угол обзора и фокус как у камеры робота (41,9°, fx 836)."""
    import sim_g1
    import vision
    fx = 320 / math.tan(math.radians(41.9) / 2)
    g = CamGeom(kin, [0.06, 0.0, 0.43], sim_g1.CAM_PITCH, fx, fx, 320.0, 180.0, 640, 360)
    cfg = {"box_hsv": [[[5, 120, 80], [25, 255, 255]]], "box_width_m": 0.24, "box_min_area_px": 400,
           "camera_height_m": 1.2, "camera_pitch_deg": 36.9}
    last = {"t": -1.0}

    def grab():
        f = sim.head_frame
        if f is None or f[4] == last["t"]:
            return None
        last["t"] = f[4]
        img = f[0]
        top = (img.shape[0] - 360) // 2
        return img[top:top + 360].copy()
    return Eyes(g, vision.BoxDetector(cfg), grab)


# ---------------- заезд ----------------

class Nav:
    """Команды и счёт пути (курс — IMU, расстояние — команда × измеренная поправка)."""

    def __init__(self, rig, body):
        self.rig, self.body, self.ctl = rig, body, rig.ctl
        self.est = np.zeros(3)
        self.v_est = 0.0
        self.speed = SIM_SPEED                     # м/с при 0,30 — уточняется на подходе
        self.yaw0 = body.full["rpy"][2]

    def yaw(self):
        return (self.body.full["rpy"][2] - self.yaw0 + math.pi) % (2 * math.pi) - math.pi

    def smooth(self, vx, wz):
        c = self.ctl.cmd
        c[0] += clip(vx - c[0], -ACC_V * 0.1, ACC_V * 0.1)
        c[1] = 0.0
        c[2] += clip(wz - c[2], -ACC_W * 0.1, ACC_W * 0.1)

    def tick(self, secs=0.1):
        n = max(1, int(round(secs / 0.1)))
        for _ in range(n):
            self.rig.run(0.1)
            want = self.ctl.cmd[0] * (self.speed / APPROACH_V) if abs(self.ctl.cmd[0]) > 0.15 else 0.0
            self.v_est += (want - self.v_est) * 0.1 / 0.3
            y = self.yaw()
            self.est[0] += self.v_est * math.cos(y) * 0.1
            self.est[1] += self.v_est * math.sin(y) * 0.1
            self.est[2] = y

    def stop(self, settle=1.0):
        while abs(self.ctl.cmd[0]) > 1e-3 or abs(self.ctl.cmd[2]) > 1e-3:
            self.smooth(0.0, 0.0)
            self.tick()
        self.tick(settle)


def median_look(eyes, nav, n=10):
    pts = []
    for _ in range(n):
        s = eyes.look()
        if s is not None and not s.cut:
            pts.append((s.x, s.y))
        nav.tick(0.1)
    return np.median(np.array(pts), axis=0) if len(pts) >= 3 else None


def search(eyes, nav, timeout=40.0):
    """Повернуться на месте, пока коробка не появится целиком в кадре."""
    t0 = nav.rig.t
    while nav.rig.t - t0 < timeout:
        s = eyes.look()
        if s is not None and not s.cut:
            nav.stop(0.5)
            return s
        nav.smooth(0.0, WZ)
        nav.tick()
    raise RuntimeError("коробка не найдена (повернулся на месте за 40 с)")


def approach(eyes, nav, goal_x, timeout=60.0):
    """Подойти, пока центр коробки не окажется в goal_x перед тазом (коробка видна). Заодно измерить свою скорость
    на 0,30 м/с: насколько быстро коробка приближается по камере, пока идём прямо."""
    t0, lost, samples = nav.rig.t, 0, []
    while nav.rig.t - t0 < timeout:
        s = eyes.look()
        if s is None or s.cut:
            lost += 1
            if lost > 15:
                nav.stop()
                raise RuntimeError("потерял коробку на подходе")
            nav.smooth(nav.ctl.cmd[0] * 0.5, 0.0)
            nav.tick()
            continue
        lost = 0
        bearing = math.atan2(s.y, s.x)
        ex = s.x - goal_x
        if abs(ex) < 0.08 and abs(bearing) < 0.08:
            break
        straight = abs(bearing) < 0.12 and abs(nav.ctl.cmd[0] - APPROACH_V) < 0.01 and abs(nav.ctl.cmd[2]) < 0.1
        if straight:
            samples.append((nav.rig.t, s.x))
        vx = APPROACH_V if ex > 0.08 and abs(bearing) < 0.5 else 0.0
        nav.smooth(vx, clip(1.5 * bearing, -0.6, 0.6) if abs(bearing) > 0.05 else 0.0)
        if os.environ.get("MIS_DEBUG"):
            print(f"   подход t {nav.rig.t:5.1f}: {s} команда {np.round(nav.ctl.cmd[:3], 2)}", flush=True)
        nav.tick()
    nav.stop()
    if len(samples) > 15:
        t, x = np.array(samples).T
        v = -np.polyfit(t, x, 1)[0]
        if 0.15 < v < 0.5:
            nav.speed = float(v)
    print(f"   скорость на {APPROACH_V} м/с (замер по камере): {nav.speed:.3f} м/с ({len(samples)} замеров)", flush=True)


def step_forward(nav, dist):
    """Один шаг вперёд на dist м (вслепую): APPROACH_V с держанием курса. Время — по измеренной скорости;
    разгон и докат — как в симуляции (0,17 м за 1-ю секунду, 0,07 м докат при 0,315 м/с), в масштабе скорости."""
    if dist < 0.05:
        return
    k = nav.speed / SIM_SPEED
    first, coast = 0.171 * k, 0.073 * k
    secs = 1.0 + (dist - first - coast) / nav.speed if dist > first + coast else max(0.5, dist / (first + coast))
    y0 = nav.yaw()
    t_end = nav.rig.t + secs
    while nav.rig.t < t_end - 1e-6:
        err = (nav.yaw() - y0 + math.pi) % (2 * math.pi) - math.pi
        nav.ctl.cmd[:3] = [APPROACH_V, 0.0, clip(-3.0 * err, -0.4, 0.4)]
        nav.tick(0.1)
    nav.ctl.cmd[:3] = 0.0
    nav.tick(1.2)


def go_home(nav, stop_at=PERSON_STOP, timeout=60.0):
    """Развернуться к старту (по IMU) и идти к нему, не дойдя stop_at м (там человек). Плавно."""
    t0 = nav.rig.t
    while nav.rig.t - t0 < timeout:
        d = -nav.est[:2]
        dist = float(np.hypot(*d))
        err = (math.atan2(d[1], d[0]) - nav.est[2] + math.pi) % (2 * math.pi) - math.pi
        if dist < stop_at + 0.05:
            break
        if abs(err) > 0.25:                                  # сначала развернуться на месте
            nav.smooth(0.0, math.copysign(WZ, err))
        else:
            nav.smooth(APPROACH_V if dist > stop_at + 0.15 else 0.22, clip(1.5 * err, -0.5, 0.5))
        nav.tick()
    nav.stop()
    # лицом к старту (человек там) — если до него ещё есть расстояние, иначе направление не определено
    t1 = nav.rig.t
    while nav.rig.t - t1 < 15 and np.hypot(*nav.est[:2]) > 0.3:
        d = -nav.est[:2]
        err = (math.atan2(d[1], d[0]) - nav.est[2] + math.pi) % (2 * math.pi) - math.pi
        if abs(err) < 0.2:
            break
        nav.smooth(0.0, math.copysign(WZ, err))
        nav.tick()
    nav.stop()


def near_ground(eyes):
    """Ближе этого (м перед тазом) пол уже не виден — нижний край кадра (по текущей позе камеры)."""
    g = eyes.g
    p = g.ground(g.cx, g.h - 2, 0.0)
    return float(p[0]) if p is not None else 1.5


def lean(rig, waist, secs=1.5):
    """Наклонить корпус (талия вперёд) — посмотреть вниз, на коробку у ног."""
    ctl, u0, t0 = rig.ctl, rig.ctl.upper.copy(), rig.t
    u1 = u0.copy()
    u1[14] = waist

    def f(t):
        k = min(1.0, (t - t0) / secs)
        ctl.upper = u0 + (k * k * (3 - 2 * k)) * (u1 - u0)
    rig.run(secs + 0.5, f)


def true_rel(sim):
    import mujoco  # noqa: F401
    dx, dy = sim.box_pos()[:2] - sim.d.qpos[:2]
    yw = sim.full["rpy"][2]
    return math.cos(yw) * dx + math.sin(yw) * dy, -math.sin(yw) * dx + math.cos(yw) * dy


def mission(rig, body, eyes, give_fn, status_fn, sim=None):
    """Заезд с полом: найти → подойти → взять → к человеку → отдать.
    Вблизи камера головы пол у ног не видит (на роботе — ближе ~1,3 м от таза): последний шаг вслепую, потом
    наклон корпуса LEAN → снова видно коробку → поправка маленьким шагом (вперёд/назад/вбок) → захват по замеру."""
    import homie_grab_lab as G
    nav = Nav(rig, body)
    view_x = near_ground(eyes) + BOX_D / 2 + 0.12
    print(f"\n== поиск коробки (камера видит пол дальше {near_ground(eyes):.2f} м — подход до {view_x:.2f} м)", flush=True)
    s = search(eyes, nav)
    print("   вижу:", s, flush=True)
    print("\n== подход (пока коробка видна целиком)", flush=True)
    approach(eyes, nav, view_x)
    m = median_look(eyes, nav)
    if m is None:
        raise RuntimeError("у коробки: не вижу её целиком")
    sx, sy = m
    dist = sx - GRAB_X
    print(f"   коробка: {sx:.2f} м вперёд, {sy:+.2f} вбок → шаг {dist:.2f} м"
          + (" | истинно %.2f %+.2f" % true_rel(sim) if sim is not None else ""), flush=True)
    step_forward(nav, dist)
    bx, by = None, None
    for attempt in range(3):
        lean(rig, LEAN)
        m = median_look(eyes, nav)
        if m is None:
            print("   наклонился — коробку целиком не вижу; беру по счёту шага", flush=True)
            bx, by = sx - dist, sy
            break
        bx, by = m
        print(f"   наклонился, вижу коробку: {bx:.2f} вперёд, {by:+.2f} вбок"
              + (" | истинно %.2f %+.2f" % true_rel(sim) if sim is not None else ""), flush=True)
        ex, ey = bx - GRAB_X, by
        if abs(ex) <= FIX_X and abs(ey) <= FIX_Y or attempt == 2:
            break
        lean(rig, 0.0)                                       # шагать — с прямым корпусом
        if abs(ey) > FIX_Y:                                  # вбок
            secs = max(0.3, abs(ey) / 0.18 - 0.25)
            rig.ctl.cmd[:3] = [0.0, math.copysign(0.22, ey), 0.0]
            nav.tick(secs)
            rig.ctl.cmd[:3] = 0.0
            nav.tick(1.2)
        if ex > FIX_X:                                       # вперёд
            step_forward(nav, ex)
        elif ex < -FIX_X:                                    # назад (робот назад идёт ~вдвое медленнее)
            rig.ctl.cmd[:3] = [-0.30, 0.0, 0.0]
            nav.tick(max(0.5, -ex / (0.5 * nav.speed)))
            rig.ctl.cmd[:3] = 0.0
            nav.tick(1.2)
    print("\n== захват с пола по ({bx:.2f}, {by:+.2f})".format(bx=bx, by=by), flush=True)
    G.Lab.go_ik(rig, box_xy=(bx, by), carry=False)
    status_fn("встал с коробкой")
    if sim is not None:
        print(f"   [симуляция] коробка на высоте {sim.box_pos()[2]:.2f} м", flush=True)
    print("\n== к человеку (на старт)", flush=True)
    go_home(nav)
    status_fn("у человека")
    if sim is not None:
        print(f"   [симуляция] таз в {np.hypot(*sim.d.qpos[:2]):.2f} м от старта, коробка на {sim.box_pos()[2]:.2f} м",
              flush=True)
        sim.pull_box_after = sim.sim_t + 6.0
    give_fn()
    return nav


def walk_test(rig, body, status_fn):
    """Проба ходьбы без коробки: вперёд ~0,6 м, развернуться, назад к старту, развернуться обратно."""
    nav = Nav(rig, body)
    print("\n== вперёд 2 с", flush=True)
    t0 = rig.t
    while rig.t - t0 < 2.5:
        nav.smooth(APPROACH_V, 0.0)
        nav.tick()
    nav.stop()
    status_fn(f"прошёл (по счёту) {np.hypot(*nav.est[:2]):.2f} м")
    print("\n== назад к старту (разворот + шаги)", flush=True)
    go_home(nav, stop_at=0.10)
    status_fn("на старте")
    return nav
