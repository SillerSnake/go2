"""Физическая симуляция G1 (MuJoCo, модель Unitree G1 29-DoF + кисти Dex3 из mujoco_menagerie) с тем же интерфейсом,
что у настоящего робота в наших программах: body.full / arm_state() / send_arm(q, weight) / send_hand() и loco
(GetFsmId / SetFsmId / Damp / Move ...). Программы захвата запускаются в ней флагом --physics.

ЧТО ЧЕСТНО: руки, талия и кисти — физика (PD-регуляторы как у робота, вес arm_sdk смешивает нашу команду с командой
контроллера Unitree), коробка — тело с массой и трением, все касания (рука–бедро, ладонь–коробка, коробка–пол).
ЧЕГО НЕТ: встроенного контроллера Unitree (равновесие, ходьба, присед) — он есть только в прошивке. Поэтому таз
«ведётся» по траектории (сварен с невидимой опорой), а ноги идут в позы по замерам с нашего робота:
стоя; присед 706 за ~4,5 с (колени 2,86 рад, таз +23°, талия → 0,42 рад); через 7,4 с — демпфирование; команда «встать»
во время приседа игнорируется; подъём из демпфирования за 6,2 с → 801 → 802 (всё как на роботе 26.11).
Упасть робот в симуляции не может — равновесие проверяется только на настоящем роботе.

Руки в демпфировании НЕ слушаются (проверено на роботе 30.11: локоть 0,02 рад из 0,15) — arm_sdk_in_damp=False.
"""
import math
import os
import threading
import time

import numpy as np

import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MENAGERIE = os.path.join(ROOT, "vendor", "mujoco_menagerie", "unitree_g1")
VIDEO_DIR = os.path.join(ROOT, "sim_output", "videos")

LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
BODY_JOINTS = ([f"left_{n}_joint" for n in LEG] + [f"right_{n}_joint" for n in LEG]
               + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
               + [f"left_{n}_joint" for n in ARM] + [f"right_{n}_joint" for n in ARM])            # = порядок Unitree 0..28
HAND = ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]           # порядок Dex3 0..6
WAIST, ARMS = [12, 13, 14], list(range(15, 29))

# Позы «контроллера Unitree» (замеры с нашего робота 24–26.11)
STAND = {"knee": 0.30, "ankle": -0.20, "pelvis_pitch": 0.03, "waist_pitch": 0.0}
SQUAT = {"knee": 2.86, "ankle": -0.75, "pelvis_pitch": math.radians(23), "waist_pitch": 0.42}
POLICY_ARMS = np.array([0.18, 0.12, 0.03, 1.21, -0.06, 0.0, 0.14,
                        0.21, -0.13, -0.03, 1.21, 0.15, -0.01, -0.16])     # руки робота в обычной стойке
SQUAT_S, DAMP_AFTER, STANDUP_S = 4.5, 7.4, 6.2
# Наше низкоуровневое управление (свободный робот): жёсткость/демпфирование суставов. Ноги: бедро pitch/roll/yaw,
# колено, голеностоп pitch/roll; талия; руки — как в arm_sdk. Предел моментов моторов в модели (колено 139 Н·м и т. д.).
_LEG_KP, _LEG_KD = [200, 200, 120, 250, 350, 150], [5, 5, 3, 6, 6, 4]     # голеностоп жёсткий: kp > m·g·h/2 ≈ 120
LOW_KP = np.array(_LEG_KP * 2 + [200, 200, 200] + [60] * 14, float)
LOW_KD = np.array(_LEG_KD * 2 + [5, 5, 5] + [1.5] * 14, float)
CAM_PITCH, CAM_FOVY, CAM_W, CAM_H =math.radians(32), 58.0, 640, 480    # камера на голове (в симуляции)


STUB_HANDS = os.environ.get("G1_DEX3") != "1"  # 03.12: на чемпионате кисти-заглушки — в симуляции резиновые «варежки» из модели Unitree (g1.xml)


def stub_scene():
    """Сцена G1 с кистями-заглушками: пальцы Dex3 оставлены как суставы (чтобы код кистей не ломался), но невидимы и
    без столкновений; вместо ладони Dex3 — резиновая кисть (rubber_hand) из g1.xml, с ней же столкновения."""
    import re
    src = open(os.path.join(MENAGERIE, "g1_with_hands.xml"), encoding="utf-8").read()
    for side in ("left", "right"):
        src = src.replace(f'<mesh file="{side}_hand_palm_link.STL"/>',
                          f'<mesh file="{side}_hand_palm_link.STL"/><mesh file="{side}_rubber_hand.STL"/>')
        src = src.replace(f'mesh="{side}_hand_palm_link"/>', f'mesh="{side}_rubber_hand"/>')
    src = re.sub(r'(<geom[^>]*class="visual"[^>]*mesh="\w+_hand_(?:thumb|index|middle)_\d_link")',
                 r'\1 rgba="0 0 0 0"', src)
    src = re.sub(r'(<geom[^>]*class="collision"[^>]*mesh="\w+_hand_(?:thumb|index|middle)_\d_link")',
                 r'\1 contype="0" conaffinity="0"', src)
    pid = os.getpid()                                # свои файлы — для параллельных прогонов
    with open(os.path.join(MENAGERIE, f"_g1_stub_hands_{pid}.xml"), "w", encoding="utf-8") as f:
        f.write(src)
    sc = open(os.path.join(MENAGERIE, "scene_with_hands.xml"), encoding="utf-8").read()
    with open(os.path.join(MENAGERIE, f"_scene_stub_hands_{pid}.xml"), "w", encoding="utf-8") as f:
        f.write(sc.replace('file="g1_with_hands.xml"', f'file="_g1_stub_hands_{pid}.xml"'))
    return f"_scene_stub_hands_{pid}.xml"


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


SCENE = """<mujoco model="g1 rescue">
  <include file="{scene}"/>
  <option timestep="{dt}"><flag multiccd="{multiccd}"/></option>
  <visual><global offwidth="960" offheight="720"/></visual>
  <worldbody>
    <body name="base_target" mocap="true" pos="0 0 0.793"/>
    {extra}
    <body name="box" pos="{bx} {by} {bz}" quat="{bq}">
      <freejoint name="box_free"/>
      <geom name="box" type="box" size="{hx} {hy} {hz}" mass="{mass}" friction="{fr} 0.01 0.001" rgba="1 0.62 0.1 1"/>
    </body>
  </worldbody>
  <equality><weld name="pelvis_hold" body1="pelvis" body2="base_target" solref="0.004 1"/></equality>
</mujoco>
"""


class SimLoco:
    """Режимы робота как у LocoClient (только то, что видели на настоящем роботе)."""

    def __init__(self, sim):
        self.sim = sim

    def Init(self):
        pass

    def SetTimeout(self, t):
        pass

    def GetFsmId(self):
        return 0, self.sim.fsm

    def SetFsmId(self, fsm):
        self.sim.command_fsm(int(fsm))
        return 0

    def Damp(self):
        self.sim.command_fsm(1)

    def Start(self):
        self.sim.command_fsm(500)

    def Squat2StandUp(self):
        self.sim.command_fsm(706)

    def StandUp2Squat(self):
        self.sim.command_fsm(706)

    def LowStand(self):
        print("   [симуляция] LowStand: высота стойки в симуляции не моделируется")

    def HighStand(self):
        pass

    def Move(self, vx, vy, vyaw, continous_move=False):
        self.sim.walk_cmd, self.sim.walk_until = (vx, vy, vyaw), self.sim.now_sim + 1.0

    def move(self, vx, vy, vyaw):
        self.Move(vx, vy, vyaw)

    def StopMove(self):
        self.sim.walk_cmd = (0.0, 0.0, 0.0)

    def stop(self):
        self.StopMove()


class G1Sim:
    """Работает в реальном времени в своём потоке. Интерфейс как у p.RobotBody."""

    def __init__(self, box_x=0.40, box_size=(0.30, 0.30, 0.30), box_mass=0.5, box_friction=0.8, box_z=None,
                 arm_sdk_in_damp=False, video=None, dt=0.002, view=False, box_y=0.0, box_yaw=0.0, stand=False,
                 drop=None, camera=False, free=False, threaded=True, table=None):
        """box_z — высота центра коробки (по умолчанию на полу); stand — серая подставка под коробкой;
        drop — зелёный стол (x, y, высота верха) — куда относить; camera — камера на голове (head_cam)."""
        hx, hy, hz = (s / 2 for s in box_size)
        bz = (box_z if box_z is not None else hz) + 0.001
        extra = ""
        if table is not None and bz - hz > 0.05:     # 03.12: настоящий стол (столешница на 4 ножках) — под него можно
            depth, width, edge = table              # подойти ногами; edge — от переднего края до центра коробки
            top = bz - hz - 0.001
            ty = math.atan2(box_y, box_x)            # стол повёрнут передним краем к старту
            c, s = math.cos(ty), math.sin(ty)
            cx, cy = box_x + c * (depth / 2 - edge), box_y + s * (depth / 2 - edge)
            extra += (f'<geom name="stand" type="box" pos="{cx} {cy} {top - 0.015}" size="{depth / 2} {width / 2} 0.015" '
                      f'euler="0 0 {ty}" rgba="0.55 0.45 0.35 1"/>')
            for lx, ly in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                px = cx + c * lx * (depth / 2 - 0.03) - s * ly * (width / 2 - 0.03)
                py = cy + s * lx * (depth / 2 - 0.03) + c * ly * (width / 2 - 0.03)
                extra += (f'<geom type="box" pos="{px} {py} {(top - 0.03) / 2}" size="0.02 0.02 {(top - 0.03) / 2}" '
                          f'rgba="0.4 0.32 0.25 1"/>')
        elif stand and bz - hz > 0.05:               # подставка уже коробки — руки обхватывают коробку с боков
            sh = (bz - hz - 0.001) / 2
            extra += (f'<geom name="stand" type="box" pos="{box_x} {box_y} {sh}" size="0.12 0.12 {sh}" '
                      f'euler="0 0 {box_yaw}" rgba="0.55 0.55 0.6 1"/>')
        if drop is not None:
            dx, dy, dh = drop
            if dh > 1.0:                    # «судья»: высокая зелёная фигура (камера видит её над коробкой в руках)
                extra += (f'<geom name="drop" type="cylinder" pos="{dx} {dy} {dh / 2}" size="0.18 {dh / 2}" '
                          f'rgba="0.15 0.65 0.25 1"/>')
            else:                           # стол
                extra += (f'<geom name="drop" type="box" pos="{dx} {dy} {dh / 2}" size="0.25 0.35 {dh / 2}" '
                          f'rgba="0.15 0.65 0.25 1"/>')
        bq = f"{math.cos(box_yaw / 2)} 0 0 {math.sin(box_yaw / 2)}"
        scene = stub_scene() if STUB_HANDS else "scene_with_hands.xml"
        # кисти-заглушки — плоские резиновые «варежки»: касание пятном, а не точкой (иначе коробка между двумя
        # точками свободно качается и выпадает — 03.12). multiccd даёт несколько точек касания плоской грани.
        xml = SCENE.format(scene=scene, multiccd="enable" if STUB_HANDS else "disable", dt=dt, bx=box_x, by=box_y, bz=bz, bq=bq, hx=hx, hy=hy, hz=hz, mass=box_mass,
                           fr=box_friction, extra=extra)
        path = os.path.join(MENAGERIE, f"_rescue_scene_{os.getpid()}.xml")    # свой файл — для параллельных прогонов
        with open(path, "w", encoding="utf-8") as f:
            f.write(xml)
        spec = mujoco.MjSpec.from_file(path)
        for fn in (path, os.path.join(MENAGERIE, f"_g1_stub_hands_{os.getpid()}.xml"),
                   os.path.join(MENAGERIE, f"_scene_stub_hands_{os.getpid()}.xml")):
            try:
                os.remove(fn)
            except OSError:
                pass
        self.camera = camera
        if camera:
            # камера на голове: смотрит вперёд и вниз на CAM_PITCH, угол обзора 58° по вертикали (как глубина D435)
            a = CAM_PITCH
            rot = np.array([[0, math.sin(a), -math.cos(a)], [-1, 0, 0], [0, math.cos(a), math.sin(a)]])  # столбцы x,y,z
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rot.flatten())
            spec.body("torso_link").add_camera(name="head_cam", pos=[0.06, 0.0, 0.43], quat=quat, fovy=CAM_FOVY)
        self.m = spec.compile()
        if STUB_HANDS:                               # пальцы Dex3 (в т. ч. коробочка большого пальца) — без касаний
            for i in range(self.m.ngeom):
                bn = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[i]) or ""
                if "_hand_" in bn:
                    self.m.geom_contype[i] = self.m.geom_conaffinity[i] = 0
                    self.m.geom_rgba[i][3] = 0.0
        self.free, self.low = free, None
        if free:                       # таз НЕ приварен: робот стоит сам на наших командах суставам и может упасть
            eq = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, "pelvis_hold")
            self.m.eq_active0[eq] = 0
        self.d = mujoco.MjData(self.m)
        self.kd = mujoco.MjData(self.m)                                         # для расчёта позы таза
        m = self.m
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.qadr = np.array([m.jnt_qposadr[jid(n)] for n in BODY_JOINTS])
        self.vadr = np.array([m.jnt_dofadr[jid(n)] for n in BODY_JOINTS])
        self.act = np.array([aid(n) for n in BODY_JOINTS])
        self.hand_q, self.hand_v, self.hand_act = {}, {}, {}
        for side in ("left", "right"):
            names = [f"{side}_hand_{n}_joint" for n in HAND]
            self.hand_q[side] = np.array([m.jnt_qposadr[jid(n)] for n in names])
            self.hand_v[side] = np.array([m.jnt_dofadr[jid(n)] for n in names])
            self.hand_act[side] = np.array([aid(n) for n in names])
        self.force_lim = np.array([m.actuator_forcerange[a, 1] if m.actuator_forcelimited[a] else 1e9 for a in self.act])
        self.mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_target")]
        self.pelvis_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.box_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "box")
        self.box_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "box")
        self.foot_geoms = {s: [g for g in range(m.ngeom) if m.geom_bodyid[g] == mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
            for s in ("left", "right")}
        self.leg_pose_cache = {}

        # наша команда (arm_sdk) и кисти
        self.cmd, self.cmd_kp, self.cmd_kd, self.weight = np.zeros(29), np.zeros(29), np.zeros(29), 0.0
        self.hand_target = {s: np.zeros(7) for s in ("left", "right")}
        self.hand_gain = {s: (1.5, 0.2) for s in ("left", "right")}
        self.dead_joints = set()                      # (сторона, номер сустава Dex3): палец не работает
        self.arm_sdk_in_damp = arm_sdk_in_damp
        self.hold_waist, self.log = True, None

        # режим и поза «контроллера Unitree»
        self.now_sim = time.time()                                               # часы симуляции
        self.fsm, self.fsm_t, self.phase_from = 802, self.now_sim, dict(STAND)
        self.pose_now = dict(STAND)
        self.anchor = np.zeros(3)                                                # x, y, yaw середины стоп
        self.walk_cmd, self.walk_until = (0.0, 0.0, 0.0), 0.0
        self.loco = SimLoco(self)

        q = self.leg_q(STAND)
        self.d.qpos[self.qadr[:12]] = q
        self.d.qpos[self.qadr[ARMS]] = POLICY_ARMS
        pos, quat = self.pelvis_pose(STAND)
        self.d.qpos[0:3], self.d.qpos[3:7] = pos, quat
        self.d.mocap_pos[self.mocap], self.d.mocap_quat[self.mocap] = pos, quat
        mujoco.mj_forward(self.m, self.d)
        self.full = None
        self._update_full()
        if free:                                         # пока программа не прислала команду — держать стойку
            self.low = (self.full["q"].copy(), LOW_KP.copy(), LOW_KD.copy())

        self.video_path, self.renderer, self.writer = video, None, None
        self.viewer = None
        self.view = view
        self.follow, self.follow_az = camera, 70.0        # с камерой робота — «оператор» ходит следом
        self.overlay, self.caption, self.head_frame = None, "", None
        self.running, self.lock = True, threading.Lock()
        self.contact_log, self._pairs = [], set()
        self.threaded, self.sim_t = threaded, 0.0
        if not threaded:                     # пошагово: время симуляции идёт только в advance() — быстрее реального
            self.t_start, self._n, self._next_frame = time.time(), 0, 0.0
            return
        threading.Thread(target=self._run, daemon=True).start()
        while self.full is None:
            time.sleep(0.01)

    def advance(self, dt):
        """Пошаговый режим: прокрутить физику на dt секунд (контроллер вызывается из нашей программы)."""
        steps_per_ctrl = max(1, int(round(0.02 / self.m.opt.timestep)))
        for _ in range(max(1, int(round(dt / self.m.opt.timestep)))):
            self.now_sim = self.t_start + self.sim_t
            if self._n % steps_per_ctrl == 0:
                self._control(self.now_sim)
            mujoco.mj_step(self.m, self.d)
            self._n += 1
            self.sim_t += self.m.opt.timestep
            if self._n % 2 == 0:
                self._update_full()
            if getattr(self, "camera", False) and self.sim_t >= getattr(self, "_next_head", 0.0):
                self._render_head()                          # 03.12: камера робота и в пошаговом режиме (10 кадров/с)
                self._next_head = getattr(self, "_next_head", 0.0) + 0.1
            if (self.video_path or self.view) and self.sim_t >= self._next_frame:
                self._render()
                self._next_frame += 1 / 25
                if self.view:                                # живое окно — в реальном времени
                    if not hasattr(self, "_wall0"):
                        self._wall0 = time.time() - self.sim_t
                    lag = (self._wall0 + self.sim_t) - time.time()
                    if lag > 0:
                        time.sleep(lag)

    # ---------- поза ног и таза ----------

    def leg_q(self, pose):
        """12 углов ног: колено и голеностоп из позы, бедро — так, чтобы стопа стояла ровно при наклоне таза."""
        key = (round(pose["knee"], 3), round(pose["ankle"], 3), round(pose["pelvis_pitch"], 3))
        if key in self.leg_pose_cache:
            return self.leg_pose_cache[key]
        hip = -(pose["pelvis_pitch"] + pose["knee"] + pose["ankle"])            # первое приближение
        for _ in range(30):                                                      # уточнить по кинематике модели
            q = self._legs(hip, pose)
            err = self._foot_pitch(q, pose["pelvis_pitch"])
            if abs(err) < 1e-4:
                break
            hip -= err
        q = self._legs(hip, pose)
        self.leg_pose_cache[key] = q
        return q

    @staticmethod
    def _legs(hip, pose):
        one = np.array([hip, 0.0, 0.0, pose["knee"], pose["ankle"], 0.0])
        return np.concatenate([one, one])

    def _fk(self, legs, pitch):
        k = self.kd
        k.qpos[:] = self.m.qpos0
        k.qpos[3:7] = [math.cos(pitch / 2), 0, math.sin(pitch / 2), 0]
        k.qpos[0:3] = 0
        k.qpos[self.qadr[:12]] = legs
        mujoco.mj_kinematics(self.m, k)
        return k

    def _foot_pitch(self, legs, pitch):
        k = self._fk(legs, pitch)
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        x_axis = k.xmat[b].reshape(3, 3)[:, 0]
        return math.atan2(-x_axis[2], x_axis[0])

    def pelvis_pose(self, pose):
        legs = self.leg_q(pose)
        k = self._fk(legs, pose["pelvis_pitch"])
        soles = [k.geom_xpos[g] for s in self.foot_geoms for g in self.foot_geoms[s]]
        sole_z = min(p[2] for p in soles) - 0.005
        mid = np.mean([[p[0], p[1]] for p in soles], axis=0)
        x, y, yaw = self.anchor
        c, s = math.cos(yaw), math.sin(yaw)
        rel = np.array([-mid[0], -mid[1]])
        pos = np.array([x + c * rel[0] - s * rel[1], y + s * rel[0] + c * rel[1], -sole_z + 0.001])
        qp = np.array([math.cos(pose["pelvis_pitch"] / 2), 0, math.sin(pose["pelvis_pitch"] / 2), 0])
        qy = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, qy, qp)
        return pos, quat

    # ---------- режимы ----------

    def command_fsm(self, fsm):
        now = self.now_sim
        with self.lock:
            if fsm == 706 and self.fsm in (500, 501, 801, 802):
                self.phase_from, self.fsm, self.fsm_t = self.current_pose(), 706, now          # присесть
                self.squat_dir = "down"
            elif fsm == 706 and self.fsm == 1:
                self.phase_from, self.fsm, self.fsm_t = self.current_pose(), 706, now          # встать из демпф.
                self.squat_dir = "up"
            elif fsm == 706:
                print("   [симуляция] команда 706 во время приседа — игнорируется (как на роботе)")
            elif fsm == 1:
                self.phase_from, self.fsm, self.fsm_t = self.current_pose(), 1, now
            elif fsm in (500, 501, 801, 802) and self.fsm in (500, 501, 801, 802):
                self.fsm = fsm
            else:
                print(f"   [симуляция] режим {fsm} из {self.fsm} не моделируется — игнорируется")

    def current_pose(self):
        return dict(getattr(self, "pose_now", STAND))

    def policy_pose(self, now):
        """Поза и режим, которые выставил бы контроллер Unitree сейчас."""
        t = now - self.fsm_t
        if self.fsm == 706 and getattr(self, "squat_dir", "down") == "down":
            if t > DAMP_AFTER:
                self.fsm, self.fsm_t, self.phase_from = 1, now, dict(self.pose_now)
                return self.pose_now
            k = smooth(t / SQUAT_S)
            return {n: self.phase_from[n] + k * (SQUAT[n] - self.phase_from[n]) for n in SQUAT}
        if self.fsm == 706:
            k = smooth(t / STANDUP_S)
            if t > STANDUP_S:
                self.fsm, self.fsm_t = 801, now
            return {n: self.phase_from[n] + k * (STAND[n] - self.phase_from[n]) for n in STAND}
        if self.fsm == 801 and t > 0.1:
            self.fsm = 802
        if self.fsm == 1:
            return self.phase_from
        return dict(STAND)

    # ---------- интерфейс как у RobotBody ----------

    def arm_state(self):
        return self.full["q"].copy()

    def hand_state(self, side):
        return self.d.qpos[self.hand_q[side]].copy()

    def send_arm(self, q, weight):
        import g1_podcast as p
        with self.lock:
            self.cmd = np.array(q, dtype=float)
            self.cmd_kp[:] = 0
            self.cmd_kd[:] = 0
            self.cmd_kp[ARMS], self.cmd_kd[ARMS] = p.ARM_KP, p.ARM_KD
            if self.hold_waist:
                self.cmd_kp[WAIST], self.cmd_kd[WAIST] = p.WAIST_KP, p.WAIST_KD
            self.weight = float(min(max(weight, 0.0), 1.0))
        if self.log is not None:
            self.log.append((time.time(), float(weight), self.cmd.copy(), self.full))
            if len(self.log) > 6000:
                del self.log[:1000]

    def send_hand(self, side, q, release=False):
        import g1_podcast as p
        self.hand_target[side] = np.array(q, dtype=float)
        self.hand_gain[side] = (0.0, 0.05) if release else (p.HAND_KP, p.HAND_KD)

    def set_free(self, free):
        """02.12: переключить на ходу. True — «Unitree выключен»: таз отпущен, суставы держат текущую позу (дальше
        send_low). False — «Unitree снова ходит»: таз ведёт контроллер от текущего места (стойка 802).
        ВНИМАНИЕ: возврат Unitree здесь ИДЕАЛЬНЫЙ (без режима 0 и Damp, как на роботе) — показ логики, не физики."""
        eq = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, "pelvis_hold")
        with self.lock:
            d = self.d
            if free:
                self.low = (self.full["q"].copy(), LOW_KP.copy(), LOW_KD.copy())
                d.eq_active[eq] = 0
                self.free = True
            else:
                d.mocap_pos[self.mocap] = d.xpos[self.pelvis_body].copy()
                d.mocap_quat[self.mocap] = d.xquat[self.pelvis_body].copy()
                x, y = d.xpos[self.pelvis_body][:2]
                self.anchor = np.array([x, y, self.full["rpy"][2]])
                self.fsm, self.fsm_t, self.phase_from = 802, self.now_sim, dict(STAND)
                self.walk_cmd, self.walk_until = (0.0, 0.0, 0.0), 0.0
                d.eq_active[eq] = 1
                self.free = False

    # ---------- диагностика ----------

    def place_box(self, x, y, z):
        """Переставить коробку (м, мир)."""
        j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "box_free")
        a, v = self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]
        with self.lock:
            self.d.qpos[a:a + 7] = [x, y, z, 1, 0, 0, 0]
            self.d.qvel[v:v + 6] = 0

    def box_pos(self):
        return self.d.xpos[self.box_body].copy()

    def contacts(self):
        """Кто чего касается: {(деталь1, деталь2), ...} — по телам."""
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[c.geom1]) or "мир"
            b2 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[c.geom2]) or "мир"
            out.add(tuple(sorted((b1, b2))))
        return out

    def hand_box_contacts(self):
        return sorted({b for pair in self.contacts() if "box" in pair for b in pair
                       if b != "box" and ("hand" in b or "wrist" in b or "elbow" in b)})

    # ---------- физика ----------

    def _update_full(self):
        d = self.d
        q = d.qpos[self.qadr].copy()
        dq = d.qvel[self.vadr].copy()
        tau = d.actuator_force[self.act].copy()
        w, x, y, z = d.xquat[self.pelvis_body]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.full = {"q": q, "dq": dq, "tau": tau, "temp": np.full(29, 45.0), "rpy": np.array([roll, pitch, yaw]), "gyro": d.qvel[3:6].copy(),
                     "time": time.time()}

    def _control(self, now):
        m, d = self.m, self.d
        if self.free:
            self._control_low()
            return
        pose = self.policy_pose(now)
        self.pose_now = pose
        damp = self.fsm in (0, 1)
        legs = self.leg_q(pose)
        # цели и жёсткость «контроллера Unitree»
        target, kp, kd = np.zeros(29), np.zeros(29), np.zeros(29)
        target[:12], kp[:12], kd[:12] = legs, (40.0 if damp else 300.0), 4.0
        target[14], kp[WAIST], kd[WAIST] = pose["waist_pitch"], (0.0 if damp else 200.0), (2.0 if damp else 5.0)
        target[ARMS], kp[ARMS], kd[ARMS] = POLICY_ARMS, (0.0 if damp else 40.0), (0.5 if damp else 1.0)
        # arm_sdk: вес смешивает нашу команду (руки + талия) с командой контроллера
        w = self.weight if (not damp or self.arm_sdk_in_damp) else 0.0
        with self.lock:
            sdk = WAIST + ARMS
            target[sdk] = (1 - w) * target[sdk] + w * self.cmd[sdk]
            kp[sdk] = (1 - w) * kp[sdk] + w * self.cmd_kp[sdk]
            kd[sdk] = (1 - w) * kd[sdk] + w * self.cmd_kd[sdk]
        for i, a in enumerate(self.act):
            m.actuator_gainprm[a, 0] = kp[i]
            m.actuator_biasprm[a, 1] = -kp[i]
            m.actuator_biasprm[a, 2] = -kd[i]
            d.ctrl[a] = target[i]
        for side in ("left", "right"):
            hkp, hkd = self.hand_gain[side]
            for i, a in enumerate(self.hand_act[side]):
                kp_i, kd_i = (0.0, 0.02) if (side, i) in self.dead_joints else (hkp, hkd)   # сломанный палец — без силы
                m.actuator_gainprm[a, 0] = kp_i
                m.actuator_biasprm[a, 1] = -kp_i
                m.actuator_biasprm[a, 2] = -kd_i
                d.ctrl[a] = self.hand_target[side][i]
        # ходьба: скользим опорой стоп (шагов нет — только перемещение)
        if self.fsm in (500, 501, 801, 802) and now < self.walk_until:
            vx, vy, vyaw = self.walk_cmd
            x, y, yaw = self.anchor
            dt = 0.02
            self.anchor = np.array([x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt,
                                    y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt, yaw + vyaw * dt])
        pos, quat = self.pelvis_pose(pose)
        d.mocap_pos[self.mocap], d.mocap_quat[self.mocap] = pos, quat

    # ---------- свободный робот: наше низкоуровневое управление всеми суставами (rt/lowcmd) ----------

    def send_low(self, q, kp, kd):
        """Цель, жёсткость и демпфирование для всех 29 суставов (как LowCmd при выключенном контроллере Unitree)."""
        with self.lock:
            self.low = (np.array(q, float), np.array(kp, float), np.array(kd, float))

    def _control_low(self):
        m, d = self.m, self.d
        with self.lock:
            target, kp, kd = self.low if self.low is not None else (np.zeros(29), np.zeros(29), np.full(29, 1.0))
        for i, a in enumerate(self.act):
            m.actuator_gainprm[a, 0] = kp[i]
            m.actuator_biasprm[a, 1] = -kp[i]
            m.actuator_biasprm[a, 2] = -kd[i]
            d.ctrl[a] = target[i]
        for side in ("left", "right"):
            hkp, hkd = self.hand_gain[side]
            for i, a in enumerate(self.hand_act[side]):
                kp_i, kd_i = (0.0, 0.02) if (side, i) in self.dead_joints else (hkp, hkd)   # сломанный палец — без силы
                m.actuator_gainprm[a, 0] = kp_i
                m.actuator_biasprm[a, 1] = -kp_i
                m.actuator_biasprm[a, 2] = -kd_i
                d.ctrl[a] = self.hand_target[side][i]
        x, y = d.xpos[self.pelvis_body][:2]
        self.anchor = np.array([x, y, self.full["rpy"][2]])          # камера оператора — за тазом

    def com_over_feet(self):
        """Центр масс относительно середины опоры стоп (м, вперёд/влево) и высота таза — только в симуляции."""
        d = self.d
        com = d.subtree_com[self.pelvis_body]                       # центр масс робота (без коробки)
        soles = [d.geom_xpos[g] for s in self.foot_geoms for g in self.foot_geoms[s]]
        lo, hi = np.min(soles, axis=0), np.max(soles, axis=0)
        mid = (lo + hi) / 2
        yaw = self.full["rpy"][2]
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = com[0] - mid[0], com[1] - mid[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy]), float(d.xpos[self.pelvis_body][2]), \
            float(min(p[2] for p in soles))

    def _make_renderer(self):
        if self.renderer is None:
            import cv2
            self.renderer = mujoco.Renderer(self.m, 480, 640)
            self.cam = mujoco.MjvCamera()
            self.cam.azimuth, self.cam.elevation, self.cam.distance = 75, -12, 1.7
            if self.follow:
                self.cam.elevation, self.cam.distance = -22, 2.8
            if self.video_path:
                os.makedirs(os.path.dirname(self.video_path), exist_ok=True)
                self.writer = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))

    def _render_head(self):
        """Кадр камеры робота: цвет (BGR) и глубина (м)."""
        import cv2
        self._make_renderer()
        self.renderer.update_scene(self.d, camera="head_cam")
        rgb = self.renderer.render()
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.d, camera="head_cam")
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "head_cam")
        x, y, yaw = self.anchor
        c, s = math.cos(yaw), math.sin(yaw)
        to_robot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])                 # мир → система робота
        pos = to_robot @ (self.d.cam_xpos[cid] - np.array([x, y, 0.0]))
        rot = to_robot @ self.d.cam_xmat[cid].reshape(3, 3)
        self.head_frame = (cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth, pos, rot, time.time())

    def _render(self):
        self._make_renderer()
        if self.follow:                                    # камера «оператора» идёт за роботом, смотрит сбоку
            yaw = math.degrees(self.anchor[2])
            da = ((yaw + self.follow_az) - self.cam.azimuth + 180) % 360 - 180
            self.cam.azimuth += 0.05 * da
            self.cam.lookat[:] = [self.anchor[0] + 0.3 * math.cos(self.anchor[2]),
                                  self.anchor[1] + 0.3 * math.sin(self.anchor[2]), 0.55]
        else:
            self.cam.lookat[:] = [self.anchor[0] + 0.2, self.anchor[1], 0.40]
        self.renderer.update_scene(self.d, self.cam)
        img = self.renderer.render()
        import cv2
        txt = f"{self.now_sim - self.t_start:5.1f}s  FSM {self.fsm}  w={self.weight:.2f}"
        frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if self.overlay is not None:                       # что видит робот (с рамками зрения) — в углу
            small = cv2.resize(self.overlay, (240, 180))
            frame[8:188, 392:632] = small
            cv2.rectangle(frame, (391, 7), (632, 188), (255, 255, 255), 1)
        cv2.putText(frame, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if self.caption:
            cv2.putText(frame, self.caption, (10, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(frame, self.caption, (10, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if self.writer is not None:
            self.writer.write(frame)
        if self.view:                                      # живое окно — те же кадры, что в видео
            cv2.imshow("G1 simulation", cv2.resize(frame, (960, 720)))
            cv2.waitKey(1)

    def _run(self):
        steps_per_ctrl = max(1, int(round(0.02 / self.m.opt.timestep)))
        self.t_start = time.time()
        sim_t, next_frame, next_head, n = 0.0, 0.0, 0.0, 0
        while self.running:
            now = self.t_start + sim_t
            self.now_sim = now
            if n % steps_per_ctrl == 0:
                self._control(now)
            mujoco.mj_step(self.m, self.d)
            n += 1
            sim_t += self.m.opt.timestep
            if n % 2 == 0:
                self._update_full()
            if n % 25 == 0:                                 # журнал касаний рук (для разбора)
                now_pairs = {pr for pr in self.contacts() if any(k in pr[0] + pr[1] for k in ("hand", "wrist", "elbow", "shoulder"))}
                for pr in now_pairs - self._pairs:
                    self.contact_log.append((round(sim_t, 2), "+", pr))
                self._pairs = now_pairs
            if self.camera and sim_t >= next_head:
                self._render_head()
                next_head += 0.1                            # камера робота — 10 кадров/с
            if (self.video_path or self.view) and sim_t >= next_frame:
                self._render()
                next_frame += 1 / 25
            if self.viewer is not None and n % 20 == 0:
                self.viewer.sync()
            lag = (self.t_start + sim_t) - time.time()
            if lag > 0:
                time.sleep(lag)
            self.slowdown = -lag
        if self.view and self.renderer is not None:       # окно: показать последнюю позу ещё 4 с
            import cv2
            end = time.time() + 4
            while time.time() < end:
                cv2.waitKey(50)
            cv2.destroyAllWindows()
        if self.writer is not None:                       # закрывать в этом же потоке (контекст OpenGL — его)
            self.writer.release()
        if self.renderer is not None:
            self.renderer.close()
        if self.viewer is not None:
            end = time.time() + 5                          # дать досмотреть последнюю позу
            while time.time() < end and self.viewer.is_running():
                self.viewer.sync()
                time.sleep(0.05)
            self.viewer.close()
        self.closed = True

    def close(self):
        if not self.threaded:
            if self.view and self.renderer is not None:
                import cv2
                end = time.time() + 3
                while time.time() < end:
                    cv2.waitKey(50)
                cv2.destroyAllWindows()
            if self.writer is not None:
                self.writer.release()
            if self.renderer is not None:
                self.renderer.close()
            if self.video_path:
                print("Видео симуляции:", self.video_path)
            return
        self.closed = False
        self.running = False
        end = time.time() + (8 if self.view else 3)
        while not self.closed and time.time() < end:
            time.sleep(0.02)
        if self.video_path:
            print("Видео симуляции:", self.video_path)
