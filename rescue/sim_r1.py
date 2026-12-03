"""Физическая симуляция Unitree R1 EDU (MuJoCo, официальная модель Unitree из unitree_rl_mjlab → vendor/unitree_r1)
с тем же интерфейсом, что у sim_g1.G1Sim: full / arm_state / send_arm / loco (Move, StopMove, GetFsmId, SetFsmId) /
head_frame (камера на голове) / box_pos / place_box / caption / overlay.

ЧТО ЧЕСТНО: руки и талия — физика (позиционные моторы с жёсткостью как в конфиге Unitree для R1), вес команды рук
смешивает нашу команду с позой «контроллера Unitree» (как rt/arm_sdk), коробка — тело с массой и трением.
ЧЕГО НЕТ: контроллера ходьбы/равновесия Unitree — таз «ведётся» по траектории (как в sim_g1), ноги держат стойку R1.
У R1 (по прошивке на нашем роботе) режимы: 0, 1, 4 (стойка), 701/702 (встать/лечь), 811 (ходьба) — приседа НЕТ;
наклона талии вперёд НЕТ (у R1 талия: только поворот и наклон вбок); кистей нет (концы рук — капсулы).
Поэтому R1 стоя достаёт ладонями не ниже ~0,60 м над полом.
"""
import math
import os
import threading
import time

import numpy as np

import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R1_DIR = os.path.join(ROOT, "vendor", "unitree_r1", "xmls")
VIDEO_DIR = os.path.join(ROOT, "sim_output", "videos")

JOINTS = ["left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
          "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
          "waist_roll", "waist_yaw",
          "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll",
          "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll"]
N = len(JOINTS)                                  # 24
WAIST, LEFT_ARM, RIGHT_ARM = [12, 13], list(range(14, 19)), list(range(19, 24))
ARMS = LEFT_ARM + RIGHT_ARM
MIRROR = np.array([1, -1, -1, 1, -1])            # правая рука = зеркало левой: roll, yaw, запястье — с другим знаком
# Жёсткость/демпфирование/предел момента (из r1_constants.py Unitree) по суставам
# ноги жёстче, чем в конфиге обучения: стойку на роботе держит контроллер Unitree, а при kp 100 стопы, «скользя» вместе
# с тазом, разводили ноги в шаг (01.12)
KP = np.array([300, 300, 300, 300, 150, 150] * 2 + [100, 100] + [40, 40, 20, 20, 20] * 2, float)
KD = np.array([6, 6, 6, 6, 4, 4] * 2 + [2, 2] + [2, 2, 1, 1, 1] * 2, float)
TAU = np.array([60, 60, 60, 60, 50, 50] * 2 + [60, 60] + [60, 60, 33, 33, 33] * 2, float)
STAND = np.zeros(N)
STAND[[0, 6]], STAND[[3, 9]], STAND[[4, 10]] = -0.1, 0.3, -0.2
POLICY_ARMS = np.array([0.35, 0.18, 0.0, 0.87, 0.0, 0.35, -0.18, 0.0, 0.87, 0.0])   # руки R1 в стойке (HOME Unitree)
STAND[ARMS] = POLICY_ARMS
ARM_KP, ARM_KD, WAIST_KP, WAIST_KD = 40.0, 2.0, 100.0, 2.0   # наша команда рук (как arm_sdk)
# наше низкоуровневое управление свободным R1: ноги жёстко (голеностоп kp > m·g·h/2 ≈ 85), талия, руки
LOW_KP = np.array([200, 200, 150, 250, 250, 120] * 2 + [150, 150] + [60, 60, 30, 30, 20] * 2, float)
LOW_KD = np.array([5, 5, 4, 6, 5, 4] * 2 + [4, 4] + [2, 2, 1, 1, 1] * 2, float)
CAM_PITCH, CAM_FOVY = math.radians(32), 58.0

SCENE = """<mujoco model="r1 rescue">
  <include file="r1.xml"/>
  <option timestep="{dt}"/>
  <visual><global offwidth="960" offheight="720"/><headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="5 5" texuniform="true" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid"/>
    <body name="base_target" mocap="true" pos="0 0 0.76"/>
    {extra}
    <body name="box" pos="{bx} {by} {bz}" quat="{bq}">
      <freejoint name="box_free"/>
      <geom name="box" type="box" size="{hx} {hy} {hz}" mass="{mass}" friction="{fr} 0.01 0.001" rgba="1 0.62 0.1 1"/>
    </body>
  </worldbody>
  <actuator>
{act}
  </actuator>
  <equality><weld name="pelvis_hold" body1="pelvis" body2="base_target" solref="0.004 1"/></equality>
</mujoco>
"""


class SimLoco:
    """Режимы R1 как у LocoClient R1 (сервис sport): 4 — стойка, 811 — ходьба, 1 — демпфирование."""

    def __init__(self, sim):
        self.sim = sim

    def Init(self):
        pass

    def SetTimeout(self, t):
        pass

    def GetFsmId(self):
        return 0, self.sim.fsm

    def SetFsmId(self, fsm):
        if fsm in (4, 811, 1, 0):
            self.sim.fsm = int(fsm)
        else:
            print(f"   [симуляция R1] режим {fsm} у R1 не моделируется (приседа у R1 нет) — игнорируется")
        return 0

    def Damp(self):
        self.sim.fsm = 1

    def Move(self, vx, vy, vyaw, continous_move=False):
        self.sim.walk_cmd, self.sim.walk_until = (vx, vy, vyaw), self.sim.now_sim + 1.0

    def StopMove(self):
        self.sim.walk_cmd = (0.0, 0.0, 0.0)


class R1Sim:
    def __init__(self, box_x=5.0, box_y=0.0, box_z=None, box_yaw=0.0, box_size=(0.30, 0.30, 0.30), box_mass=0.5,
                 box_friction=0.8, stand=False, drop=None, camera=False, video=None, view=False, dt=0.002,
                 free=False, threaded=True):
        hx, hy, hz = (s / 2 for s in box_size)
        bz = (box_z if box_z is not None else hz) + 0.001
        extra = ""
        if stand and bz - hz > 0.05:
            sh = (bz - hz - 0.001) / 2
            extra += (f'<geom name="stand" type="box" pos="{box_x} {box_y} {sh}" size="0.12 0.12 {sh}" '
                      f'euler="0 0 {box_yaw}" rgba="0.55 0.55 0.6 1"/>')
        if drop is not None:
            dx, dy, dh = drop                                  # столик судьи (зелёный) + сам судья (зелёная фигура)
            extra += (f'<geom name="drop" type="box" pos="{dx} {dy} {dh / 2}" size="0.22 0.30 {dh / 2}" '
                      f'rgba="0.15 0.65 0.25 1"/>')
        act = "\n".join(f'    <position name="{j}" joint="{j}_joint" kp="{KP[i]}" kv="{KD[i]}" '
                        f'forcerange="{-TAU[i]} {TAU[i]}" inheritrange="1"/>' for i, j in enumerate(JOINTS))
        xml = SCENE.format(dt=dt, bx=box_x, by=box_y, bz=bz, bq=f"{math.cos(box_yaw / 2)} 0 0 {math.sin(box_yaw / 2)}",
                           hx=hx, hy=hy, hz=hz, mass=box_mass, fr=box_friction, extra=extra, act=act)
        path = os.path.join(R1_DIR, f"_r1_scene_{os.getpid()}.xml")
        with open(path, "w", encoding="utf-8") as f:
            f.write(xml)
        spec = mujoco.MjSpec.from_file(path)
        os.remove(path)
        self.camera = camera
        if camera:
            a = CAM_PITCH
            rot = np.array([[0, math.sin(a), -math.cos(a)], [-1, 0, 0], [0, math.cos(a), math.sin(a)]])
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, rot.flatten())
            spec.body("torso_link").add_camera(name="head_cam", pos=[0.07, 0.0, 0.40], quat=quat, fovy=CAM_FOVY)
        for side in ("left", "right"):      # предплечья твёрдые (в r1.xml касаться может только кончик руки) — 01.12
            sgn = 1 if side == "left" else -1
            spec.body(f"{side}_elbow_link").add_geom(
                name=f"{side}_forearm_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.032, 0, 0],
                fromto=[0.015, 0.0, 0.0, 0.105, -0.028 * sgn, -0.011], group=3, rgba=[0.8, 0.8, 0.9, 1], friction=[1.0, 0.01, 0.001])
            spec.body(f"{side}_wrist_roll_link").add_geom(
                name=f"{side}_wrist_collision", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.03, 0, 0],
                fromto=[0.0, 0.0, 0.0, 0.06, 0.0, 0.0], group=3, rgba=[0.8, 0.8, 0.9, 1], friction=[1.0, 0.01, 0.001])
        for j in JOINTS:                     # инерция роторов моторов: в r1.xml её нет, Unitree задаёт её в конфиге обучения
            spec.joint(j + "_joint").armature = 0.01    # (r1_constants.py); без неё лёгкие звенья R1 дрожат (01.12)
        self.m = spec.compile()
        self.free, self.low = free, None
        if free:                    # таз НЕ приварен: R1 стоит сам на наших командах суставам и может упасть
            self.m.eq_active0[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_EQUALITY, "pelvis_hold")] = 0
        self.d = mujoco.MjData(self.m)
        m = self.m
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n + "_joint")
        self.qadr = np.array([m.jnt_qposadr[jid(n)] for n in JOINTS])
        self.vadr = np.array([m.jnt_dofadr[jid(n)] for n in JOINTS])
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS])
        self.mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_target")]
        self.pelvis_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.box_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "box")
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in ("left_foot", "right_foot")]
        self.cam_fovy = CAM_FOVY

        self.cmd, self.cmd_kp, self.cmd_kd, self.weight = STAND.copy(), np.zeros(N), np.zeros(N), 0.0
        self.fsm, self.now_sim = 811, time.time()
        self.anchor = np.zeros(3)
        self.walk_cmd, self.walk_until = (0.0, 0.0, 0.0), 0.0
        self.loco = SimLoco(self)
        self.lock = threading.Lock()
        self.log, self.hold_waist = None, True
        # стойка: ноги и руки в позе HOME, таз на такой высоте, чтобы стопы стояли на полу
        self.d.qpos[self.qadr] = STAND
        self.d.qpos[2], self.d.qpos[3:7] = 0.76, [1, 0, 0, 0]
        mujoco.mj_kinematics(m, self.d)
        sole = min(self.d.site_xpos[s][2] for s in self.feet)
        mid = np.mean([self.d.site_xpos[s][:2] for s in self.feet], axis=0)
        self.pelvis_off = np.array([-mid[0], -mid[1], 0.76 - sole + 0.002])    # таз относительно середины стоп
        self._place_pelvis()
        self.d.qpos[0:3] = self.d.mocap_pos[self.mocap]
        mujoco.mj_forward(m, self.d)
        self.full = None
        self._update_full()
        if free:
            self.low = (STAND.copy(), LOW_KP.copy(), LOW_KD.copy())

        self.video_path, self.renderer, self.writer, self.view = video, None, None, view
        self.overlay, self.caption, self.head_frame = None, "", None
        self.follow_az = 70.0
        self.running, self.threaded, self.sim_t = True, threaded, 0.0
        if not threaded:
            self.t_start, self._n, self._next_frame = time.time(), 0, 0.0
            return
        threading.Thread(target=self._run, daemon=True).start()
        while self.full is None:
            time.sleep(0.01)

    # ---------- таз и ходьба ----------

    def _place_pelvis(self):
        x, y, yaw = self.anchor
        c, s = math.cos(yaw), math.sin(yaw)
        ox, oy, oz = self.pelvis_off
        self.d.mocap_pos[self.mocap] = [x + c * ox - s * oy, y + s * ox + c * oy, oz]
        self.d.mocap_quat[self.mocap] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    # ---------- интерфейс как у RobotBody ----------

    def arm_state(self):
        return self.full["q"].copy()

    def send_arm(self, q, weight):
        with self.lock:
            self.cmd = np.array(q, dtype=float)
            self.cmd_kp[:], self.cmd_kd[:] = 0.0, 0.0
            self.cmd_kp[ARMS], self.cmd_kd[ARMS] = ARM_KP, ARM_KD
            self.cmd_kp[WAIST], self.cmd_kd[WAIST] = WAIST_KP, WAIST_KD
            self.weight = float(min(max(weight, 0.0), 1.0))

    def box_pos(self):
        return self.d.xpos[self.box_body].copy()

    def place_box(self, x, y, z):
        j = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "box_free")
        a, v = self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]
        with self.lock:
            self.d.qpos[a:a + 7] = [x, y, z, 1, 0, 0, 0]
            self.d.qvel[v:v + 6] = 0

    def palm(self, side="left"):
        """Ладонь (конец руки) в системе робота: x вперёд от середины стоп, y влево, z от пола."""
        p = self.d.site_xpos[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm")].copy()
        x, y, yaw = self.anchor
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = p[0] - x, p[1] - y
        return np.array([c * dx + s * dy, -s * dx + c * dy, p[2]])

    # ---------- физика ----------

    def _update_full(self):
        d = self.d
        w, x, y, z = d.xquat[self.pelvis_body]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.full = {"q": d.qpos[self.qadr].copy(), "dq": d.qvel[self.vadr].copy(),
                     "tau": d.actuator_force[self.act].copy(), "temp": np.full(N, 40.0),
                     "rpy": np.array([roll, pitch, yaw]), "gyro": d.qvel[3:6].copy(), "time": time.time()}

    def _control(self, now):
        m, d = self.m, self.d
        if self.free:
            self._control_low()
            return
        damp = self.fsm in (0, 1)
        target, kp, kd = STAND.copy(), KP.copy(), KD.copy()
        if damp:
            kp[:] = 0.0
        w = 0.0 if damp else self.weight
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
        if self.fsm == 811 and now < self.walk_until:
            vx, vy, vyaw = self.walk_cmd
            x, y, yaw = self.anchor
            self.anchor = np.array([x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * 0.02,
                                    y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * 0.02, yaw + vyaw * 0.02])
        self._place_pelvis()

    def _make_renderer(self):
        if self.renderer is None:
            import cv2
            self.renderer = mujoco.Renderer(self.m, 480, 640)
            self.cam = mujoco.MjvCamera()
            self.cam.azimuth, self.cam.elevation, self.cam.distance = 70, -20, 2.6
            if self.video_path:
                os.makedirs(os.path.dirname(self.video_path), exist_ok=True)
                self.writer = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))

    def _render_head(self):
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
        to_robot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        pos = to_robot @ (self.d.cam_xpos[cid] - np.array([x, y, 0.0]))
        rot = to_robot @ self.d.cam_xmat[cid].reshape(3, 3)
        self.head_frame = (cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth, pos, rot, time.time())

    def _render(self):
        import cv2
        self._make_renderer()
        yaw = math.degrees(self.anchor[2])
        da = ((yaw + self.follow_az) - self.cam.azimuth + 180) % 360 - 180
        self.cam.azimuth += 0.05 * da
        self.cam.lookat[:] = [self.anchor[0] + 0.3 * math.cos(self.anchor[2]),
                              self.anchor[1] + 0.3 * math.sin(self.anchor[2]), 0.55]
        self.renderer.update_scene(self.d, self.cam)
        frame = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        if self.overlay is not None:
            frame[8:188, 392:632] = cv2.resize(self.overlay, (240, 180))
            cv2.rectangle(frame, (391, 7), (632, 188), (255, 255, 255), 1)
        cv2.putText(frame, f"R1  {self.now_sim - self.t_start:5.1f}s  FSM {self.fsm}  w={self.weight:.2f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if self.caption:
            cv2.putText(frame, self.caption, (10, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(frame, self.caption, (10, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if self.writer is not None:
            self.writer.write(frame)
        if self.view:
            cv2.imshow("R1 simulation", cv2.resize(frame, (960, 720)))
            cv2.waitKey(1)

    def _run(self):
        steps_per_ctrl = max(1, int(round(0.02 / self.m.opt.timestep)))
        self.t_start = time.time()
        sim_t, next_frame, next_head, n = 0.0, 0.0, 0.0, 0
        while self.running:
            self.now_sim = self.t_start + sim_t
            if n % steps_per_ctrl == 0:
                self._control(self.now_sim)
            mujoco.mj_step(self.m, self.d)
            n += 1
            sim_t += self.m.opt.timestep
            if n % 2 == 0:
                self._update_full()
            if self.camera and sim_t >= next_head:
                self._render_head()
                next_head += 0.1
            if (self.video_path or self.view) and sim_t >= next_frame:
                self._render()
                next_frame += 1 / 25
            lag = (self.t_start + sim_t) - time.time()
            if lag > 0:
                time.sleep(lag)
        if self.view and self.renderer is not None:
            import cv2
            end = time.time() + 4
            while time.time() < end:
                cv2.waitKey(50)
            cv2.destroyAllWindows()
        if self.writer is not None:
            self.writer.release()
        if self.renderer is not None:
            self.renderer.close()
        self.closed = True

    # ---------- свободный R1: наше управление всеми суставами (как rt/lowcmd) ----------

    def send_low(self, q, kp, kd):
        with self.lock:
            self.low = (np.array(q, float), np.array(kp, float), np.array(kd, float))

    def _control_low(self):
        m, d = self.m, self.d
        with self.lock:
            target, kp, kd = self.low
        for i, a in enumerate(self.act):
            m.actuator_gainprm[a, 0] = kp[i]
            m.actuator_biasprm[a, 1] = -kp[i]
            m.actuator_biasprm[a, 2] = -kd[i]
            d.ctrl[a] = target[i]
        x, y = d.xpos[self.pelvis_body][:2]
        self.anchor = np.array([x, y, self.full["rpy"][2]])

    def com_over_feet(self):
        d = self.d
        com = d.subtree_com[self.pelvis_body]
        soles = [d.site_xpos[s] for s in self.feet]
        mid = np.mean(soles, axis=0)
        yaw = self.full["rpy"][2]
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = com[0] - mid[0], com[1] - mid[1]
        return np.array([c * dx + s * dy, -s * dx + c * dy]), float(d.xpos[self.pelvis_body][2]), 0.0

    def advance(self, dt):
        """Пошаговый режим: прокрутить физику на dt секунд."""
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
            if (self.video_path or self.view) and self.sim_t >= self._next_frame:
                self._render()
                self._next_frame += 1 / 25
                if self.view:
                    if not hasattr(self, "_wall0"):
                        self._wall0 = time.time() - self.sim_t
                    lag = (self._wall0 + self.sim_t) - time.time()
                    if lag > 0:
                        time.sleep(lag)

    def close(self):
        if not getattr(self, "threaded", True):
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
