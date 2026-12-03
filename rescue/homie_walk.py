"""Ходьба и присед G1 нейросетью OpenHomie (InternRobotics/OpenHomie, HomieDeploy/deploy.onnx, CC BY-NC 4.0).

Сеть управляет 12 суставами ног (50 Гц). Команда: скорость вперёд vx, вбок vy (м/с), поворот wz (рад/с) и ВЫСОТА таза
h (м: 0,74 — стоя, вниз до ~0,2 — присед). Талия и руки — наши: сеть их только видит (обучена держать равновесие,
пока руками работает человек-оператор), значит руками можно брать коробку на ходу и в приседе.

Вход сети: 6 последних наблюдений по 76 чисел (старые → новые):
  команда (vx, vy, wz, h) × (2, 2, 0,25, 1) | угл. скорость таза × 0,5 | гравитация в системе таза |
  27 суставов − стойка (ноги 0–11, талия-поворот 12, руки 15–28; талия вбок/вперёд НЕ входят — держим их в 0) |
  скорости тех же 27 × 0,05 | прошлое действие (12).
Выход: 12 → цель ног = действие × 0,25 + стойка. Это взято из HomieDeploy/g1_gym_deploy/envs/lcm_agent.py.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(os.path.dirname(HERE), "vendor", "OpenHomie", "HomieDeploy", "deploy.onnx")

OBS_IDX = list(range(13)) + list(range(15, 29))          # 27 суставов в наблюдении
DEFAULT29 = np.zeros(29)
DEFAULT29[:12] = [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0]
# жёсткость как на роботе в OpenHomie (lcm_agent.p_gains/d_gains); талия вбок/вперёд — 300/5 (держать в 0)
KP27 = [150, 150, 150, 300, 40, 40, 150, 150, 150, 300, 40, 40, 300,
        200, 200, 200, 100, 20, 20, 20, 200, 200, 200, 100, 20, 20, 20]
KD27 = [2, 2, 2, 4, 4, 4, 2, 2, 2, 4, 4, 4, 5,
        4, 4, 4, 1, 0.5, 0.5, 0.5, 4, 4, 4, 1, 0.5, 0.5, 0.5]
KP = np.zeros(29)
KD = np.zeros(29)
KP[OBS_IDX], KD[OBS_IDX] = KP27, KD27
KP[[13, 14]], KD[[13, 14]] = 300.0, 5.0
CMD_SCALE = np.array([2.0, 2.0, 0.25, 1.0])
H_STAND, H_MIN = 0.74, 0.20
DT = 0.02
HIST = 6
OBS1 = 76


def rot_from_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


class HomiePolicy:
    def __init__(self, path=None):
        # 03.12: numpy-прогон той же сети (np_onnx, совпадает с onnxruntime до 1e-5) — на роботе onnxruntime нет,
        # а в симуляции и на роботе должен работать один и тот же код
        import np_onnx
        self.net = np_onnx.NpOnnx()
        self.reset()

    def reset(self):
        self.hist = np.zeros(HIST * OBS1, np.float32)
        self.action = np.zeros(12, np.float32)

    def step(self, cmd4, q29, dq29, gyro, rpy):
        g = rot_from_rpy(rpy[0], rpy[1], rpy[2]).T @ np.array([0.0, 0.0, -1.0])
        ob = np.concatenate([np.asarray(cmd4) * CMD_SCALE, np.asarray(gyro) * 0.5, g,
                             (np.asarray(q29) - DEFAULT29)[OBS_IDX], np.asarray(dq29)[OBS_IDX] * 0.05,
                             self.action]).astype(np.float32)
        self.hist = np.concatenate([self.hist[OBS1:], ob])
        self.action = self.net.run(self.hist[None, :])[0].astype(np.float32)
        return self.action * 0.25 + DEFAULT29[:12]


class HomieCtl:
    """Шаг 50 Гц: ноги — сеть, талия и руки — upper (наши цели). cmd = [vx, vy, wz, h]."""

    def __init__(self, body, upper29=None):
        self.body, self.policy = body, HomiePolicy()
        self.cmd = np.array([0.0, 0.0, 0.0, H_STAND])
        self.upper = np.array(upper29 if upper29 is not None else DEFAULT29, float).copy()
        self.upper[[13, 14]] = 0.0                       # талия вбок/вперёд: 0, но можно задать (наклон к коробке)
        self.target = self.upper.copy()
        self.kp, self.kd = KP.copy(), KD.copy()

    def step(self):
        f = self.body.full
        if f is None:
            return
        legs = self.policy.step(self.cmd, f["q"], f["dq"], f["gyro"], f["rpy"])
        self.target[:12] = legs
        self.target[12:] = self.upper[12:]              # талия вбок/вперёд сеть не видит — наклон корпуса задаём мы
        self.body.send_low(self.target, self.kp, self.kd)
