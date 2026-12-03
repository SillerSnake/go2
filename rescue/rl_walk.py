"""Ходьба G1 нейросетью Unitree (unitree_rl_gym, pre_train/g1/motion.pt), посчитанной в numpy — без torch.

Сеть управляет 12 суставами ног (50 Гц, цели положений с kp/kd из конфигурации Unitree). Талия и руки — наши
(держать коробку). Вход 47: угл. скорость таза ×0.25, гравитация в системе таза, команда (vx, vy, wz)×(2, 2, 0.25),
углы ног − стойка, скорости ног ×0.05, прошлое действие, sin/cos фазы шага (период 0,8 с).
Выход 12 → цель = действие × 0,25 + стойка.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KPS = np.array([100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40], float)
KDS = np.array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2], float)
DEFAULT = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0], float)
ANG_VEL_SCALE, DOF_POS_SCALE, DOF_VEL_SCALE, ACTION_SCALE = 0.25, 1.0, 0.05, 0.25
CMD_SCALE = np.array([2.0, 2.0, 0.25])
MAX_CMD = np.array([0.8, 0.5, 1.57])
PERIOD = 0.8
DT = 0.02


def gravity_in_body(quat_wxyz):
    qw, qx, qy, qz = quat_wxyz
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


def quat_from_rpy(roll, pitch, yaw=0.0):
    cr, sr, cp, sp = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


class Policy:
    def __init__(self, path=os.path.join(HERE, "g1_walk_policy.npz")):
        w = np.load(path)
        self.Wih, self.Whh = w["memory__weight_ih_l0"], w["memory__weight_hh_l0"]
        self.b = w["memory__bias_ih_l0"] + w["memory__bias_hh_l0"]
        self.W0, self.b0 = w["actor__0__weight"], w["actor__0__bias"]
        self.W1, self.b1 = w["actor__2__weight"], w["actor__2__bias"]
        self.H = self.Whh.shape[1]
        self.reset()

    def reset(self):
        self.h, self.c = np.zeros(self.H), np.zeros(self.H)

    def __call__(self, obs):
        g = self.Wih @ obs + self.Whh @ self.h + self.b          # порядок ворот PyTorch: i, f, g, o
        H = self.H
        i, f = 1 / (1 + np.exp(-g[:H])), 1 / (1 + np.exp(-g[H:2 * H]))
        gg, o = np.tanh(g[2 * H:3 * H]), 1 / (1 + np.exp(-g[3 * H:]))
        self.c = f * self.c + i * gg
        self.h = o * np.tanh(self.c)
        x = self.W0 @ self.h + self.b0
        x = np.where(x > 0, x, np.expm1(x))                       # ELU
        return self.W1 @ x + self.b1


class Walker:
    """Шаг 50 Гц: по состоянию ног/таза и команде скорости → цели 12 суставов ног."""

    def __init__(self, policy=None):
        self.policy = policy or Policy()
        self.action = np.zeros(12)
        self.t = 0.0
        self.cmd = np.zeros(3)

    def reset(self):
        self.policy.reset()
        self.action[:] = 0.0
        self.t = 0.0

    def step(self, q12, dq12, omega, quat_wxyz):
        obs = np.zeros(47)
        obs[:3] = np.asarray(omega) * ANG_VEL_SCALE
        obs[3:6] = gravity_in_body(quat_wxyz)
        obs[6:9] = np.clip(self.cmd, -MAX_CMD, MAX_CMD) * CMD_SCALE
        obs[9:21] = (np.asarray(q12) - DEFAULT) * DOF_POS_SCALE
        obs[21:33] = np.asarray(dq12) * DOF_VEL_SCALE
        obs[33:45] = self.action
        ph = (self.t % PERIOD) / PERIOD
        obs[45:47] = np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)
        self.action = self.policy(obs.astype(np.float32).astype(float))
        self.t += DT
        return self.action * ACTION_SCALE + DEFAULT
