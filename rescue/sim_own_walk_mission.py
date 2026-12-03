"""Показ в симуляции (03.12): миссия ЦЕЛИКОМ нашим управлением, Unitree не участвует ни разу.
  ходьба — нейросеть Unitree, посчитанная нами (rl_walk), стойка/присед/захват — наш баланс (own_squat),
  остановка ходьбы — «безударный» переход на наш баланс (rl_walk_real.Session).
Сценарий: найти коробку на полу камерой → дойти → остановиться → присесть, взять → встать → дойти с коробкой до
«судьи» (зелёная колонна) → остановиться → отдать (разжать пальцы и руки).

  python rescue/sim_own_walk_mission.py      → sim_output/videos/own_walk_mission_*.mp4
"""
import json
import math
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))
import fetch as F  # noqa: E402
import g1_podcast as p  # noqa: E402
import own_mission as OM  # noqa: E402
import own_robot as R  # noqa: E402
import own_squat as o  # noqa: E402
import rl_walk_real as RW  # noqa: E402
import sim_g1  # noqa: E402

BOX = (1.5, 0.5, 0.0, 0.0)           # x, y, подставка, поворот
JUDGE = (-0.6, 1.6, 1.6)             # «судья»: зелёная колонна (x, y, высота)


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def main():
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    video = os.path.join(sim_g1.VIDEO_DIR, "own_walk_mission_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    bx, by, bh, byaw = BOX
    # 03.12: ПОШАГОВО (threaded=False). В реальном времени с видео и камерой физика отставала от часов, а нейросеть
    # шагала по часам — неправильный темп, робот отклонялся назад и падал (артефакт симуляции, у робота часы одни).
    sim = sim_g1.G1Sim(box_x=bx, box_y=by, box_z=bh + 0.15, box_yaw=byaw, drop=JUDGE, camera=True, video=video,
                       free=True, threaded=False)
    sim.cam_fovy = sim_g1.CAM_FOVY

    runner = {"fn": None}
    sim.set_step = lambda fn: runner.update(fn=fn)
    sim.stopped = None
    sim.arm = sim.disarm = lambda: None
    sim._proc = type("P", (), {"is_alive": lambda self: True})()

    class SimTime:
        """Подменяет модуль time в наших модулях: sleep — крутит симуляцию (регулятор 50 Гц), time — её часы."""
        t0 = time.time()

        def time(self):
            return self.t0 + sim.sim_t

        perf_counter = monotonic = time

        def sleep(self, dt):
            for _ in range(max(1, int(round(dt / 0.02)))):
                fn = runner["fn"]
                if fn is not None:
                    fn()
                sim.advance(0.02)
                sim.state_t = self.time()
            if sim.d.qpos[2] < 0.45:
                raise RuntimeError("упал")

        def strftime(self, *a):
            return time.strftime(*a)
    st = SimTime()
    for mod in (R, o, OM, F, RW):
        mod.time = st

    class Wait:
        def __call__(self, dt):
            st.sleep(dt)

        def now(self):
            return st.time()
    wait = Wait()
    ses = RW.Session(sim, wait)
    eyes = F.Eyes(sim, cfg)

    def cap(text):
        sim.caption = text
        print(f"\n== {text}", flush=True)

    def go_to(what, x_goal, tol=0.04, timeout=60.0):
        """Идти нашей ходьбой, пока цель (по камере) не окажется x_goal впереди, по центру. Возврат — последний замер."""
        walk, last, lost, t0 = ses.walk, None, 0, st.time()
        while st.time() - t0 < timeout:
            wait(0.1)
            s = eyes.look(what)
            if what == "drop" and s is not None:
                s = F.Seen(x=s.x, y=s.y, top=s.top, near=s.near, yaw=None, z=s.z, kind=what)
            if s is None:
                lost += 1
                walk.cmd = np.array([0.0, 0.0, 0.4 if last is None else 0.0])   # не видно — поворачиваться искать
                if last is not None and lost > 15:
                    return last
                continue
            lost, last = 0, s
            if eyes.view is not None:
                sim.overlay = eyes.view
            bearing = math.atan2(s.y, s.x)
            ex, ey = s.x - x_goal, s.y
            if abs(ex) < tol and abs(ey) < tol:
                return s
            walk.cmd = np.array([clip(0.9 * ex, -0.25, 0.5) * max(0.0, math.cos(2 * bearing)),
                                 clip(1.0 * ey, -0.25, 0.25) if abs(ex) < 0.6 else 0.0,
                                 clip(1.5 * bearing, -0.6, 0.6) if abs(ex) >= 0.25 else 0.0])
        return last

    args = type("A", (), {"steps": False, "dry": False, "here": True, "give_here": True})()
    m = OM.OwnMission(args, cfg)

    class SW:
        def remember(self):
            pass

        def release(self):
            return True
    m.R, m.o, m.p, m.body, m.sw = R, o, p, sim, SW()
    t_start, ok = st.time(), False
    try:
        cap("наш баланс: стойка (Unitree выключен)")
        ses.balance()
        wait(2.0)
        # где ладони возьмут коробку
        ctl0 = o.Controller(sim, threaded=False)
        pre = o.arm_pose(ctl0.arm_cmd.copy(), *o.ARMS_FIRST)
        kin = o.Kin(sim.m, sim.qadr)
        for s_ in np.arange(0.0, 1.001, 0.02):
            pr = ctl0.params(s_)
            q = ctl0.q.copy()
            q[o.ARM] = pre
            q[p.WAIST] = [0.0, 0.0, o.ARMS_FIRST_WAIST]
            q, th = kin.balanced(q, pr["knee"], pr["pitch"], o.ARMS_FIRST_COM)
            pl = o.palm(kin, q, th)
            if pl[2] <= o.GRAB_Z:
                m.s_stop, grab_x = s_, pl[0] - 0.01
                break
        print(f"   центр коробки нужен в {grab_x:.2f} м, присед {m.s_stop:.2f}", flush=True)

        cap("наша ходьба: ищу и иду к коробке")
        ses.start_walk(RW.walk_upper(sim.full["q"], RW.WAIST_WALK, RW.WROLL_WALK))
        box = go_to("box", grab_x)
        print("   у коробки:", box, flush=True)
        cap("остановка → наш баланс")
        ses.stop_walk()
        wait(3.0)
        print(f"   коробка теперь: {eyes.look('box')}", flush=True)

        cap("наш присед: взять коробку")
        got = m.grab()
        h = sim.box_pos()[2]
        print(f"   коробка на высоте {h:.2f} м", flush=True)
        if h < 0.3:
            raise RuntimeError("коробку не взял")

        cap("наша ходьба с коробкой: к судье")
        upper = RW.walk_upper(sim.full["q"], RW.WAIST_WALK, RW.WROLL_WALK)
        upper[15:] = sim.full["q"][15:]                    # руки держат коробку как сейчас
        upper[o.ARM] = m.ctl.arm_cmd
        ses.start_walk(upper)
        judge = go_to("drop", 0.75, tol=0.08)
        print("   у судьи:", judge, f"коробка {sim.box_pos()[2]:.2f} м", flush=True)
        cap("остановка → отдать коробку")
        ses.stop_walk()
        wait(2.0)
        m.thumbs(False)
        wait(0.4)
        ctl = ses.body
        q = sim.full["q"].copy()
        print(f"   перед передачей коробка {sim.box_pos()[2]:.2f} м", flush=True)
        # руки развести (наш баланс держит руки по своей цели arm_cmd)
        bal = o.Controller(sim, threaded=False)
        sim.set_step(bal.step)
        open_q = bal.arm_cmd.copy()
        open_q[1] += 0.30
        open_q[8] -= 0.30
        bal.arms_to(open_q, 0.5, wait=False)
        wait(2.0)
        ok = True
    except RuntimeError as e:
        print("\nПРЕРВАНО:", e, flush=True)
        sim.caption = "прервано: " + str(e)
        st.sleep(1.5)
    finally:
        bp = sim.box_pos()
        dist = math.hypot(bp[0] - JUDGE[0], bp[1] - JUDGE[1])
        print(f"\n[физика] коробка ({bp[0]:.2f}, {bp[1]:.2f}), высота {bp[2]:.2f} м, до судьи {dist:.2f} м; "
              f"робот таз {sim.d.qpos[2]:.2f} м; всего {st.time() - t_start:.0f} с (время симуляции)"
              + (" — ОТДАНА СУДЬЕ" if ok and dist < 1.2 else ""), flush=True)
        print("Видео:", video, flush=True)
        sim.close()
        os._exit(0)


if __name__ == "__main__":
    main()
