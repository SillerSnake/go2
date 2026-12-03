"""Лаборатория равновесия: сценарий «руки вперёд → присед до коробки → сжать → встать с коробкой» в пошаговой
симуляции (без ожидания реального времени, одинаковый результат при одинаковых настройках) и параллельный перебор
настроек регулятора равновесия (own_squat.TUNE).

  venv/Scripts/python rescue/balance_lab.py                 один прогон с настройками по умолчанию
  venv/Scripts/python rescue/balance_lab.py --search 60     перебор: 60 случайных наборов настроек, лучшие — в конце
  venv/Scripts/python rescue/balance_lab.py --video         один прогон с видео
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "examples"))


class Fell(Exception):
    pass


def scenario(tune, video=None, box=True, scen=None, verbose=False, view=False):
    import own_squat as o
    import sim_g1
    import g1_podcast as p
    sc = dict(arm=o.ARMS_FIRST, waist=o.ARMS_FIRST_WAIST, com=o.ARMS_FIRST_COM, grab_z=o.GRAB_Z, arm_speed=0.5,
              squat_s=6.0, press=0.30, dx=0.0, dy=0.0, mass=0.5, fr=0.8, delay=0, kick=0.0)
    sc.update(scen or {})
    sim = sim_g1.G1Sim(box_x=5.0, free=True, threaded=False, video=video, view=view, box_mass=sc["mass"], box_friction=sc["fr"])
    ctl = o.Controller(sim, clock=lambda: sim.sim_t, threaded=False, **tune)
    if sc["delay"]:                            # задержка команд на delay шагов по 20 мс (как связь/расчёт на роботе)
        queue, send = [], sim.send_low

        def delayed(q, kp, kd):
            queue.append((q.copy(), kp, kd))
            if len(queue) > sc["delay"]:
                send(*queue.pop(0))
        sim.send_low = delayed
    stats = {"com_max": -1.0, "com_min": 1.0, "phase": "старт"}

    def adv(t):
        for _ in range(max(1, int(round(t / o.DT)))):
            ctl.step()
            sim.advance(o.DT)
            com, _, _ = sim.com_over_feet()
            stats["com_max"] = max(stats["com_max"], float(com[0]))
            stats["com_min"] = min(stats["com_min"], float(com[0]))
            r = sim.full["rpy"]
            if abs(r[0]) > math.radians(25) or abs(r[1]) > math.radians(60):
                raise Fell(stats["phase"])

    def until(cond, tmax):
        t = 0.0
        while not cond() and t < tmax:
            adv(o.DT)
            t += o.DT

    def log(msg):
        if verbose:
            com, ph, _ = sim.com_over_feet()
            print(f"   {sim.sim_t:5.1f} с  {msg:30s} центр масс {com[0] * 100:+.1f} см, таз {ph:.2f} м", flush=True)

    result = {"ok": False, "box_z": None}
    try:
        stats["phase"] = "стойка"
        adv(2.0)
        rest = ctl.arm_cmd.copy()
        pre = o.arm_pose(rest, *sc["arm"])
        # где остановить присед: ладони на высоте захвата
        s_stop = land = None
        for s in np.arange(0.0, 1.001, 0.02):
            pr = ctl.params(s)
            q = ctl.q.copy()
            q[o.ARM] = pre
            q[p.WAIST] = [0.0, 0.0, sc["waist"]]
            q, th = ctl.kin.balanced(q, pr["knee"], pr["pitch"], sc["com"])
            pl = o.palm(ctl.kin, q, th)
            if pl[2] <= sc["grab_z"]:
                s_stop, land = s, pl
                break
        if s_stop is None:
            result["why"] = "ладони не доходят до пола"
            return result
        result["s_stop"], result["land"] = round(float(s_stop), 2), [round(float(v), 3) for v in land]
        if box:
            sim.place_box(sim.anchor[0] + land[0] - 0.01 + sc["dx"], sim.anchor[1] + sc["dy"], 0.151)
        stats["phase"] = "руки вперёд"
        ctl.com_target, ctl.waist_goal = sc["com"], sc["waist"]
        ctl.arm_target, ctl.arm_speed = pre, sc["arm_speed"]
        until(lambda: np.abs(ctl.arm_cmd - ctl.arm_target).max() < 0.005, 10)
        adv(1.0)
        log("руки впереди")
        stats["phase"] = "присед"
        ctl.s_speed, ctl.s_target = 1 / sc["squat_s"], s_stop
        until(lambda: abs(ctl.s - s_stop) < 1e-3, 15)
        adv(1.0)
        log(f"присел до {s_stop:.2f}")
        got = None
        if box:
            stats["phase"] = "сжатие"
            target = ctl.arm_cmd.copy()
            done = {"л": False, "п": False}
            t = 0.0
            while not all(done.values()) and t < 8:
                for name, k, sign in (("л", 0, 1), ("п", 7, -1)):
                    if done[name]:
                        continue
                    r = target[k + 1] * sign - 0.3 * o.DT
                    if r <= 0.35:
                        done[name] = "предел"
                        continue
                    target[k + 1] = r * sign
                    target[k + 4] = -target[k + 1]
                    if abs(sim.full["q"][o.ARM[k + 1]] - ctl.arm_cmd[k + 1]) > 0.08:
                        done[name] = "касание"
                        target[k + 1] = (ctl.arm_cmd[k + 1] * sign - sc["press"]) * sign
                        target[k + 4] = -target[k + 1]
                ctl.arm_target, ctl.arm_speed = target.copy(), 0.6
                adv(o.DT)
                t += o.DT
            adv(0.5)
            got = all(v == "касание" for v in done.values())
            result["palms"] = dict(done)
            hold = target.copy()
            hold[0] -= 0.10
            hold[7] -= 0.10
            ctl.arm_target, ctl.arm_speed = hold, 0.4
            adv(1.0)
            log(f"сжал: {done}")
        stats["phase"] = "подъём"
        ctl.waist_goal = 0.0
        ctl.s_target = 0.0
        until(lambda: ctl.s < 1e-3, 15)
        ctl.com_target = o.COM_TARGET
        adv(2.0)
        log("встал")
        result["ok"] = True
        result["box_z"] = round(float(sim.box_pos()[2]), 3) if box else None
        result["got"] = bool(got) and result["box_z"] is not None and result["box_z"] > 0.4
    except Fell as e:
        result["why"] = f"упал: {e}"
    finally:
        result["com_max"], result["com_min"] = round(stats["com_max"] * 100, 1), round(stats["com_min"] * 100, 1)
        result["t"] = round(sim.sim_t, 1)
        sim.close()
    return result


def score(r):
    """Чем больше — тем лучше: встал с коробкой ≫ встал ≫ упал позже; запас до края стоп."""
    s = 0.0
    if r.get("got"):
        s += 100
    if r.get("ok"):
        s += 50
    s += r["t"]                                                     # упал позже — лучше
    s -= max(0.0, max(r["com_max"], -r["com_min"]) - 5.0) * 2       # запас до края стоп (8,5 см)
    return s


def _job(args):
    tune, scen = args
    try:
        return tune, scen, scenario(tune, scen=scen)
    except Exception as e:                                          # noqa: BLE001
        return tune, scen, {"ok": False, "why": repr(e), "t": 0, "com_max": 99, "com_min": -99}


def search(n, workers, fixed=None):
    import multiprocessing as mp
    rng = np.random.default_rng(int(time.time()))
    jobs = []
    for _ in range(n):
        tune = dict(kp=float(rng.uniform(0.5, 4.0)), kd=float(rng.uniform(0.0, 0.5)), kc=float(rng.uniform(0.0, 4.0)),
                    hip_kp=float(rng.uniform(-1.5, 1.5)), hip_kd=float(rng.uniform(-0.2, 0.2)),
                    trim_gain=float(rng.uniform(0.0, 2.0)), trim_lim=float(rng.uniform(0.0, 0.04)),
                    pitch_rate=float(rng.uniform(0.1, 0.6)), comp=float(rng.choice([0.0, 1.0])))
        scen = dict(com=float(rng.uniform(-0.01, 0.03)), waist=float(rng.uniform(0.0, 0.4)),
                    arm_speed=float(rng.uniform(0.2, 0.6)), squat_s=float(rng.uniform(5.0, 10.0)))
        scen.update(fixed or {})
        jobs.append((tune, scen))
    t0 = time.time()
    out = []
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, (tune, scen, r) in enumerate(pool.imap_unordered(_job, jobs)):
            out.append((score(r), tune, scen, r))
            mark = "С КОРОБКОЙ" if r.get("got") else ("встал" if r.get("ok") else r.get("why", ""))
            print(f"[{i + 1}/{n} {time.time() - t0:4.0f} с] {mark:22s} центр масс {r['com_min']:+.1f}..{r['com_max']:+.1f} см",
                  flush=True)
    out.sort(key=lambda x: -x[0])
    path = os.path.join(os.path.dirname(HERE), "sim_output", "balance_search.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([{"score": s, "tune": t, "scen": c, "result": r} for s, t, c, r in out], f, ensure_ascii=False, indent=1)
    print("\nЛучшие:")
    for s, t, c, r in out[:5]:
        print(f"  {s:6.1f} | {json.dumps(r, ensure_ascii=False)}\n         tune={json.dumps({k: round(v, 3) for k, v in t.items()})}"
              f"\n         scen={json.dumps({k: round(v, 3) for k, v in c.items()})}")
    print("Все результаты:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--view", action="store_true", help="живое окно (в реальном времени)")
    ap.add_argument("--delay", type=int, default=2, help="задержка команд, шагов по 20 мс")
    ap.add_argument("--best", action="store_true", help="прогнать лучший набор из последнего перебора")
    ap.add_argument("--fixed", default="{}", help='условия для всех прогонов перебора, JSON, напр. {"delay": 2}')
    args = ap.parse_args()
    if args.search:
        search(args.search, args.workers, json.loads(args.fixed))
        return
    tune, scen = {}, {}
    if args.best:
        with open(os.path.join(os.path.dirname(HERE), "sim_output", "balance_search.json"), encoding="utf-8") as f:
            b = json.load(f)[0]
        tune, scen = b["tune"], b["scen"]
    video = None
    if args.video:
        import sim_g1
        video = os.path.join(sim_g1.VIDEO_DIR, "balance_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4")
    t0 = time.time()
    scen = dict(scen, delay=args.delay)
    r = scenario(tune, video=video, scen=scen, verbose=True, view=args.view)
    print(json.dumps(r, ensure_ascii=False), f"| счёт {time.time() - t0:.0f} с за {r['t']} с симуляции")


if __name__ == "__main__":
    main()
