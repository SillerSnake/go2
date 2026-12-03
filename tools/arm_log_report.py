"""Отчёт по журналу рук (sim_output/logs/*.csv): насколько точно руки следуют командам, ровно ли идут команды,
нет ли дрожи, держится ли корпус. Печатает цифры и вердикт по каждому пункту.

Запуск: python tools/arm_log_report.py sim_output/logs/stage1_standing_....csv
"""
import csv
import sys

import numpy as np

ARM = list(range(15, 29))
NAMES = {15: "Л плечо вперёд", 16: "Л плечо вбок", 17: "Л плечо поворот", 18: "Л локоть", 19: "Л запястье roll",
         20: "Л запястье pitch", 21: "Л запястье yaw", 22: "П плечо вперёд", 23: "П плечо вбок", 24: "П плечо поворот",
         25: "П локоть", 26: "П запястье roll", 27: "П запястье pitch", 28: "П запястье yaw"}


def report(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if len(rows) < 10:
        print("Журнал слишком короткий.")
        return
    t = np.array([float(r["t"]) for r in rows])
    w = np.array([float(r["weight"]) for r in rows])
    cmd = np.array([[float(r[f"cmd{j}"]) for j in ARM] for r in rows])
    q = np.array([[float(r[f"q{j}"]) for j in ARM] for r in rows])
    dq = np.array([[float(r[f"dq{j}"]) for j in ARM] for r in rows])
    waist = np.array([[float(r[f"waist{j}"]) for j in (12, 13, 14)] for r in rows])
    roll = np.degrees([float(r["roll"]) for r in rows])
    pitch = np.degrees([float(r["pitch"]) for r in rows])
    temp = max(float(r["temp_max"]) for r in rows)
    ok = lambda c: "норма" if c else "ПРОБЛЕМА"

    gaps = np.diff(t) * 1000
    print("\n—— Отчёт по журналу ——")
    print(f"Длительность {t[-1]:.1f} с, команд {len(t)}, под нашим управлением (вес>0,9) {(w > 0.9).mean() * 100:.0f}%")
    print(f"Ритм команд: медиана {np.median(gaps):.0f} мс (нужно 20), 95% до {np.percentile(gaps, 95):.0f} мс, "
          f"самая длинная пауза {gaps.max():.0f} мс — {ok(gaps.max() < 100)}")
    full = w > 0.9
    if full.any():
        err = np.abs(q - cmd)[full]
        worst = int(err.max(axis=0).argmax())
        print(f"Точность (рука vs команда): средняя ошибка {err.mean():.3f} рад, худший сустав {NAMES[ARM[worst]]} "
              f"{err[:, worst].max():.3f} рад — {ok(err.max() < 0.15)}")
        sag = (q - cmd)[full].mean(axis=0)
        big = [f"{NAMES[ARM[i]]} {sag[i]:+.2f}" for i in np.argsort(-np.abs(sag))[:3] if abs(sag[i]) > 0.03]
        if big:
            print("   постоянное отклонение (провисание под весом руки?):", ", ".join(big))
    strong = np.abs(dq) > 0.3
    flips = ((np.sign(dq[1:]) != np.sign(dq[:-1])) & strong[1:] & strong[:-1]).sum(axis=0)
    per_s = flips / max(t[-1], 1e-6)
    worst = int(per_s.argmax())
    print(f"Дрожь: до {per_s.max():.1f} рывков туда-обратно в секунду ({NAMES[ARM[worst]]}) — {ok(per_s.max() < 2)}")
    print(f"Скорость суставов: до {np.abs(dq).max():.2f} рад/с")
    print(f"Талия: уход {np.degrees(np.abs(waist - waist[0]).max()):.2f}° — {ok(np.degrees(np.abs(waist - waist[0]).max()) < 3)}")
    print(f"Корпус: roll {roll.min():+.1f}…{roll.max():+.1f}°, pitch {pitch.min():+.1f}…{pitch.max():+.1f}° — "
          f"{ok(max(np.ptp(roll), np.ptp(pitch)) < 3)}")
    print(f"Температура моторов рук до {temp:.0f} °C — {ok(temp < 65)}")


if __name__ == "__main__":
    report(sys.argv[1])
