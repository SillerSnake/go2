"""Калибровка цвета коробки и одежды судьи по картинке с камеры робота (на ноутбуке, нужен экран).

Запуск: venv/Scripts/python rescue/calibrate.py                    (камера робота через videohub)
        venv/Scripts/python rescue/calibrate.py --camera 0         (веб-камера ноутбука — для пробы)
Щелчок левой кнопкой по коробке  — цвет коробки,
щелчок правой кнопкой по одежде судьи — цвет судьи (необязательно),
D — коробка стоит ровно в 1,0 м перед роботом (по полу до её передней стенки): вычислить угол обзора камеры,
P — то же, вычислить наклон камеры (нужна высота центра коробки: calib_box_center_height_m в config.json),
S — сохранить в rescue/config.json, R — сбросить цвет судьи, Q — выход.
Рамки на картинке показывают, что робот сейчас находит.
"""
import argparse
import json
import math
import os

import cv2
import numpy as np

import vision

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "config.json")


def hsv_range(img, x, y, r=7):
    """Диапазон HSV вокруг точки: оттенок ±10, насыщенность и яркость с запасом. Красный оттенок «заворачивается»."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    patch = hsv[max(0, y - r): y + r, max(0, x - r): x + r].reshape(-1, 3).astype(int)
    h, s, v = np.median(patch, axis=0)
    s_lo, v_lo = max(40, int(s * 0.5)), max(40, int(v * 0.45))
    lo, hi = int(h) - 10, int(h) + 10
    if lo < 0:
        return [[[0, s_lo, v_lo], [hi, 255, 255]], [[180 + lo, s_lo, v_lo], [179, 255, 255]]]
    if hi > 179:
        return [[[lo, s_lo, v_lo], [179, 255, 255]], [[0, s_lo, v_lo], [hi - 180, 255, 255]]]
    return [[[lo, s_lo, v_lo], [hi, 255, 255]]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="videohub", help="videohub, realsense или номер веб-камеры / видеофайл")
    ap.add_argument("--ip", default="192.168.123.222")
    args = ap.parse_args()
    with open(CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    kind = args.camera if args.camera in ("videohub", "realsense") else "opencv"
    source = int(args.camera) if args.camera.isdigit() else args.camera
    cam = vision.open_camera(kind, args.ip, source, cfg["camera_hfov_deg"])
    state = {"img": None}

    def on_mouse(event, x, y, flags, _):
        if state["img"] is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            cfg["box_hsv"] = hsv_range(state["img"], x, y)
            print("Цвет коробки:", cfg["box_hsv"])
        elif event == cv2.EVENT_RBUTTONDOWN:
            cfg["judge_hsv"] = hsv_range(state["img"], x, y)
            print("Цвет судьи:", cfg["judge_hsv"])

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_mouse)
    people = vision.PersonDetector(cfg, os.path.join(HERE, "models", "person.onnx"))
    while True:
        img, depth = cam.read()
        if img is None:
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
            continue
        state["img"] = img
        box = vision.BoxDetector(cfg).detect(img, depth, cam.intr)
        person = people.detect(img, depth, cam.intr)
        view = vision.draw(vision.draw(img.copy(), box, (0, 140, 255), "BOX"), person, (0, 200, 0), "JUDGE")
        mask = vision.BoxDetector(cfg).mask(img)
        small = cv2.resize(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), (img.shape[1] // 4, img.shape[0] // 4))
        view[: small.shape[0], -small.shape[1]:] = small
        cv2.putText(view, "LMB: box color  RMB: judge color  D/P: box at 1 m -> FOV/pitch  S: save  Q: quit",
                    (10, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
        cv2.imshow("calibrate", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            with open(CONFIG, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            print("Сохранено в", CONFIG)
        elif key == ord("r"):
            cfg["judge_hsv"] = []
        elif key in (ord("d"), ord("p")):
            if box is None:
                print("Коробка не найдена в кадре — сначала щёлкните по ней, чтобы задать цвет.")
                continue
            x, y, w, h = box.box
            dist = 1.0 + cfg["box_width_m"] / 2                    # до центра коробки
            if key == ord("d"):
                fx = w * dist / cfg["box_width_m"]
                cfg["camera_hfov_deg"] = round(math.degrees(2 * math.atan(cam.intr.width / 2 / fx)), 1)
                cam.intr = vision.Intrinsics(cam.intr.width, cam.intr.height, cfg["camera_hfov_deg"])
                print("Угол обзора камеры:", cfg["camera_hfov_deg"], "°")
            else:
                drop = cfg["camera_height_m"] - cfg.get("calib_box_center_height_m", 0.15)
                below = math.atan2(y + h / 2 - cam.intr.cy, cam.intr.fy)
                cfg["camera_pitch_deg"] = round(math.degrees(math.atan2(drop, dist) - below), 1)
                print("Наклон камеры вниз:", cfg["camera_pitch_deg"], "°")
        elif key == ord("q"):
            break


if __name__ == "__main__":
    main()
