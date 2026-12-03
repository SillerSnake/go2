"""Зрение для задания с коробкой: камеры, поиск коробки по цвету и форме, поиск человека (судьи).
Совместимо с Python 3.8 (Jetson робота).

Камеры (все дают read() -> (кадр BGR, глубина в метрах или None)):
  VideohubCamera  — камера G1 через службу videohub (DDS), работает и с ноутбука, и на роботе; без глубины
  RealSenseCamera — камера RealSense на голове G1 (на Jetson, нужен pyrealsense2); с глубиной — точнее всего
  OpenCVCamera    — веб-камера или видеофайл, для отладки на ноутбуке
"""
import math
import time

import cv2
import numpy as np


# ---------------- Камеры ----------------

class Intrinsics:
    """Параметры камеры: фокус в пикселях и центр кадра. Если неизвестны — из угла обзора по горизонтали."""

    def __init__(self, width, height, hfov_deg=69.0, fx=None, fy=None, cx=None, cy=None):
        self.width, self.height = width, height
        self.fx = fx or (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        self.fy = fy or self.fx
        self.cx = width / 2 if cx is None else cx
        self.cy = height / 2 if cy is None else cy


PROCESS_WIDTH = 640           # кадры уменьшаются до этой ширины: камера G1 даёт 1920x1080, это медленно


def _shrink(img):
    if img is not None and img.shape[1] > PROCESS_WIDTH:
        img = cv2.resize(img, (PROCESS_WIDTH, img.shape[0] * PROCESS_WIDTH // img.shape[1]), interpolation=cv2.INTER_AREA)
    return img


class VideohubCamera:
    def __init__(self, local_ip, hfov_deg=69.0):
        import sys
        import os
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples"))
        import g1_podcast as p
        from unitree_sdk2py.go2.video.video_client import VideoClient
        p.init_dds(local_ip)
        self.client = VideoClient()
        self.client.SetTimeout(2.0)
        self.client.Init()
        self.hfov, self.intr = hfov_deg, None

    def read(self):
        code, data = self.client.GetImageSample()
        if code != 0 or not data:
            return None, None
        img = _shrink(cv2.imdecode(np.frombuffer(bytes(data), np.uint8), cv2.IMREAD_COLOR))
        if img is not None and self.intr is None:
            self.intr = Intrinsics(img.shape[1], img.shape[0], self.hfov)
        return img, None


class RealSenseCamera:
    def __init__(self, width=640, height=480, fps=30):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = self.pipe.start(cfg)
        self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intr = Intrinsics(i.width, i.height, fx=i.fx, fy=i.fy, cx=i.ppx, cy=i.ppy)

    def read(self):
        frames = self.align.process(self.pipe.wait_for_frames(1000))
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color:
            return None, None
        d = np.asanyarray(depth.get_data()).astype(np.float32) * self.scale if depth else None
        return np.asanyarray(color.get_data()), d


class OpenCVCamera:
    def __init__(self, source=0, hfov_deg=69.0):
        self.cap = cv2.VideoCapture(source)
        self.hfov, self.intr = hfov_deg, None

    def read(self):
        ok, img = self.cap.read()
        if not ok:
            return None, None
        img = _shrink(img)
        if self.intr is None:
            self.intr = Intrinsics(img.shape[1], img.shape[0], self.hfov)
        return img, None


def open_camera(kind, local_ip="192.168.123.222", source=0, hfov_deg=69.0):
    if kind == "realsense":
        return RealSenseCamera()
    if kind == "videohub":
        return VideohubCamera(local_ip, hfov_deg)
    return OpenCVCamera(source, hfov_deg)


# ---------------- Что нашли ----------------

class Detection:
    """Найденный предмет: направление (рад, плюс — левее), расстояние (м), высота центра над полом (м), рамка."""

    def __init__(self, bearing, distance, height, box, score):
        self.bearing, self.distance, self.height, self.box, self.score = bearing, distance, height, box, score

    def __repr__(self):
        return (f"<{math.degrees(self.bearing):+.1f}°, {self.distance:.2f} м, "
                f"высота {self.height:.2f} м>" if self.height is not None else
                f"<{math.degrees(self.bearing):+.1f}°, {self.distance:.2f} м>")


def _depth_in(depth, box):
    """Медиана глубины в центральной части рамки (без краёв и нулей)."""
    if depth is None:
        return None
    x, y, w, h = box
    roi = depth[y + h // 4: y + 3 * h // 4, x + w // 4: x + 3 * w // 4]
    roi = roi[(roi > 0.1) & (roi < 8.0)]
    return float(np.median(roi)) if roi.size > 20 else None


def _locate(intr, box, distance, cam_height, cam_pitch):
    """Направление и высота центра рамки над полом по расстоянию и наклону камеры."""
    x, y, w, h = box
    u, v = x + w / 2, y + h / 2
    bearing = -math.atan2(u - intr.cx, intr.fx)                 # левее центра кадра — положительный угол
    down = cam_pitch + math.atan2(v - intr.cy, intr.fy)          # угол вниз от горизонта до центра предмета
    height = cam_height - distance * math.tan(down) if cam_height is not None else None
    return bearing, height


# ---------------- Коробка ----------------

class BoxDetector:
    """Коробка по цвету (диапазоны HSV, задаются калибровкой) и форме (почти прямоугольный контур).
    Расстояние — по глубине (RealSense) или по известной ширине коробки."""

    def __init__(self, cfg):
        self.ranges = [(np.array(lo, np.uint8), np.array(hi, np.uint8)) for lo, hi in cfg["box_hsv"]]
        self.width_m = cfg["box_width_m"]
        self.min_area = cfg.get("box_min_area_px", 400)
        self.cam_height, self.cam_pitch = cfg["camera_height_m"], math.radians(cfg["camera_pitch_deg"])

    def mask(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.ranges:
            m |= cv2.inRange(hsv, lo, hi)
        k = np.ones((5, 5), np.uint8)
        return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

    def detect(self, img, depth, intr):
        cnts, _ = cv2.findContours(self.mask(img), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            fill = area / max(rw * rh, 1)                        # насколько контур похож на прямоугольник
            aspect = max(rw, rh) / max(min(rw, rh), 1)
            if fill < 0.65 or aspect > 4:
                continue
            score = area * fill
            if best is None or score > best[0]:
                best = (score, cv2.boundingRect(c))
        if best is None:
            return None
        box = best[1]
        dist = _depth_in(depth, box) or intr.fx * self.width_m / max(box[2], 1)
        bearing, height = _locate(intr, box, dist, self.cam_height, self.cam_pitch)
        return Detection(bearing, dist, height, box, best[0])


# ---------------- Человек (судья) ----------------

class PersonDetector:
    """Человек: если в rescue/models есть person.onnx (YOLOv8n, класс 0 — человек) — нейросеть, иначе встроенный
    в OpenCV детектор людей HOG. Если задан цвет одежды судьи (judge_hsv) — среди людей выбирается судья по цвету.
    Расстояние — по глубине или по росту человека (person_height_m)."""

    def __init__(self, cfg, model_path=None):
        self.person_h = cfg.get("person_height_m", 1.7)
        self.judge = [(np.array(lo, np.uint8), np.array(hi, np.uint8)) for lo, hi in cfg.get("judge_hsv", [])]
        self.cam_height, self.cam_pitch = cfg["camera_height_m"], math.radians(cfg["camera_pitch_deg"])
        self.net = None
        if model_path:
            try:
                self.net = cv2.dnn.readNetFromONNX(model_path)
            except cv2.error:
                self.net = None
        self.hog = None
        if self.net is None and hasattr(cv2, "HOGDescriptor"):        # в OpenCV 5 HOG убрали; на Jetson (OpenCV 4) есть
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        if self.net is None and self.hog is None and not self.judge:
            print("Внимание: нет детектора людей (ни person.onnx, ни HOG) и не задан цвет судьи — судью не найти. "
                  "Задайте цвет одежды судьи в calibrate.py (правый щелчок).")

    def _people(self, img):
        if self.net is not None:
            blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (320, 320), swapRB=True, crop=False)
            self.net.setInput(blob)
            out = self.net.forward()[0].T                         # YOLOv8: (N, 84) — cx, cy, w, h, 80 классов
            sx, sy = img.shape[1] / 320, img.shape[0] / 320
            boxes, scores = [], []
            for row in out:
                s = float(row[4])                                 # класс 0 — человек
                if s > 0.45:
                    cx, cy, w, h = row[:4]
                    boxes.append([int((cx - w / 2) * sx), int((cy - h / 2) * sy), int(w * sx), int(h * sy)])
                    scores.append(s)
            keep = cv2.dnn.NMSBoxes(boxes, scores, 0.45, 0.5)
            return [(boxes[i], scores[i]) for i in np.array(keep).flatten()] if len(boxes) else []
        if self.hog is not None:
            small = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
            rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
            return [([2 * x, 2 * y, 2 * w, 2 * h], float(s)) for (x, y, w, h), s in zip(rects, np.ravel(weights))]
        return self._by_color(img)

    def _by_color(self, img):
        """Запасной вариант: судья — самое большое вытянутое вверх пятно цвета его одежды."""
        if not self.judge:
            return []
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.judge:
            m |= cv2.inRange(hsv, lo, hi)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w * h > 1500:
                # по одежде видно туловище (~0,6 роста) — достраиваем рамку до роста человека для оценки расстояния
                out.append(([x, y, w, int(h / 0.6)], 0.5))
        return out

    def _judge_score(self, img, box):
        if not self.judge:
            return 1.0
        x, y, w, h = box
        roi = cv2.cvtColor(img[max(0, y): y + h, max(0, x): x + w], cv2.COLOR_BGR2HSV)
        if roi.size == 0:
            return 0.0
        m = np.zeros(roi.shape[:2], np.uint8)
        for lo, hi in self.judge:
            m |= cv2.inRange(roi, lo, hi)
        return float(m.mean()) / 255.0

    def detect(self, img, depth, intr):
        best = None
        for box, s in self._people(img):
            js = self._judge_score(img, box)
            if self.judge and js < 0.08:
                continue
            score = s * (1 + 3 * js) * box[3]                    # ближе (выше в кадре) и по цвету — лучше
            if best is None or score > best[0]:
                best = (score, box)
        if best is None:
            return None
        box = best[1]
        dist = _depth_in(depth, box) or intr.fy * self.person_h / max(box[3], 1)
        bearing, _ = _locate(intr, box, dist, None, self.cam_pitch)
        return Detection(bearing, dist, None, box, best[0])


def draw(img, det, color, label):
    if det is not None:
        x, y, w, h = det.box
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, f"{label} {det.distance:.2f}m {math.degrees(det.bearing):+.0f}deg", (x, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img


class FrameGrabber:
    """Камера в отдельном потоке: всегда свежий кадр, управление не ждёт камеру."""

    def __init__(self, camera):
        import threading
        self.camera, self.frame, self.depth, self.stamp = camera, None, None, 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            try:
                img, depth = self.camera.read()
            except Exception:
                img, depth = None, None
            if img is not None:
                self.frame, self.depth, self.stamp = img, depth, time.time()
            else:
                time.sleep(0.02)

    def latest(self, max_age=0.5):
        return (self.frame, self.depth) if time.time() - self.stamp < max_age else (None, None)
