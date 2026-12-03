"""Глаза робота в браузере: камера головы G1 (служба videohub) → страница http://<IP робота>:8080
Запускается на Jetson робота. Оранжевая коробка обводится рамкой (тот же детектор, что в задании, rescue/vision.py).
Ничем не двигает — только смотрит.

Запуск:  ssh g1-wifi "cd ~/g1 && python3 tools/g1_eyes.py"      потом открыть http://192.168.8.89:8080
"""
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "rescue"))
sys.path.insert(0, os.path.join(ROOT, "examples"))
import json  # noqa: E402

import cv2  # noqa: E402

import vision  # noqa: E402

PORT = int(os.environ.get("EYES_PORT", "8080"))
latest = {"jpg": None, "n": 0}


def grab(local_ip):
    with open(os.path.join(ROOT, "rescue", "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cam = vision.VideohubCamera(local_ip, cfg["camera_hfov_deg"])
    det = vision.BoxDetector(cfg)
    fails = 0
    while True:
        try:
            img, _ = cam.read()
        except Exception as e:
            img = None
            print("камера:", e, flush=True)
        if img is None:
            fails += 1
            if fails % 50 == 1:
                print("камера не даёт кадров...", flush=True)
            time.sleep(0.1)
            continue
        fails = 0
        try:
            box = det.detect(img, None, cam.intr)
            vision.draw(img, box, (0, 140, 255), "BOX")
        except Exception:
            pass
        cv2.putText(img, time.strftime("%H:%M:%S"), (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            latest["jpg"], latest["n"] = jpg.tobytes(), latest["n"] + 1


PAGE = b"""<!doctype html><html><head><meta charset="utf-8"><title>G1 eyes</title>
<style>body{margin:0;background:#111;color:#ddd;font-family:sans-serif}img{width:100%;max-width:1280px;display:block;margin:auto}
p{text-align:center;margin:6px}</style></head><body><p>G1 head camera (live)</p><img src="/stream"></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            last = -1
            try:
                while True:
                    if latest["n"] == last or latest["jpg"] is None:
                        time.sleep(0.02)
                        continue
                    last, jpg = latest["n"], latest["jpg"]
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(PAGE)


def main():
    ip = sys.argv[sys.argv.index("--ip") + 1] if "--ip" in sys.argv else "192.168.123.164"
    threading.Thread(target=grab, args=(ip,), daemon=True).start()
    print(f"Глаза робота: http://<IP робота>:{PORT}  (Ctrl+C — выход)", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
