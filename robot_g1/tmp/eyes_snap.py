import cv2, os, sys, time, json
sys.path.insert(0, os.path.expanduser("~/g1/rescue")); sys.path.insert(0, os.path.expanduser("~/g1/examples"))
import numpy as np, vision
cfg = json.load(open(os.path.expanduser("~/g1/rescue/config.json"), encoding="utf-8"))
cam = vision.open_camera("videohub", "192.168.123.164", 0, cfg["camera_hfov_deg"])
img = None
for _ in range(30):
    img, _ = cam.read()
    if img is not None: break
    time.sleep(0.1)
det = vision.BoxDetector(cfg)
m = det.mask(img)
d = det.detect(img, None, cam.intr)
print("shape", img.shape, "detect", d, "mask px", int((m > 0).sum()))
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
out = np.hstack([img, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)])
if d is not None:
    x, y, w, h = d.box; cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 2)
cv2.imwrite(os.path.expanduser("~/g1/tmp/eyes.jpg"), out)
os._exit(0)
