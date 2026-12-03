"""Пример 5: карта высот от лидара робота (сетка 128x128, клетка 6 см). Робот не двигается.
Печатает размер карты и сколько клеток известно. Чтобы сохранить картинку, нужны numpy и opencv
(pip install -r requirements-extras.txt), тогда добавьте --save map.png.
Запуск: venv/Scripts/python examples/05_lidar_heightmap.py [--save map.png]
"""
import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from communicator.cyclonedds.ddsCommunicator import DDSCommunicator  # noqa: E402
from communicator.idl.unitree_go.msg.dds_ import HeightMap_  # noqa: E402


async def main(args):
    done = asyncio.Event()

    async def on_map(h):
        if done.is_set():
            return
        data = list(h.data)
        known = [v for v in data if abs(v) < 1e8]      # 1e9 означает «клетка неизвестна»
        print("карта %dx%d, клетка %.2f м, система координат %s" % (h.width, h.height, h.resolution, h.frame_id))
        print("известных клеток: %d из %d; высоты от %.2f до %.2f м" % (
            len(known), len(data), min(known) if known else 0, max(known) if known else 0))
        if args.save:
            import cv2
            import numpy as np
            a = np.array(data, dtype=np.float32).reshape(h.height, h.width)
            valid = np.abs(a) < 1e8
            img = np.zeros(a.shape, np.uint8)
            if valid.any():
                lo, hi = np.percentile(a[valid], 2), np.percentile(a[valid], 98)
                img[valid] = np.clip((a[valid] - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
            colour = cv2.applyColorMap(img, cv2.COLORMAP_JET)
            colour[~valid] = (30, 30, 30)
            cv2.imwrite(args.save, cv2.resize(colour, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
            print("сохранено:", args.save)
        done.set()

    DDSCommunicator(interface=args.ip).subscribe("rt/utlidar/height_map_array", HeightMap_, on_map)
    try:
        await asyncio.wait_for(done.wait(), timeout=10)
    except asyncio.TimeoutError:
        print("Карта не пришла за 10 секунд. Проверьте, что лидар робота включён.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.222")
    ap.add_argument("--save", help="сохранить карту картинкой (нужны numpy и opencv)")
    asyncio.run(main(ap.parse_args()))
