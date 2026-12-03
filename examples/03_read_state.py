"""Пример 3: читать состояние робота (положение, курс, наклон). Робот не двигается.
Подвигайте робота пультом и смотрите, как меняются числа.
Запуск: venv/Scripts/python examples/03_read_state.py [--seconds 15]
"""
import argparse
import asyncio
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from communicator.cyclonedds.ddsCommunicator import DDSCommunicator  # noqa: E402
from clients.sport_client import SportState  # noqa: E402


async def main(args):
    last = [0.0]

    async def on_state(s):
        now = asyncio.get_running_loop().time()
        if now - last[0] < 0.5:           # печатаем 2 раза в секунду
            return
        last[0] = now
        print("x=%6.2f y=%6.2f м | курс %6.1f° | крен %5.1f° наклон %5.1f° | высота тела %.2f м" % (
            s.position[0], s.position[1], math.degrees(s.imu_state.rpy[2]),
            math.degrees(s.imu_state.rpy[0]), math.degrees(s.imu_state.rpy[1]), s.body_height))

    SportState(DDSCommunicator(interface=args.ip)).add_callback(on_state)
    await asyncio.sleep(args.seconds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.222")
    ap.add_argument("--seconds", type=float, default=15.0)
    asyncio.run(main(ap.parse_args()))
