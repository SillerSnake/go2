"""Пример 4: узнать, какие кнопки нажаты на пульте. Робот не двигается.
Нажимайте кнопки пульта: в окне печатается каждое нажатие.
Запуск: venv/Scripts/python examples/04_remote_buttons.py [--seconds 30]
"""
import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from communicator.cyclonedds.ddsCommunicator import DDSCommunicator  # noqa: E402
from communicator.idl.unitree_go.msg.dds_ import WirelessController_  # noqa: E402

BUTTONS = {0x0100: "A", 0x0200: "B", 0x0400: "X", 0x0800: "Y", 0x1000: "UP"}


async def main(args):
    previous = [0]

    async def on_pad(msg):
        keys = int(msg.keys)
        if keys != previous[0]:                       # печатаем только при изменении
            previous[0] = keys
            pressed = [name for mask, name in BUTTONS.items() if keys & mask]
            if pressed:
                print("нажато:", "+".join(pressed))

    DDSCommunicator(interface=args.ip).subscribe("rt/wirelesscontroller", WirelessController_, on_pad)
    print("Слушаю пульт %.0f секунд. Нажимайте кнопки (A, B, X, Y, вверх)..." % args.seconds)
    await asyncio.sleep(args.seconds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.222")
    ap.add_argument("--seconds", type=float, default=30.0)
    asyncio.run(main(ap.parse_args()))
