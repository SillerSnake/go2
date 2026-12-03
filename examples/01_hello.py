"""Пример 1: робот машет лапой. Самая первая проверка, что команды доходят.
Запуск: venv/Scripts/python examples/01_hello.py   (робот должен стоять на ровном полу)
"""
import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from communicator.cyclonedds.ddsCommunicator import DDSCommunicator  # noqa: E402
from clients.sport_client import SportClient  # noqa: E402


async def main(ip):
    robot = SportClient(DDSCommunicator(interface=ip))
    print("Отправляю команду Hello. Если робот помахал лапой, всё работает.")
    # Ответ на команду часто не приходит, хотя робот её выполнил, поэтому ack не ждём.
    await robot.Hello()
    await asyncio.sleep(4)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.222", help="IP вашего компьютера в сети робота")
    asyncio.run(main(ap.parse_args().ip))
