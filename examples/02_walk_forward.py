"""Пример 2: пройти вперёд и остановиться.
Без ключа --go программа только печатает, что сделала бы (робот не двигается): это «сухой прогон».
Запуск:  venv/Scripts/python examples/02_walk_forward.py            (сухой прогон)
         venv/Scripts/python examples/02_walk_forward.py --go       (робот пойдёт; пульт в руке!)
"""
import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from communicator.cyclonedds.ddsCommunicator import DDSCommunicator  # noqa: E402
from clients.sport_client import SportClient  # noqa: E402


async def main(args):
    robot = SportClient(DDSCommunicator(interface=args.ip))
    steps = int(args.seconds / 0.1)
    print("План: идти вперёд %.2f м/с в течение %.1f с (около %.2f м), потом остановиться." % (
        args.speed, args.seconds, args.speed * args.seconds))
    if not args.go:
        print("Это сухой прогон: робот не двигается. Добавьте --go, чтобы он пошёл.")
        return
    await robot.StandUp()
    await asyncio.sleep(2)
    try:
        for _ in range(steps):
            # Move нужно повторять примерно 10 раз в секунду, одна команда только дёрнет робота
            await robot.Move({"x": args.speed, "y": 0.0, "z": 0.0})
            await asyncio.sleep(0.1)
    finally:
        await robot.StopMove()          # останавливаем всегда, даже если программу прервали
    print("Готово.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.222", help="IP вашего компьютера в сети робота")
    ap.add_argument("--speed", type=float, default=0.2, help="скорость вперёд, м/с (макс. 0.5)")
    ap.add_argument("--seconds", type=float, default=2.0, help="сколько секунд идти (макс. 5)")
    ap.add_argument("--go", action="store_true", help="реально двигать робота")
    a = ap.parse_args()
    a.speed = max(-0.5, min(0.5, a.speed))
    a.seconds = max(0.1, min(5.0, a.seconds))
    asyncio.run(main(a))
