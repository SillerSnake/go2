"""Пример 7: робот ложится на живот (StandDown) или встаёт обратно (--up).
Запуск: venv/Scripts/python examples/07_lie_down.py        лечь
        venv/Scripts/python examples/07_lie_down.py --up   встать
"""
import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from communicator.cyclonedds.ddsCommunicator import DDSCommunicator  # noqa: E402
from clients.sport_client import SportClient  # noqa: E402
from communicator.idl.unitree_api.msg.dds_ import Request_, Response_  # noqa: E402
from cyclonedds.pub import DataWriter  # noqa: E402
from cyclonedds.sub import DataReader  # noqa: E402


def warm_up(comm, topic):
    """Заранее создаём канал запроса и ответа и даём DDS время найти робота.
    Без этого первая команда уходит раньше, чем робот нас «увидел», и теряется."""
    response_topic = topic.replace("/request", "/response")
    comm.readers[response_topic] = DataReader(comm.participant, comm._create_topic(response_topic, Response_))
    comm.writers[topic] = DataWriter(comm.participant, comm._create_topic(topic, Request_))


async def main(ip, up):
    comm = DDSCommunicator(interface=ip)
    robot = SportClient(comm)
    warm_up(comm, robot.sport_topic)
    await asyncio.sleep(2)
    if up:
        print("Отправляю RecoveryStand: робот встаёт.")
        ok = await robot.RecoveryStand(ack=True)
    else:
        print("Отправляю StandDown: робот ложится на живот.")
        ok = await robot.StandDown(ack=True)
    # Робот иногда выполняет команду, но не присылает ответ, так что «нет ответа» не всегда ошибка.
    print("Робот подтвердил команду." if ok else "Подтверждения нет (посмотрите на робота).")
    await asyncio.sleep(3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.222", help="IP вашего компьютера в сети робота")
    ap.add_argument("--up", action="store_true", help="встать обратно вместо того, чтобы лечь")
    args = ap.parse_args()
    asyncio.run(main(args.ip, args.up))
