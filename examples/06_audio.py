"""Пример 6: звуки в памяти робота: показать список и проиграть один.
Запуск: venv/Scripts/python examples/06_audio.py                 (список)
        venv/Scripts/python examples/06_audio.py --play ИМЯ      (проиграть)
Через DDS надёжно играют короткие звуки (до секунды); длинные иногда обрываются.
"""
import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from communicator.cyclonedds.ddsCommunicator import DDSCommunicator  # noqa: E402

TOPIC = "rt/api/audiohub/request"


async def main(args):
    comm = DDSCommunicator(interface=args.ip)
    reply = await comm.publishReq(TOPIC, {"api_id": 1001, "parameter": {}}, timeout=5)      # 1001: список
    if reply is None:
        print("Робот не ответил. Подождите минуту после включения и повторите.")
        return
    items = {e["CUSTOM_NAME"]: e["UNIQUE_ID"] for e in json.loads(reply.data)["audio_list"]}
    print("Звуки на роботе:", ", ".join(sorted(items)) or "(пусто)")
    if args.play:
        if args.play not in items:
            print("Нет звука с именем", args.play)
            return
        await comm.publishReq(TOPIC, {"api_id": 1002, "parameter": {"unique_id": items[args.play]}, "noreply": True})
        print("Проигрываю", args.play)
        await asyncio.sleep(3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.222")
    ap.add_argument("--play", help="имя звука из списка")
    asyncio.run(main(ap.parse_args()))
