"""Проверка перед интервью: всё ли готово, чтобы G1 слушал, думал, говорил и жестикулировал.
Ничего не двигает и не произносит — только читает.

Запуск: venv/Scripts/python tools/g1_preflight.py      (или двойной щелчок по g1_preflight.bat)
"""
import os
import socket
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples"))
import g1_podcast as p  # noqa: E402

IP = sys.argv[1] if len(sys.argv) > 1 else "192.168.123.222"
results = []


def check(name, ok, hint=""):
    results.append(ok)
    print(f"  [{' OK ' if ok else 'НЕТ '}] {name}" + ("" if ok or not hint else f"\n         -> {hint}"))
    return ok


def ping(host):
    flag = "-n" if sys.platform == "win32" else "-c"
    return subprocess.run(["ping", flag, "1", "-w", "1000", host], capture_output=True).returncode == 0


def local_ips():
    try:
        return socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        return []


def mic_seconds(seconds=3.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("", p.MIC_PORT))
    s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, socket.inet_aton(p.MIC_GROUP) + socket.inet_aton(IP))
    s.settimeout(0.5)
    got, end = 0, time.time() + seconds
    while time.time() < end:
        try:
            got += len(s.recvfrom(65536)[0])
        except socket.timeout:
            pass
    s.close()
    return got / (2 * p.RATE)


def main():
    threading.Timer(90, lambda: (print("\nПроверка зависла — прервана."), os._exit(2))).start()
    print("\n1) Сеть")
    ips = local_ips()
    check(f"у компьютера адрес {IP}", IP in ips,
          f"сейчас адреса: {', '.join(ips) or 'нет'}. Если среди них 192.168.0.x / 192.168.1.x — кабель воткнут "
          "в роутер, а не в робота, и адрес сбросился. ncpa.cpl -> Ethernet -> IPv4: 192.168.123.222, "
          "маска 255.255.255.0, шлюз пустой")
    robot_ok = check("робот отвечает (192.168.123.161)", ping("192.168.123.161"),
                     "робот включён и встал? кабель до щелчка? при сомнении — другой кабель")
    check("компьютер робота отвечает (192.168.123.164)", ping("192.168.123.164"))

    print("\n2) Нейросеть Claude")
    key = p.api_key()
    if check("ключ ANTHROPIC_API_KEY задан", bool(key), 'setx ANTHROPIC_API_KEY "ключ" (ключ с platform.claude.com)'):
        import anthropic
        try:
            anthropic.Anthropic(api_key=key).models.retrieve(p.MODEL)
            check(f"ключ работает, модель {p.MODEL} доступна", True)
        except anthropic.AuthenticationError:
            check("ключ работает", False, "сервер не принял ключ — создайте новый и задайте через setx")
        except anthropic.APIConnectionError:
            check("есть интернет до api.anthropic.com", False, "подключите Wi-Fi с интернетом")
        except anthropic.APIStatusError as e:
            check("ключ работает", False, f"ошибка {e.status_code}: {e.message}")
    check("файл с фактами о себе (examples/g1_persona.txt)", os.path.exists(p.PERSONA_FILE))

    print("\n3) Голос и распознавание (на этом компьютере)")
    check("голос Piper скачан", os.path.exists(os.path.join(p.PIPER_DIR, p.DEFAULT_PIPER + ".onnx")),
          "запустите подкаст один раз с интернетом — голос скачается сам")

    if not robot_ok:
        print("\nРобот не в сети — остальное проверить нельзя.")
        return summary()

    print("\n4) Микрофон робота")
    sec = mic_seconds()
    check(f"звук с микрофона идёт ({sec:.1f} с звука за 3 с)", sec > 2.0,
          "в приложении Unitree включите голосового помощника (Wake-up Conversation Mode); "
          "или запускайте подкаст с --mic local (микрофон ноутбука)")

    print("\n5) Динамик, руки, кисти (только чтение)")
    speaker = p.RobotSpeaker(IP, None)
    code, data = speaker.client.GetVolume()
    check(f"динамик отвечает (громкость {data.get('volume') if data else '?'})", code == 0)
    body = p.RobotBody(IP)
    time.sleep(1.5)
    arm = body.arm_state()
    if check("положение рук приходит (rt/lowstate)", arm is not None, "жесты не включатся; перезапустите робота"):
        el = arm[[p.LEFT_ARM[3], p.RIGHT_ARM[3]]]
        print(f"         локти сейчас: левый {el[0]:.2f}, правый {el[1]:.2f} рад")
    for side, name in (("left", "левая"), ("right", "правая")):
        check(f"кисть Dex3 {name} отвечает", body.hand_state(side) is not None, "жесты пойдут без пальцев")
    return summary()


def summary():
    bad = results.count(False)
    print("\n" + ("ВСЁ ГОТОВО." if bad == 0 else f"Есть замечания: {bad}. См. подсказки выше."))
    sys.stdout.flush()
    os._exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
