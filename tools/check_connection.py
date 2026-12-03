"""Проверка по шагам: окружение -> сеть -> связь по DDS -> состояние робота.
Запуск: check_connection.bat  (или: venv/Scripts/python tools/check_connection.py --ip 192.168.123.222)
"""
import argparse
import asyncio
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROBOT_IP = "192.168.123.161"
JETSON_IP = "192.168.123.18"


def ok(msg):
    print("  [ OK ]", msg)


def bad(msg, hint):
    print("  [FAIL]", msg)
    print("         ->", hint)
    sys.exit(1)


def ping(ip):
    flag = "-n" if sys.platform == "win32" else "-c"
    r = subprocess.run(["ping", flag, "2", ip], capture_output=True)
    return r.returncode == 0


async def check_dds(ip):
    from communicator.cyclonedds.ddsCommunicator import DDSCommunicator
    from clients.motion_switcher_client import MotionSwitcher
    from clients.sport_client import SportState

    comm = DDSCommunicator(interface=ip)
    mode = await MotionSwitcher(comm).getSportMode()
    got = []

    async def on_state(s):
        got.append(s)

    SportState(comm).add_callback(on_state)
    await asyncio.sleep(2)
    return mode, (got[-1] if got else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.123.222", help="IP вашего компьютера в сети робота")
    ap.add_argument("--install-only", action="store_true", help="проверить только установку библиотек")
    args = ap.parse_args()

    print("\n1) Библиотеки")
    try:
        import communicator  # noqa: F401  (подключает встроенную библиотеку DDS)
        import cyclonedds.domain  # noqa: F401
    except Exception as e:  # noqa: BLE001
        bad("не загрузилась библиотека cyclonedds: %r" % (e,),
            "запустите setup_windows.bat ещё раз; если не помогло, установите Microsoft Visual C++ Redistributable 2015-2022 (x64)")
    ok("cyclonedds загружается")
    if args.install_only:
        return

    print("\n2) Сеть")
    if not ping(ROBOT_IP):
        bad("робот %s не отвечает на ping" % ROBOT_IP,
            "проверьте кабель, что робот включён, и что у компьютера задан IP %s (см. README, шаг 3)" % args.ip)
    ok("робот %s отвечает" % ROBOT_IP)
    if ping(JETSON_IP):
        ok("бортовой компьютер %s отвечает" % JETSON_IP)

    print("\n3) Связь по DDS")
    try:
        mode, state = asyncio.run(check_dds(args.ip))
    except Exception as e:  # noqa: BLE001
        bad("DDS не запустился: %r" % (e,),
            "в --ip должен быть IP вашего компьютера цифрами (по умолчанию %s)" % args.ip)
    if mode:
        ok("режим движения робота: %s" % mode.get("name"))
    else:
        bad("робот не ответил на запрос режима", "подождите минуту после включения робота и повторите")
    if state is None:
        bad("состояние робота не приходит", "проверьте, что --ip совпадает с адресом вашего компьютера")
    ok("состояние приходит: высота тела %.2f м, наклон (крен/тангаж) %.2f / %.2f рад" % (
        state.body_height, state.imu_state.rpy[0], state.imu_state.rpy[1]))
    print("\nВсё работает. Можно запускать примеры из папки examples.\n")


if __name__ == "__main__":
    main()
