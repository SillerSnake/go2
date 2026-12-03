"""Проверка одного встроенного жеста Unitree на роботе — под вашим контролем, перед интервью.
Робот должен стоять в обычном режиме, вокруг 1 м свободно, пульт в руке.

Запуск: venv/Scripts/python tools/g1_gesture_test.py
Дальше вводите название жеста (привет, сердце, ура, ...) и Enter; пустая строка — выход. Ctrl+C — сразу отпустить руки.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples"))
import g1_podcast as p  # noqa: E402
from unitree_sdk2py.g1.arm.g1_arm_action_client import G1ArmActionClient  # noqa: E402

IP = sys.argv[1] if len(sys.argv) > 1 else "192.168.123.222"


def main():
    print("Робот стоит, вокруг 1 м свободно, пульт в руке?")
    input("Enter — продолжить, Ctrl+C — выйти... ")
    p.init_dds(IP)
    client = G1ArmActionClient()
    client.SetTimeout(5.0)
    client.Init()
    print("Режим робота:", p.robot_mode())
    print("Жесты:", ", ".join(p.BUILTIN_ACTIONS))
    try:
        while True:
            tag = input("\nЖест (пусто — выход): ").strip().lower()
            if not tag:
                break
            if tag not in p.BUILTIN_ACTIONS:
                print("Нет такого жеста.")
                continue
            action, hold = p.BUILTIN_ACTIONS[tag]
            code = client.ExecuteAction(action)
            print("Робот ответил:", "ок" if code == 0 else f"код {code} — {p.ARM_ACTION_ERRORS.get(code, 'жест не выполнен')}")
            if code == 0 and hold:
                time.sleep(p.BUILTIN_HOLD)
                client.ExecuteAction(p.RELEASE_ARM)
                print("Руки отпущены.")
    except KeyboardInterrupt:
        pass
    finally:
        client.ExecuteAction(p.RELEASE_ARM)
        print("\nРуки отпущены, выход.")


if __name__ == "__main__":
    main()
