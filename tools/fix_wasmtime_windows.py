"""Только если при работе с WebRTC появляется ошибка «Bad Image» / не загружается wasmtime.

Причина: в пакете unitree_webrtc_connect декодер лидара подтягивает библиотеку wasmtime сразу при импорте,
а некоторые политики Windows (Application Control) её блокируют. Этот скрипт делает импорт «ленивым»:
wasmtime загружается только если действительно нужен декодер libvoxel. Запускать один раз после установки:

    venv/Scripts/python tools/fix_wasmtime_windows.py

Скрипт безопасно запускать повторно.
"""
import importlib.util
import pathlib
import sys

LINE = "from .lidar_decoder_libvoxel import LidarDecoder as LibVoxelDecoder"


def main():
    spec = importlib.util.find_spec("unitree_webrtc_connect")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("Пакет unitree_webrtc_connect не установлен (pip install -r requirements-webrtc.txt).")
    target = pathlib.Path(list(spec.submodule_search_locations)[0]) / "lidar" / "lidar_decoder_unified.py"
    text = target.read_text(encoding="utf-8")
    lines = text.split("\n")
    if LINE not in lines:
        print("Нечего менять: импорт уже ленивый или у пакета другая версия:", target)
        return
    out = []
    for line in lines:
        if line == LINE:
            continue                                         # убираем импорт верхнего уровня
        out.append(line)
        if line.strip() == 'if decoder_type == "libvoxel":':
            out.append("            " + LINE)               # и подтягиваем его только когда нужен
    text = "\n".join(out)
    if "self.decoder = LibVoxelDecoder()" not in text:
        sys.exit("Структура файла неожиданная, ничего не меняю: " + str(target))
    target.write_text(text, encoding="utf-8")
    print("Исправлено:", target)


if __name__ == "__main__":
    main()
