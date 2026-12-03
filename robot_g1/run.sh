#!/bin/bash
# Запуск программ G1 на роботе: ~/g1/run.sh rescue/squat_probe.py   (все параметры передаются дальше)
export CYCLONEDDS_HOME=$HOME/cyclonedds_ws/install/cyclonedds
export LD_LIBRARY_PATH=$CYCLONEDDS_HOME/lib:$LD_LIBRARY_PATH
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
script=$1
shift
exec python3 "$script" --ip 192.168.123.164 "$@"
