import os, sys, time
sys.path.insert(0, os.path.expanduser("~/g1/examples"))
import g1_podcast as p
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
p.init_dds("192.168.123.164")
loco = LocoClient(); loco.SetTimeout(3.0); loco.Init()
print("сейчас", loco.GetFsmId())
if loco.GetFsmId()[1] == 4:
    loco.Start(); time.sleep(4)
    if loco.GetFsmId()[1] not in (801, 802):
        loco.SetFsmId(801); time.sleep(3)
time.sleep(1); print("итог", loco.GetFsmId())
os._exit(0)
