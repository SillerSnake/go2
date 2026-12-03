import os, sys, time
sys.path.insert(0, os.path.expanduser("~/g1/examples"))
import g1_podcast as p
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
p.init_dds("192.168.123.164")
loco = LocoClient(); loco.SetTimeout(3.0); loco.Init()
print("сейчас", loco.GetFsmId())
if loco.GetFsmId()[1] not in (1, 4):
    loco.Damp(); time.sleep(1.5); print("Damp", loco.GetFsmId())
loco.SetFsmId(4)
for i in range(8):
    time.sleep(0.5)
    f = loco.GetFsmId()
    if f[1] == 4: break
time.sleep(1.0); print("итог", loco.GetFsmId())
os._exit(0)
