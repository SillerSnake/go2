import os, sys, time
sys.path.insert(0, os.path.expanduser("~/g1/examples"))
import g1_podcast as p
p.init_dds("192.168.123.164")
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
m = MotionSwitcherClient(); m.SetTimeout(5.0); m.Init()
for i in range(10):
    code, data = m.CheckMode()
    name = (data or {}).get("name")
    print("CheckMode:", code, name, flush=True)
    if name == "ai":
        break
    print("SelectMode('ai'):", m.SelectMode("ai"), flush=True)
    time.sleep(2)
loco = LocoClient(); loco.SetTimeout(3.0); loco.Init()
for i in range(20):
    try:
        code, f = loco.GetFsmId()
        if code == 0:
            print("служба ходьбы отвечает, режим", f); break
    except Exception as e:
        pass
    time.sleep(1)
os._exit(0)
