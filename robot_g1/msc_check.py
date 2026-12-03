import os, sys
sys.path.insert(0, os.path.expanduser("~/g1/examples"))
import g1_podcast as p
p.init_dds("192.168.123.164")
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
m = MotionSwitcherClient(); m.SetTimeout(5.0); m.Init()
print("CheckMode:", m.CheckMode())
os._exit(0)
