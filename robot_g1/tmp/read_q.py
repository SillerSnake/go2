import os, sys, time
sys.path.insert(0, os.path.expanduser("~/g1/rescue")); sys.path.insert(0, os.path.expanduser("~/g1/examples"))
import numpy as np
from real_low import RealLowBody
b = RealLowBody("192.168.123.164", dry=True)
b.wait_state()
time.sleep(0.5)
qs = []
for _ in range(20):
    qs.append(b.full["q"].copy()); time.sleep(0.02)
q = np.median(np.array(qs), axis=0)
print("Q=" + ",".join("%.4f" % v for v in q))
print("RPY=" + ",".join("%.4f" % v for v in b.full["rpy"]))
os._exit(0)
