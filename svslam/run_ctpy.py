"""Run the CT-ICP python binding (cticp_py) on a window of KITTI-layout scans, like the baseline run_window.cpp.
usage: run_ctpy.py CONFIG SEQ_DIR FIRST N MODE(kitti|generic) VCORR(<deg>|none) OUT_DIR HOOK(none|native)
HOOK native = plane hook that returns the official planes (checks the hook path reproduces the official run)."""
import sys, os, time
import numpy as np
import cticp_py

cfg, seq, first, n, mode, vc, out, hook = sys.argv[1:9]
first, n = int(first), int(n)
os.makedirs(out, exist_ok=True)
vdeg = -1.0 if vc == "none" else float(vc)
odo = cticp_py.Odometry(cfg)
calls = [0]
if hook == "native":
    def f(P, k, nq, nn, nw):
        calls[0] += 1
        return nq, nn, nw
    cticp_py.set_hook(f)
fl, fb, ft = open(f"{out}/lidar_poses.txt", "w"), open(f"{out}/lidar_poses_begin.txt", "w"), open(f"{out}/times.txt", "w")
for k in range(first, first + n):
    scan = np.fromfile(f"{seq}/velodyne/{k:06d}.bin", np.float32).reshape(-1, 4)
    t0 = time.perf_counter()
    r = odo.register(scan, mode == "kitti", vdeg)
    dt = time.perf_counter() - t0
    assert r["success"], (k, r)
    for fh, M in ((fl, r["end"]), (fb, r["begin"])):
        fh.write(f"{k} " + " ".join(repr(float(v)) for v in M[:3].reshape(-1)) + "\n")
    ft.write(f"{dt}\n")
cticp_py.clear_hook()
print(f"{out}: {n} scans, hook={hook} calls={calls[0]}")
