# [svslam] smoke test of cticp_py on synthetic scans (no dataset needed). Run inside flowgs:latest with the repo at /cticp/src:
#   docker run --rm -u $(id -u):$(id -g) -v $PWD:/cticp/src:ro --entrypoint python flowgs:latest /cticp/src/svslam/smoke_test.py
import ctypes, sys, numpy as np
root = "/cticp"
L = f"{root}/src/cmake-build-Release/external/install/Release"
for p in ("/opt/conda/lib/libopenblas.so.0", f"{L}/glog/lib/libglog.so.0", f"{L}/Ceres/lib/libceres.so.2"):
    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
sys.path.insert(0, f"{root}/src/cmake-build-Release/src")
import cticp_py as ct
print("module:", ct.__file__)
print("api:", sorted(n for n in dir(ct) if not n.startswith("_")))
rng = np.random.default_rng(0)
# synthetic world: ground, two side walls, cross walls every 15 m (with gaps), pillars
W = []
W.append(np.c_[rng.uniform(-20, 120, 200000), rng.uniform(-10, 10, 200000), np.full(200000, -1.7)])
for y in (-10, 10):
    W.append(np.c_[rng.uniform(-20, 120, 100000), np.full(100000, y), rng.uniform(-1.7, 4, 100000)])
for x in range(5, 120, 15):
    y = rng.uniform(-10, 10, 20000); y = y[np.abs(y) > 3]
    W.append(np.c_[np.full(len(y), x), y, rng.uniform(-1.7, 4, len(y))])
W = np.concatenate(W)
def scan(k):
    pos = np.array([0.8 * k, 0.05 * k, 0.0]); yaw = 0.01 * k
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    d = np.linalg.norm(W - pos, axis=1); P = W[(d > 3) & (d < 60)]
    P = P[rng.choice(len(P), min(len(P), 60000), replace=False)]
    loc = (P - pos) @ R
    return np.c_[loc, np.zeros(len(loc))].astype(np.float32), pos, R
cfg = "/cticp/src/robust_driving_config.yaml"
NF = 15
def run(tag, setup=None):
    o = ct.Odometry(cfg); ct.clear_hook()
    if setup: setup()
    out = []
    for k in range(NF):
        s, pos, R = scan(k) if k not in cache else cache[k]
        cache[k] = (s, pos, R)
        r = o.register(s, False, -1.0)
        assert r["success"], (tag, k, r)
        out.append(r["end"])
    E = out[-1]; _, pos, R = cache[NF - 1]
    print(f"{tag:10s} end t = {np.round(E[:3,3],4)}  gt = {np.round(pos,4)}  |dt| = {np.linalg.norm(E[:3,3]-pos):.4f}  res={r['residuals']} kp={r['keypoints']}")
    return o, np.array(out)
cache = {}
o0, A = run("ceres")
calls = [0]
def hk(P, k, nq, nn, nw):
    calls[0] += 1; return nq, nn, nw
o1, B = run("hook-nat", lambda: ct.set_hook(hk))
print("hook calls", calls[0], " max|ceres - hook_native| =", np.abs(A - B).max())
ct.clear_hook()
ct.set_solver(1); _, C = run("GN"); print("max|ceres - GN| =", np.abs(A - C).max())
ct.set_solver(2); ct.gn_check(); _, D = run("check"); print("gn_check", ct.gn_check()); ct.set_solver(0)
print("prof", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ct.prof().items()})
q, n, w = o0.native(o0.local_map()[:100], 20); print("native:", q.shape, n.shape, w.shape, "w>0:", int((w > 0).sum()))
print("map_size", ct.map_size(o0), "local_map", o0.local_map().shape)
ct.set_map_update(False); o2, E = run("no-map"); print("map_size(no-map)", ct.map_size(o2)); ct.set_map_update(True)
# cell hook table: one cell, identity frame
ct.set_cell_frame(np.eye(4), np.zeros(3, np.float32), 0.5)
ct.cells_lock()
ct.set_cells(0, np.array([0], np.int64), np.array([10.0]), np.array([[0.1, 0.1, 0.1]], np.float32), np.array([[0, 0, 1]], np.float32), np.array([0.9]))
ct.cells_unlock()
print("cell_query", ct.cell_query(np.array([[0.2, 0.2, 0.2], [5.0, 5.0, 5.0]])), ct.cell_stats())
print("SMOKE OK")
