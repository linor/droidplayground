"""Phase-binned world sideways tilt of each foot sole (deg; + = the foot's +X/left edge up) and foot height
above the other (cm) on hardware at zero command. Run from experiments/qmini-leg. usage: hw_foot_tilt.py CSV"""
import sys, os, math, numpy as np
G = {"__file__": os.path.abspath("eval/real_gait.py"), "__name__": "x"}
exec(open("eval/real_gait.py").read().split("def analyse")[0], G)
FK, rod, JN, load, foot_pts = G["FK"], G["rod"], G["JN"], G["load"], G["foot_pts"]
def foot_R(leg, ang):
    R = np.eye(3)
    for st in FK['legs'][leg]['chain']:
        R = R @ rod(st['axis'], st['sign'] * math.radians(ang[st['joint']]))
    return R
rows = load(sys.argv[1])
ph = np.array([float(r['motion_time']) for r in rows]); cmd = np.array([[float(r['obs_command_' + a]) for a in ('vx', 'vy', 'wz')] for r in rows])
g = np.array([[float(r['obs_imu_gravity_' + a]) for a in 'xyz'] for r in rows]); up = -g / np.linalg.norm(g, axis=1, keepdims=True)
roll = np.degrees(np.arcsin(np.clip(g[:, 0], -1, 1)))
m = np.abs(cmd).max(1) < 0.02; m[1:] &= np.abs(np.diff(ph)) < 0.5
T = {}; H = {}
for leg in ('left', 'right'):
    tl, hh = [], []
    for i, r in enumerate(rows):
        ang = {j: float(r[f'actual_deg_{leg}_{JN[j]}']) for j in JN}
        ex = foot_R(leg, ang) @ np.array([1.0, 0, 0])
        tl.append(math.degrees(math.asin(np.clip(ex @ up[i], -1, 1))))
        hh.append(min(float(p @ up[i]) for p in foot_pts(leg, ang)))
    T[leg] = np.array(tl); H[leg] = np.array(hh)
b = np.minimum((ph * 20).astype(int), 19)
print(sys.argv[1], m.sum(), "rows | foot sideways tilt in world (deg) and foot above other (cm)")
print("phase  roll  | Ltilt  Rtilt | L-above-R")
for k in range(20):
    mm = m & (b == k)
    print(f" {k/20:.2f} {roll[mm].mean():+5.1f} | {T['left'][mm].mean():+5.1f} {T['right'][mm].mean():+5.1f} | {100*(H['left'][mm]-H['right'][mm]).mean():+5.1f}")
