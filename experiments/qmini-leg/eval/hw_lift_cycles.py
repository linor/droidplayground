"""Per gait cycle (phase wrap) FK foot lift on hardware, grouped by command type; each foot's peak
height above the other foot (min of heel/toe, gravity-up from the IMU). usage: hw_lift_cycles.py CSV..."""
import sys, numpy as np
sys.argv, files = [sys.argv[0]], sys.argv[1:]
exec(open(__file__.replace('hw_lift_cycles.py', 'real_gait.py')).read().split("def analyse")[0])
def kind(c):
    vx, vy, wz = c
    if max(abs(vx), abs(vy), abs(wz)) < 0.02: return "zero"
    if abs(wz) > 0.1: return "turn"
    if abs(vx) >= abs(vy): return "fwd" if vx > 0 else "back"
    return "strafeL" if vy > 0 else "strafeR"
for f in files:
    rows = load(f)
    t = np.array([float(r['t_wall']) for r in rows]); ph = np.array([float(r['motion_time']) for r in rows])
    cmd = np.array([[float(r['obs_command_' + a]) for a in ('vx', 'vy', 'wz')] for r in rows])
    g = np.array([[float(r['obs_imu_gravity_' + a]) for a in 'xyz'] for r in rows]); up = -g / np.linalg.norm(g, axis=1, keepdims=True)
    H = {}
    for leg in ('left', 'right'):
        H[leg] = np.array([min(float(p @ up[i]) for p in foot_pts(leg, {j: float(r[f'actual_deg_{leg}_{JN[j]}']) for j in JN})) for i, r in enumerate(rows)])
    cyc = np.cumsum(np.concatenate([[0], (np.diff(ph) < -0.5) | (np.abs(np.diff(t)) > 0.5)]))
    res = {}
    for c in np.unique(cyc):
        m = cyc == c
        if m.sum() < 60: continue
        k = kind(np.median(cmd[m], 0))
        L = (H['left'][m] - H['right'][m]).max() * 100; R = (H['right'][m] - H['left'][m]).max() * 100
        res.setdefault(k, []).append((t[m][0] - t[0], L, R))
    print(f"== {f}")
    for k, v in res.items():
        a = np.array(v)
        print(f"  {k:8s} cycles {len(a):3d}  lift L {np.median(a[:,1]):4.1f} (p10..p90 {np.percentile(a[:,1],10):4.1f}..{np.percentile(a[:,1],90):4.1f})  R {np.median(a[:,2]):4.1f} ({np.percentile(a[:,2],10):4.1f}..{np.percentile(a[:,2],90):4.1f})")
    z = np.array(res.get("zero", []))
    if len(z): print("  zero-cmd cycles over time (t, L, R):", " ".join(f"{x:.0f}:{l:.1f}/{r:.1f}" for x, l, r in z[::3]))
