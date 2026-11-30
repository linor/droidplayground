"""Hardware zero-command cycles: per cycle the mean body roll (+ = left) vs the lift difference L - R
(FK, gravity-up), and the same against the previous cycle's roll. usage: hw_lift_vs_lean.py CSV..."""
import sys, numpy as np
files = sys.argv[1:]; sys.argv = [sys.argv[0]]
exec(open(__file__.replace('hw_lift_vs_lean.py', 'real_gait.py')).read().split("def analyse")[0])
for f in files:
    rows = load(f)
    t = np.array([float(r['t_wall']) for r in rows]); ph = np.array([float(r['motion_time']) for r in rows])
    cmd = np.array([[float(r['obs_command_' + a]) for a in ('vx', 'vy', 'wz')] for r in rows])
    g = np.array([[float(r['obs_imu_gravity_' + a]) for a in 'xyz'] for r in rows]); up = -g / np.linalg.norm(g, axis=1, keepdims=True)
    roll = np.degrees(np.arcsin(np.clip(g[:, 0], -1, 1)))
    H = {leg: np.array([min(float(p @ up[i]) for p in foot_pts(leg, {j: float(r[f'actual_deg_{leg}_{JN[j]}']) for j in JN})) for i, r in enumerate(rows)]) for leg in ('left', 'right')}
    rres = {s: np.array([float(r[f'target_deg_{s}_hip_roll']) for r in rows]) for s in ('left', 'right')}
    cyc = np.cumsum(np.concatenate([[0], (np.diff(ph) < -0.5) | (np.abs(np.diff(t)) > 0.5)]))
    out = []
    for c in np.unique(cyc):
        m = cyc == c
        if m.sum() < 60 or np.abs(cmd[m]).max() > 0.02: continue
        L = (H['left'][m] - H['right'][m]).max() * 100; R = (H['right'][m] - H['left'][m]).max() * 100
        out.append((t[m][0] - t[0], roll[m].mean(), L, R))
    a = np.array(out)
    d = a[:, 2] - a[:, 3]
    print(f"== {f}: {len(a)} zero cycles; mean roll {a[:,1].mean():+.2f}; corr(roll, L-R lift) {np.corrcoef(a[:,1], d)[0,1]:+.2f}")
    for lo, hi in ((-9, -1.5), (-1.5, -0.75), (-0.75, 0), (0, 9)):
        m = (a[:, 1] >= lo) & (a[:, 1] < hi)
        if m.any(): print(f"   roll {lo:+.2f}..{hi:+.2f}: {m.sum():3d} cycles, lift L {np.median(a[m,2]):.1f} R {np.median(a[m,3]):.1f}")
