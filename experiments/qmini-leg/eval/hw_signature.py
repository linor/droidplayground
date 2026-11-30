"""Hardware signature with sim_lat_probe.py's definitions, per command group present in the run (zero,
turnL/turnR, fwd, back): roll rms/mean, phase roll at 0.10 / 0.60, per-cycle lift L/R, asym share,
corr(lean, L-R), measured yaw rate. usage: hw_signature.py CSV..."""
import csv, sys, numpy as np
files = sys.argv[1:]; sys.argv = [sys.argv[0]]
exec(open(__file__.replace('hw_signature.py', 'real_gait.py')).read().split("def analyse")[0])
for f in files:
    rows = load(f); t = np.array([float(r['t_wall']) for r in rows]); ph = np.array([float(r['motion_time']) for r in rows])
    cmd = np.array([[float(r['obs_command_' + a]) for a in ('vx', 'vy', 'wz')] for r in rows]); g = np.array([[float(r['obs_imu_gravity_' + a]) for a in 'xyz'] for r in rows])
    roll = np.degrees(np.arcsin(np.clip(g[:, 0], -1, 1))); up = -g / np.linalg.norm(g, axis=1, keepdims=True); wz = np.degrees([float(r['obs_imu_ang_vel_z']) for r in rows])
    H = {leg: np.array([min(float(p @ up[i]) for p in foot_pts(leg, {j: float(r[f'actual_deg_{leg}_{JN[j]}']) for j in JN})) for i, r in enumerate(rows)]) for leg in ('left', 'right')}
    d = (H['left'] - H['right']) * 100
    groups = {"zero": np.abs(cmd).max(1) < 0.02, "turnL": cmd[:, 2] > 0.25, "turnR": cmd[:, 2] < -0.25, "fwd": cmd[:, 0] > 0.15, "back": cmd[:, 0] < -0.15}
    cyc = np.cumsum(np.concatenate([[0], (np.diff(ph) < -0.5) | (np.abs(np.diff(t)) > 0.5)]))
    b = np.minimum((ph * 20).astype(int), 19)
    for name, sel in groups.items():
        if sel.sum() < 150: continue
        C = []
        for c in np.unique(cyc):
            m = cyc == c
            if m.sum() < 60 or sel[m].mean() < 0.99: continue
            C.append((roll[m].mean(), d[m].max(), (-d[m]).max()))
        if len(C) < 3: continue
        C = np.array(C); L, R = C[:, 1], C[:, 2]
        p10 = roll[sel & (b == 2)].mean(); p60 = roll[sel & (b == 12)].mean()
        print(f"[HW ] {f[13:28]} {name:5s} {sel.sum()*0.02:4.0f}s: roll rms {roll[sel].std():.1f} mean {roll[sel].mean():+.2f} | roll@0.10 {p10:+.1f} @0.60 {p60:+.1f} | lift L {np.median(L):.1f} R {np.median(R):.1f} asym {((L < 0.6*R) | (R < 0.6*L)).mean():.0%} corr {np.corrcoef(C[:,0], L-R)[0,1]:+.2f} | yaw rate {wz[sel].mean():+.1f} deg/s ({len(C)} cycles)")
