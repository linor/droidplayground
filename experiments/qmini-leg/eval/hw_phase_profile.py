"""Phase-binned (20 bins) mean on hardware for zero-command cycles: each foot's FK height above the other
(actual, cm), knee target/actual (deg), and the fraction of steps where a knee target was rate-clamped
(|target step| >= 9.99). usage: hw_phase_profile.py CSV [kind]"""
import sys, numpy as np
f = sys.argv[1]; want = sys.argv[2] if len(sys.argv) > 2 else "zero"
sys.argv = [sys.argv[0]]
exec(open(__file__.replace('hw_phase_profile.py', 'real_gait.py')).read().split("def analyse")[0])
rows = load(f)
ph = np.array([float(r['motion_time']) for r in rows]); cmd = np.array([[float(r['obs_command_' + a]) for a in ('vx', 'vy', 'wz')] for r in rows])
g = np.array([[float(r['obs_imu_gravity_' + a]) for a in 'xyz'] for r in rows]); up = -g / np.linalg.norm(g, axis=1, keepdims=True)
roll = np.degrees(np.arcsin(np.clip(g[:, 0], -1, 1)))
H = {leg: np.array([min(float(p @ up[i]) for p in foot_pts(leg, {j: float(r[f'actual_deg_{leg}_{JN[j]}']) for j in JN})) for i, r in enumerate(rows)]) for leg in ('left', 'right')}
kt = {s: np.array([float(r[f'target_deg_{s}_knee']) for r in rows]) for s in ('left', 'right')}
ka = {s: np.array([float(r[f'actual_deg_{s}_knee']) for r in rows]) for s in ('left', 'right')}
m = np.abs(cmd).max(1) < 0.02 if want == "zero" else (cmd[:, 0] < -0.1 if want == "back" else cmd[:, 0] > 0.1)
m[1:] &= np.abs(np.diff(ph)) < 0.5
clampL = np.zeros(len(ph), bool); clampR = np.zeros(len(ph), bool)
clampL[1:] = np.abs(np.diff(kt['left'])) >= 9.99; clampR[1:] = np.abs(np.diff(kt['right'])) >= 9.99
b = np.minimum((ph * 20).astype(int), 19)
print(f"{f} [{want}] {m.sum()} rows\nphase  L-above-R  R-above-L   Lknee tgt/act   Rknee tgt/act  clampL clampR  roll")
for k in range(20):
    mm = m & (b == k)
    if not mm.any(): continue
    print(f" {k/20:.2f}   {100*(H['left'][mm]-H['right'][mm]).mean():+5.1f}      {100*(H['right'][mm]-H['left'][mm]).mean():+5.1f}     {kt['left'][mm].mean():+6.1f}/{ka['left'][mm].mean():+6.1f}  {kt['right'][mm].mean():+6.1f}/{ka['right'][mm].mean():+6.1f}   {clampL[mm].mean():.2f}   {clampR[mm].mean():.2f}  {roll[mm].mean():+5.1f}")
