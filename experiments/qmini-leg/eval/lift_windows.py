import sys, numpy as np
sys.path.insert(0, sys.argv[0].rsplit('/', 1)[0]); import real_gait as rg
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    D = rg.analyse(sys.argv[1], 'x')
t, mt, roll = D['t'], D['mt'], D['roll']
L, R = D['out']['actual']['left'], D['out']['actual']['right']
rows = D['rows']
hl = np.array([float(r['actual_deg_left_hip_roll']) for r in rows]); hr = np.array([float(r['actual_deg_right_hip_roll']) for r in rows])
la = np.array([float(r['actual_deg_left_ankle']) for r in rows]); ra = np.array([float(r['actual_deg_right_ankle']) for r in rows])
cyc = np.cumsum(np.concatenate([[0], (np.diff(mt) < -1.0) | (np.abs(np.diff(t)) > 0.5)]))
win = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
print(f"{sys.argv[1]}: per {win:.0f} s window -- median per-cycle peak lift L/R (cm), roll mean & p5..p95, hip roll mean L/R, ankle mean L/R")
for a in np.arange(5, t[-1], win):
    pkL, pkR = [], []
    for c in np.unique(cyc[(t >= a) & (t < a + win)]):
        m = (cyc == c) & (t >= a) & (t < a + win)
        if m.sum() < 80: continue
        pkL.append((L[m] - R[m]).max() * 100); pkR.append((R[m] - L[m]).max() * 100)
    m = (t >= a) & (t < a + win)
    if not pkL: continue
    print(f"  t {a:5.0f}-{a + win:3.0f}  lift L {np.median(pkL):4.1f} R {np.median(pkR):4.1f} | roll {roll[m].mean():+5.1f} ({np.percentile(roll[m], 5):+5.1f}..{np.percentile(roll[m], 95):+5.1f}) | hip roll L {hl[m].mean():+5.2f} R {hr[m].mean():+5.2f} | ankle L {la[m].mean():+5.1f} R {ra[m].mean():+5.1f}")
