"""Per zero-command gait cycle on hardware: swing lift and the "double step" pop of the other foot
(FK foot height L minus R, cm), plus body roll at phase 0.05/0.25/0.55/0.75. Left swing = phase 0-0.5.
Rpop = lowest L-above-R in phase 0.22-0.45 (right foot up after the left landed), Lpop = highest in
0.72-0.95. Run from experiments/qmini-leg. usage: hw_pop_cycles.py CSV"""
import sys, numpy as np
src = open("eval/hw_foot_tilt.py").read().split("b = np.minimum")[0]
G = {"__name__": "x"}; exec(src, G)
ph, m, roll, H = G["ph"], G["m"], G["roll"], G["H"]
d = 100 * (H['left'] - H['right'])
# cycle boundaries: phase wraps
starts = [i for i in range(1, len(ph)) if ph[i] < ph[i-1] - 0.5]
print(" cyc   t    Llift  Rpop(0.22-0.45)  Rlift  Lpop(0.72-0.95) | roll@0.05 roll@0.25 roll@0.55 roll@0.75")
t = np.array([float(r['t_wall']) for r in G["rows"]])
for a, b in zip(starts[:-1], starts[1:]):
    if not m[a+1:b].all(): continue
    p = ph[a:b]; dd = d[a:b]; rr = roll[a:b]
    w = lambda lo, hi: (p >= lo) & (p < hi)
    rv = lambda x: rr[w(x - .025, x + .025)].mean()
    print(f"{a:5d} {t[a]:5.1f}  {dd[w(0,.2)].max():+5.1f}  {dd[w(.22,.45)].min():+5.1f}          {dd[w(.5,.7)].min():+5.1f}  {dd[w(.72,.95)].max():+5.1f}          | {rv(.05):+5.1f} {rv(.25):+5.1f} {rv(.55):+5.1f} {rv(.75):+5.1f}")
