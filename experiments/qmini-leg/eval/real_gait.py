"""Real-robot gait summary from a robot_deploy control_loop CSV: FK foot clearance (actual and
commanded), body roll/pitch, per segment (a new segment starts when motion_time resets).
usage: real_gait.py CSV [label] [--t0 s] [--t1 s]"""
import csv, json, math, sys
import numpy as np
FK = json.load(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'fk_geometry.json')))
JN = {'yaw': 'hip_yaw', 'roll': 'hip_roll', 'pitch': 'hip_pitch', 'knee': 'knee', 'ankle': 'ankle'}

def rod(axis, a):
    k = np.asarray(axis, float); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K

def foot_pts(leg, ang_deg):
    R = np.eye(3); p = np.zeros(3)
    for st in FK['legs'][leg]['chain']:
        piv = np.asarray(st['pivot']); Rk = rod(st['axis'], st['sign'] * math.radians(ang_deg[st['joint']]))
        p = p + R @ (piv - Rk @ piv); R = R @ Rk
    return [p + R @ np.asarray(FK['legs'][leg][k]) for k in ('heel', 'toe')]

def load(path):
    rows = list(csv.DictReader(open(path)))
    rows = [r for r in rows if r['t_wall'] not in ('', None) and r.get('actual_deg_left_knee', '') != '']
    return rows

def analyse(path, label, t0=None, t1=None):
    rows = load(path)
    t = np.array([float(r['t_wall']) for r in rows]); mt = np.array([float(r['motion_time']) for r in rows])
    g = np.array([[float(r['obs_imu_gravity_' + a]) for a in 'xyz'] for r in rows])
    up = -g / np.linalg.norm(g, axis=1, keepdims=True)
    roll = np.degrees(np.arcsin(np.clip(g[:, 0], -1, 1))); pitch = np.degrees(np.arcsin(np.clip(g[:, 1], -1, 1)))
    out = {}
    for kind in ('actual', 'target'):
        H = {}
        for leg in ('left', 'right'):
            hs = []
            for i, r in enumerate(rows):
                ang = {j: float(r[f'{kind}_deg_{leg}_{JN[j]}']) for j in JN}
                pts = foot_pts(leg, ang)
                u = up[i] if kind == 'actual' else np.array([0, 0, 1.0])
                hs.append(min(float(pt @ u) for pt in pts))
            H[leg] = np.array(hs)
        out[kind] = H
    seg = np.concatenate([[0], np.cumsum(np.diff(mt) < -1.0) * 0 + np.cumsum(np.abs(np.diff(t)) > 0.5)])
    m = np.ones(len(t), bool)
    if t0 is not None: m &= t >= t0
    if t1 is not None: m &= t <= t1
    print(f"== {label}: {path.split('/')[-1]}  rows {len(t)}, t {t[0]:.1f}..{t[-1]:.1f} s, analysed {m.sum()} rows")
    print(f"   body roll p5..p95 {np.percentile(roll[m], 5):+5.1f}..{np.percentile(roll[m], 95):+5.1f}, mean|roll| {np.abs(roll[m]).mean():4.1f} | pitch mean {pitch[m].mean():+5.1f} p5..p95 {np.percentile(pitch[m], 5):+5.1f}..{np.percentile(pitch[m], 95):+5.1f}")
    for kind in ('actual', 'target'):
        L, Rr = out[kind]['left'], out[kind]['right']
        clrL = (L - Rr) * 100; clrR = (Rr - L) * 100   # how far this foot is above the other one, cm
        # per-cycle peaks: cycle index from motion_time wraps
        cyc = np.cumsum(np.concatenate([[0], (np.diff(mt) < -1.0) | (np.abs(np.diff(t)) > 0.5)]))
        pk = {s: [] for s in ('left', 'right')}
        for c in np.unique(cyc[m]):
            mm = m & (cyc == c)
            if mm.sum() < 80: continue
            pk['left'].append(clrL[mm].max()); pk['right'].append(clrR[mm].max())
        print(f"   {kind:6s} FK foot lift (cm above the other foot, per-cycle peak): left {np.median(pk['left']):4.1f} (p10..p90 {np.percentile(pk['left'], 10):.1f}..{np.percentile(pk['left'], 90):.1f}), "
              f"right {np.median(pk['right']):4.1f} (p10..p90 {np.percentile(pk['right'], 10):.1f}..{np.percentile(pk['right'], 90):.1f}), cycles {len(pk['left'])}")
    return dict(t=t, mt=mt, roll=roll, pitch=pitch, out=out, rows=rows)

if __name__ == '__main__':
    a = sys.argv[1:]
    t0 = float(a[a.index('--t0') + 1]) if '--t0' in a else None
    t1 = float(a[a.index('--t1') + 1]) if '--t1' in a else None
    analyse(a[0], a[1] if len(a) > 1 and not a[1].startswith('--') else '', t0, t1)
