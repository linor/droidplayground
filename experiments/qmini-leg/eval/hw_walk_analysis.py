"""Hardware walking run analysis: per command segment (command held), IMU pitch/roll stats,
yaw rate vs command, mean residual (action*scale), tracking error, worst target steps."""
import sys, numpy as np, csv
SCALE = 0.25
def load(p):
    r = list(csv.reader(open(p))); h = r[0]; d = np.array([[float(x) if x not in ("", "nan") else np.nan for x in row] for row in r[1:] if len(row) == len(h)])
    return {k: d[:, i] for i, k in enumerate(h)}
J = ["left_hip_yaw","right_hip_yaw","left_hip_roll","right_hip_roll","left_hip_pitch","right_hip_pitch","left_knee","right_knee","left_ankle","right_ankle"]
for p in sys.argv[1:]:
    d = load(p); t = d["t_wall"] - d["t_wall"][0]; n = len(t)
    gx, gy, gz = d["obs_imu_gravity_x"], d["obs_imu_gravity_y"], d["obs_imu_gravity_z"]
    roll = np.degrees(np.arcsin(np.clip(gx, -1, 1))); pitch = np.degrees(np.arcsin(np.clip(gy, -1, 1)))   # base +X left, +Y rear: pitch + = backward
    wz = d["obs_imu_ang_vel_z"]
    cmd = np.stack([d["obs_command_vx"], d["obs_command_vy"], d["obs_command_wz"]], 1)
    def label(c):
        vx, vy, w = c
        parts = []
        if abs(vx) > 0.02: parts.append(f"vx{vx:+.2f}")
        if abs(vy) > 0.01: parts.append(f"vy{vy:+.2f}")
        if abs(w) > 0.03: parts.append(f"wz{w:+.2f}")
        return " ".join(parts) or "zero"
    # segments where the command is (nearly) constant for >= 3 s; drop the first 1.5 s (ramp / settling)
    segs = []; i = 0
    while i < n:
        j = i
        while j + 1 < n and np.abs(cmd[j + 1] - cmd[i]).max() < 0.01: j += 1
        if t[j] - t[i] >= 3.0: segs.append((i, j))
        i = j + 1
    print(f"\n=== {p.split('/')[-1]}  ({t[-1]:.0f} s, {n} steps)")
    print(f"{'segment':22s} {'dur':>5s} {'pitch mean/p5/p95':>20s} {'roll mean/rms/max':>19s} {'wz cmd/meas':>12s}  hip-pitch resid L/R   knee resid L/R  ankle L/R")
    for a, b in segs:
        a2 = a + int(1.5 / 0.02)
        if a2 >= b: continue
        s = slice(a2, b + 1)
        res = {j: np.degrees(SCALE * np.clip(d["action_" + j][s], -1, 1)).mean() for j in J}
        lc = lambda j: res["left_" + j]; rc = lambda j: -res["right_" + j]   # left convention
        print(f"{label(cmd[a]):22s} {t[b]-t[a2]:5.1f} {pitch[s].mean():+6.1f} {np.percentile(pitch[s],5):+6.1f} {np.percentile(pitch[s],95):+6.1f}"
              f"   {roll[s].mean():+5.1f} {roll[s].std():5.1f} {np.abs(roll[s]).max():5.1f}   {cmd[a,2]:+.2f}/{wz[s].mean():+.2f}"
              f"   {lc('hip_pitch'):+5.1f}/{rc('hip_pitch'):+5.1f}    {lc('knee'):+5.1f}/{rc('knee'):+5.1f}   {lc('ankle'):+5.1f}/{rc('ankle'):+5.1f}")
    tgt = np.stack([d["target_deg_" + j] for j in J], 1); act = np.stack([d["actual_deg_" + j] for j in J], 1)
    step = np.abs(np.diff(tgt, axis=0)).max(1)
    print(f"target step per control step: p50 {np.median(step):.1f}  p99 {np.percentile(step,99):.1f}  max {step.max():.1f} deg;  steps > 10 deg: {(step>10).sum()} (capped)")
    err = act - tgt
    print("mean |actual - target| (deg): " + "  ".join(f"{j.replace('_hip','').replace('left','L').replace('right','R')}={np.abs(err[:,k]).mean():.1f}" for k, j in enumerate(J)))
    print("IMU slow drift check, zero-command segments: pitch range over 1 s windows")
