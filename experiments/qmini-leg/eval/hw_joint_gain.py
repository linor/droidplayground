"""Hardware, zero-command rows: per joint the std of the commanded target and of the measured angle, and
the response gain = slope of actual(i+1) on target(i) (both mean-removed). usage: hw_joint_gain.py CSV..."""
import csv, sys, numpy as np
J = ["left_hip_yaw","right_hip_yaw","left_hip_roll","right_hip_roll","left_hip_pitch","right_hip_pitch","left_knee","right_knee","left_ankle","right_ankle"]
for f in sys.argv[1:]:
    r = list(csv.DictReader(open(f)))
    z = np.array([max(abs(float(x['obs_command_' + a])) for a in ('vx', 'vy', 'wz')) < 0.02 for x in r])
    m = z[:-1] & z[1:]
    out = []
    for j in J:
        a = np.array([float(x['actual_deg_' + j]) for x in r]); t = np.array([float(x['target_deg_' + j]) for x in r])
        tt = t[:-1][m] - t[:-1][m].mean(); aa = a[1:][m] - a[1:][m].mean()
        out.append(f"{j.replace('hip_','')}: tgt {tt.std():4.1f} act {aa.std():4.1f} gain {np.dot(tt, aa) / np.dot(tt, tt):.2f}")
    print(f"[HW ] {f[13:28]}  " + " | ".join(out))
