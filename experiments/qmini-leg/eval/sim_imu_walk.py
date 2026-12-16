"""Walking in sim with the robot IMU's complementary filter modelled (cfg.imu_filter_accel_weight):
per command, the body's true roll/pitch vs the filtered reading the policy sees, the accelerometer-only
tilt and the lateral/forward specific force -- the numbers hw_imu_walk() in this file's docstring
compares with a robot control_loop log (raw accelerometer columns).

    TASK=DroidPlayground-QMini-Walk-Stage23 isaaclab.sh -p eval/sim_imu_walk.py --headless \\
        --policy deploy_bundle_.../policy.pt [--filter 0.02] [--hw control_loop_X.csv]

--filter 0 runs with the true gravity in the observation (the policy as trained) but still reports
what the filter WOULD read. Friction 1.0, no joint zero offsets; IMU noise and gyro bias as the task.
"""
import argparse, sys, math, os, csv
import numpy as np
parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True)
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--filter", type=float, default=0.02)
parser.add_argument("--range-scale", type=float, default=0.5, help="the deploy's command range scale")
parser.add_argument("--hw", default=None, help="robot control_loop CSV to compare (raw IMU columns)")
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch
from isaaclab.utils.math import quat_apply_inverse
from isaaclab_tasks.utils.hydra import hydra_task_config
import droidplayground.tasks  # noqa
GROUPS = {"zero": (0, 0, 0), "fwd": (0.35, 0, 0), "back": (-0.35, 0, 0), "turnL": (0, 0, 0.6), "turnR": (0, 0, -0.6),
          "left": (0, 0.16, 0), "right": (0, -0.16, 0)}
PER = 4
TASK = os.environ.get("TASK", "DroidPlayground-QMini-Walk-Stage23")


def hw_stats(path):
    """Per command kind on the robot: filtered roll rms, accelerometer-only roll rms, lateral and
    forward specific force rms (base frame, the config's remap; mount correction ignored)."""
    rows = list(csv.DictReader(open(path)))
    g = lambda k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
    acc = np.stack([g(f"imu_accel_chip_{a}") for a in "xyz"], 1)
    a_b = np.stack([-acc[:, 1], acc[:, 0], acc[:, 2]], 1)              # base X = -chip Y, Y = chip X
    obs_roll = np.degrees(np.arcsin(np.clip(g("obs_imu_gravity_x"), -1, 1)))
    acc_roll = np.degrees(np.arcsin(np.clip(-a_b[:, 0] / np.linalg.norm(a_b, axis=1), -1, 1)))
    cmd = np.stack([g("obs_command_vx"), g("obs_command_vy"), g("obs_command_wz")], 1)
    kind = np.array([k for k in map(_kind, cmd)])
    out = {}
    for k in dict.fromkeys(kind):
        m = (kind == k) & np.isfinite(acc_roll)
        if m.sum() < 150:
            continue
        out[k] = (np.std(obs_roll[m]), np.std(acc_roll[m]), np.std(a_b[m, 0]), np.std(a_b[m, 1]), m.sum())
    return out


def _kind(c):
    vx, vy, wz = c
    if max(abs(vx), abs(vy), abs(wz)) < 0.02: return "zero"
    if abs(wz) > 0.1: return "turnL" if wz > 0 else "turnR"
    if abs(vx) >= abs(vy): return "fwd" if vx > 0 else "back"
    return "left" if vy > 0 else "right"


@hydra_task_config(TASK, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = PER * len(GROUPS)
    env_cfg.seed = 7
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_randomization_range = (1.0, 1.0); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0)
    env_cfg.episode_length_s = args.seconds + 2.0
    env_cfg.imu_filter_accel_weight = 0.02 if args.filter <= 0 else args.filter
    env = gym.make(TASK, cfg=env_cfg); u = env.unwrapped; r = u.robot
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    tgt = torch.tensor([gr for gr in GROUPS.values() for _ in range(PER)], device=u.device, dtype=torch.float32) * args.range_scale
    obs, _ = env.reset()
    n = int(args.seconds / u.step_dt); fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    rec = {k: [] for k in ("true_roll", "filt_roll", "acc_roll", "f_lat", "f_fwd")}
    with torch.inference_mode():
        for k in range(n):
            u._cmd_target[:] = tgt; u._cmd_steps_left[:] = 10_000
            o = obs["policy"].clone()
            if args.filter <= 0:                                        # the policy sees the true gravity
                o[:, 20:23] = r.data.projected_gravity_b
            obs, _, term, _, _ = env.step(pol(o).clamp(-3.0, 3.0))
            fell |= term
            if k * u.step_dt < 2.0:
                continue
            gt = r.data.projected_gravity_b
            acc_b = quat_apply_inverse(r.data.root_quat_w, r.data.body_lin_acc_w[:, u._base_body_idx])
            f_b = acc_b - 9.81 * gt                                      # what the accelerometer reads
            rec["true_roll"].append(torch.rad2deg(torch.asin(gt[:, 0].clamp(-1, 1))))
            rec["filt_roll"].append(torch.rad2deg(torch.asin(obs["policy"][:, 20].clamp(-1, 1))))
            rec["acc_roll"].append(torch.rad2deg(torch.asin((-f_b[:, 0] / f_b.norm(dim=-1)).clamp(-1, 1))))
            rec["f_lat"].append(f_b[:, 0]); rec["f_fwd"].append(f_b[:, 1])
    R = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}           # (T, N)
    hw = hw_stats(args.hw) if args.hw else {}
    print(f"\n[SIM-IMU] {TASK}  policy {args.policy}  filter in obs: {'on' if args.filter > 0 else 'off (true gravity)'}")
    print(f"{'cmd':7s} {'true roll':>9s} {'filt roll':>9s} {'acc-only':>9s} {'f_lat':>6s} {'f_fwd':>6s} {'falls':>5s}   |  robot: filt roll  acc-only  f_lat  f_fwd")
    for gi, name in enumerate(GROUPS):
        cols = slice(gi * PER, (gi + 1) * PER)
        ok = ~fell[cols].cpu().numpy()
        st = lambda key: float(np.mean([np.std(R[key][:, c]) for c in range(cols.start, cols.stop) if ok[c - cols.start]])) if ok.any() else float("nan")
        h = hw.get(name)
        hs = f"{h[0]:9.2f} {h[1]:9.2f} {h[2]:6.2f} {h[3]:6.2f}  ({h[4]} steps)" if h else "   -"
        print(f"{name:7s} {st('true_roll'):9.2f} {st('filt_roll'):9.2f} {st('acc_roll'):9.2f} {st('f_lat'):6.2f} {st('f_fwd'):6.2f} {int((~ok).sum()):5d}   |  {hs}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    run()
