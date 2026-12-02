"""Sim counterpart of hw_phase_profile.py: one fixed command, no calibration offsets, fixed friction,
deterministic policy; phase-binned (20) mean of each foot's height above the other (lowest heel/toe
point, cm), knee target/actual (deg, deploy sign convention) and body roll, 4-14 s."""
import argparse, sys, os, math
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--task", required=True)
parser.add_argument("--cmd", default="0,0,0"); parser.add_argument("--friction", type=float, default=0.3); parser.add_argument("--envs", type=int, default=32)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.utils.math import quat_apply
import droidplayground.tasks  # noqa
@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.envs; env_cfg.episode_length_s = 16.0
    env_cfg.seed = int(__import__("os").environ.get("SEED", "7"))   # fixed seed: repeatable comparisons
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_randomization_range = (args.friction, args.friction); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0); env_cfg.friction_shape_spread = 0.0
    env = gym.make(args.task, cfg=env_cfg); u = env.unwrapped; r = u.robot
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    tgt = torch.tensor([float(v) for v in args.cmd.split(",")], device=u.device).expand(u.num_envs, 3)
    feet = [r.body_names.index(u.cfg.left_foot_body_name), r.body_names.index(u.cfg.right_foot_body_name)]
    names = list(r.joint_names); lk = [i for i, n in enumerate(names) if "left_knee" in n][0]; rk = [i for i, n in enumerate(names) if "right_knee" in n][0]
    def low(bi, a, b):
        p, q = r.data.body_pos_w[:, bi, :], r.data.body_quat_w[:, bi, :]
        return torch.minimum((p + quat_apply(q, a))[:, 2], (p + quat_apply(q, b))[:, 2])
    obs, _ = env.reset(); rec = []
    with torch.inference_mode():
        for k in range(int(14.0 / u.step_dt)):
            u._cmd_target[:] = tgt; u._cmd_steps_left[:] = 10_000
            obs, _, term, _, _ = env.step(pol(obs["policy"]).clamp(-3, 3))
            if k * u.step_dt >= 4.0:
                ph = torch.remainder(u.motion_time / u.motion.length, 1.0)
                hl = low(feet[0], u._left_heel_local_offset, u._left_toe_local_offset); hr = low(feet[1], u._right_heel_local_offset, u._right_toe_local_offset)
                tq = u._rate_last_targets; q = r.data.joint_pos
                roll = torch.rad2deg(torch.asin(r.data.projected_gravity_b[:, 0].clamp(-1, 1)))
                rec.append(torch.stack((ph, 100 * (hl - hr), torch.rad2deg(tq[:, lk]), torch.rad2deg(q[:, lk]), torch.rad2deg(tq[:, rk]), torch.rad2deg(q[:, rk]), roll), 1).cpu())
    d = torch.cat(rec); b = torch.clamp((d[:, 0] * 20).long(), max=19)
    print(f"[PROF] {args.task} cmd {args.cmd} friction {args.friction}")
    print("[PROF] phase  L-above-R   Lknee tgt/act   Rknee tgt/act   roll")
    for k in range(20):
        m = b == k; x = d[m].mean(0)
        print(f"[PROF]  {k/20:.2f}    {x[1]:+5.1f}     {x[2]:+6.1f}/{x[3]:+6.1f}  {x[4]:+6.1f}/{x[5]:+6.1f}  {x[6]:+5.1f}")
    import numpy as np
    R = torch.stack([x[:, 6] for x in rec]).numpy()          # (T, envs) roll
    fg = 1.0 / float(u.motion.length) if not torch.is_tensor(u.motion.length) else 1.0 / float(u.motion.length.flatten()[0])
    fr = np.fft.rfftfreq(R.shape[0], u.step_dt); P = []
    for e in range(R.shape[1]):
        x = R[:, e] - R[:, e].mean(); P.append(np.abs(np.fft.rfft(x * np.hanning(len(x)))))
    F = np.mean(P, 0); band = lambda f0: F[(fr > f0 * 0.85) & (fr < f0 * 1.15)].max()
    m = (fr > 0.3) & (fr < 3); top = np.argsort(F[m])[::-1][:3]
    print(f"[PROF] roll spectrum (mean over envs, {R.shape[0]*u.step_dt:.0f} s): gait {fg:.2f} Hz, power 1x {band(fg):.1f} 2x {band(2*fg):.1f} 3x {band(3*fg):.1f}; top", ", ".join(f"{fr[m][i]:.2f}Hz" for i in top))
    sys.stdout.flush(); os._exit(0)
run()
