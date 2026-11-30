"""Sim counterpart of hw_walk_analysis.py: per fixed command, body pitch (+ = backward) / roll and yaw rate,
same definitions as the hardware CSV analysis (asin of projected gravity y / x in base axes)."""
import argparse, sys, os
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--library", required=True)
parser.add_argument("--start-phase", type=float, default=0.0); parser.add_argument("--friction", type=float, default=0.3)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch, math
from isaaclab_tasks.utils.hydra import hydra_task_config
import droidplayground.tasks  # noqa
GROUPS = {"zero": (0, 0, 0), "vx+0.17": (0.175, 0, 0), "vx+0.07": (0.07, 0, 0), "vx-0.12": (-0.12, 0, 0), "vx-0.17": (-0.175, 0, 0),
          "wz+0.30": (0, 0, 0.3), "wz-0.30": (0, 0, -0.3), "vy+0.08": (0, 0.08, 0), "vy-0.08": (0, -0.08, 0)}
PER = 8
@hydra_task_config(__import__("os").environ.get("TASK", "DroidPlayground-QMini-Walk"), "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = PER * len(GROUPS); env_cfg.gait_library_path = args.library
    env_cfg.seed = int(__import__("os").environ.get("SEED", "7"))   # fixed seed: repeatable comparisons
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_randomization_range = (args.friction, args.friction); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0); env_cfg.friction_shape_spread = 0.0 if hasattr(env_cfg, 'friction_shape_spread') else None
    env_cfg.episode_length_s = 16.0
    env = gym.make(__import__("os").environ.get("TASK", "DroidPlayground-QMini-Walk"), cfg=env_cfg); u = env.unwrapped; r = u.robot
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    tgt = torch.tensor([g for g in GROUPS.values() for _ in range(PER)], device=u.device, dtype=torch.float32)
    obs, _ = env.reset()
    if args.start_phase:
        u.motion_time[:] = args.start_phase; obs = {"policy": u._get_observations()["policy"]}
    feet = [r.body_names.index(u.cfg.left_foot_body_name), r.body_names.index(u.cfg.right_foot_body_name)]
    FZ = []; RC = []
    P, R, W = [], [], []; fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    with torch.inference_mode():
        for k in range(int(14.0 / u.step_dt)):
            u._cmd_target[:] = tgt; u._cmd_steps_left[:] = 10_000
            obs, _, term, _, _ = env.step(pol(obs["policy"]).clamp(-3, 3)); fell |= term
            if k * u.step_dt >= 4.0:
                g = r.data.projected_gravity_b
                P.append(torch.rad2deg(torch.asin(g[:, 1].clamp(-1, 1))).cpu()); R.append(torch.rad2deg(torch.asin(g[:, 0].clamp(-1, 1))).cpu())
                W.append(r.data.root_ang_vel_b[:, 2].cpu())
                FZ.append(r.data.body_pos_w[:, feet, 2].cpu())
                RC.append(u._rate_clamped.float().mean(1).cpu() if hasattr(u, "_rate_clamped") else torch.zeros(u.num_envs))
    P, R, W = torch.stack(P), torch.stack(R), torch.stack(W)
    RC = torch.stack(RC)
    FZ = torch.stack(FZ)                                  # (T, envs, 2): foot body origin height
    lift = (FZ - FZ.min(dim=0).values) * 100.0             # cm above that foot's lowest point in the window
    print(f"[SIM] friction {args.friction}, start phase {args.start_phase}; stats over 4-14 s, all envs of a group pooled")
    print(f"[SIM] {'segment':10s} {'pitch mean/p5/p95':>20s} {'roll mean/rms/max':>19s} {'wz cmd/meas':>12s}  falls")
    for gi, (g, c) in enumerate(GROUPS.items()):
        sl = slice(gi * PER, (gi + 1) * PER); ok = ~fell[sl].cpu()
        p = P[:, sl][:, ok].flatten(); ro = R[:, sl][:, ok].flatten(); w = W[:, sl][:, ok].flatten()
        q = lambda x, v: float(torch.quantile(x, v))
        print(f"[SIM] {g:10s} {float(p.mean()):+6.1f} {q(p,0.05):+6.1f} {q(p,0.95):+6.1f}   {float(ro.mean()):+5.1f} {float(ro.std()):5.1f} {float(ro.abs().max()):5.1f}"
              f"   {c[2]:+.2f}/{float(w.mean()):+.2f}   {int(fell[sl].sum())}/{PER}"
              f"   rate-clamped {100 * float(RC[:, sl][:, ok].mean()):.1f}%   foot lift p95 L/R {float(torch.quantile(lift[:, sl, 0][:, ok].flatten(), 0.95)):.1f}/{float(torch.quantile(lift[:, sl, 1][:, ok].flatten(), 0.95)):.1f} cm", flush=True)
    sys.stdout.flush(); os._exit(0)
run()
