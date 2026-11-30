"""Soft stop in sim, like robot_deploy.py: the policy steps in place at zero command; when
motion_time crosses the group's stop phase the policy is switched off and the joint targets ramp
linearly from the last commanded target to the rest pose (library stance = default_joint_pos in
walking mode) over --ramp-s, then hold it for --hold-s. Reports per group the body pitch / roll
during ramp + hold and falls."""
import argparse, sys, os
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--task", required=True)
parser.add_argument("--phases", default="0.364,0.864"); parser.add_argument("--friction", type=float, default=0.3)
parser.add_argument("--ramp-s", type=float, default=2.0); parser.add_argument("--hold-s", type=float, default=3.0)
parser.add_argument("--zero-offsets", type=float, default=0.0, help="+- deg random joint zero offsets (calibration error)")
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch, math
from isaaclab_tasks.utils.hydra import hydra_task_config
import droidplayground.tasks  # noqa
PER = int(os.environ.get("PER", "24"))
@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    phases = [float(p) for p in args.phases.split(",")]
    env_cfg.scene.num_envs = PER * len(phases)
    env_cfg.seed = int(__import__("os").environ.get("SEED", "7"))   # fixed seed: repeatable comparisons
    env_cfg.joint_zero_offset_range_deg = {k: args.zero_offsets for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_randomization_range = (args.friction, args.friction); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0)
    env_cfg.friction_shape_spread = 0.0; env_cfg.episode_length_s = 30.0
    env_cfg.command_zero_prob = 1.0
    env = gym.make(args.task, cfg=env_cfg); u = env.unwrapped; r = u.robot; nj = u.num_joints
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    stop_ph = torch.tensor([p for p in phases for _ in range(PER)], device=u.device)
    stopped = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    ramp_k = torch.zeros(u.num_envs, device=u.device); start = torch.zeros(u.num_envs, nj, device=u.device)
    rest = r.data.default_joint_pos[:, :nj].clone()
    n_ramp = round(args.ramp_s / u.step_dt)
    orig = u._apply_action
    def patched():
        orig()
        if stopped.any():
            frac = (ramp_k / n_ramp).clamp(max=1.0).unsqueeze(1)
            tgt = u._rate_last_targets.clone()
            tgt[stopped] = (start + frac * (rest - start))[stopped] + u._joint_zero_offset_rad[stopped, :nj]
            r.set_joint_position_target(tgt, joint_ids=slice(0, nj))
    u._apply_action = patched
    obs, _ = env.reset(); fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    pmin = torch.full((u.num_envs,), 99.0, device=u.device); pmax = -pmin.clone(); rmax = torch.zeros(u.num_envs, device=u.device)
    prev_mt = u.motion_time.clone(); t_run = 6.0
    with torch.inference_mode():
        for k in range(int((t_run + 2.0 + args.ramp_s + args.hold_s) / u.step_dt)):
            u._cmd_target[:] = 0.0; u._cmd_steps_left[:] = 10_000
            if k * u.step_dt >= t_run:
                mt = u.motion_time
                crossed = (~stopped) & (((prev_mt < stop_ph) & (mt >= stop_ph)) | ((mt < prev_mt) & ((stop_ph > prev_mt) | (stop_ph <= mt))))
                if crossed.any():
                    start[crossed] = (u._rate_last_targets - u._joint_zero_offset_rad[:, :nj])[crossed]
                    stopped |= crossed
            prev_mt = u.motion_time.clone()
            obs, _, term, trunc, _ = env.step(pol(obs["policy"]).clamp(-3, 3))
            ramp_k += stopped.float()
            fell |= term & stopped
            g = r.data.projected_gravity_b
            p = torch.rad2deg(torch.asin(g[:, 1].clamp(-1, 1))); ro = torch.rad2deg(torch.asin(g[:, 0].clamp(-1, 1)))
            m = stopped & ~fell
            pmin = torch.where(m, torch.minimum(pmin, p), pmin); pmax = torch.where(m, torch.maximum(pmax, p), pmax)
            rmax = torch.where(m, torch.maximum(rmax, ro.abs()), rmax)
    print(f"[STOP] task {args.task} friction {args.friction} zero offsets +-{args.zero_offsets} deg, ramp {args.ramp_s} s + hold {args.hold_s} s (pitch + = back)", flush=True)
    for gi, ph in enumerate(phases):
        sl = slice(gi * PER, (gi + 1) * PER); ok = stopped[sl] & ~fell[sl]
        print(f"[STOP]   stop phase {ph:.3f}: stopped {int(stopped[sl].sum())}/{PER}  fell {int(fell[sl].sum())}  pitch min/max {float(pmin[sl][ok].min()) if ok.any() else float('nan'):+6.1f} / {float(pmax[sl][ok].max()) if ok.any() else float('nan'):+6.1f}  max |roll| {float(rmax[sl][ok].max()) if ok.any() else float('nan'):5.1f}", flush=True)
    sys.stdout.flush(); os._exit(0)
run()
