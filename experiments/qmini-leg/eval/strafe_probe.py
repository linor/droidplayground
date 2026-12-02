"""Strafe probe: for vy = +-0.04 (and +-0.08), how much of the reference's STRAFE component
(ref(cmd) - ref(0) at the same phase) does the policy's residual cancel, per joint?
cancel = -<residual, dref> / <dref, dref> over the last 6 s (1 = fully cancelled, 0 = untouched)."""
import argparse, sys, os
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--library", required=True)
parser.add_argument("--start-phase", type=float, default=0.0)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch, math
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.utils.math import euler_xyz_from_quat
import droidplayground.tasks  # noqa
GROUPS = {"left4": (0, 0.04, 0), "right4": (0, -0.04, 0), "left8": (0, 0.08, 0), "right8": (0, -0.08, 0)}
PER = 12
@hydra_task_config("DroidPlayground-QMini-Walk", "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = PER * len(GROUPS); env_cfg.gait_library_path = args.library
    env_cfg.seed = int(__import__("os").environ.get("SEED", "7"))   # fixed seed: repeatable comparisons
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_randomization_range = (0.3, 0.3); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0)
    env_cfg.episode_length_s = 14.0
    env = gym.make("DroidPlayground-QMini-Walk", cfg=env_cfg); u = env.unwrapped; r = u.robot
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    tgt = torch.tensor([g for g in GROUPS.values() for _ in range(PER)], device=u.device, dtype=torch.float32)
    obs, _ = env.reset()
    if args.start_phase:
        u.motion_time[:] = args.start_phase; obs = {"policy": u._get_observations()["policy"]}
    nj = u.num_joints; names = [n.removeprefix("Revolute_") for n in r.joint_names[:nj]]
    num = torch.zeros(u.num_envs, nj, device=u.device); den = torch.zeros_like(num)
    vel = torch.zeros(u.num_envs, device=u.device); cnt = 0; fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    zero = torch.zeros_like(tgt)
    lim = r.data.joint_pos_limits[0, :nj].cpu()
    print("[PROBE] sim joint limits (deg): " + "  ".join(f"{n}={float(torch.rad2deg(lim[j,0])):+.1f}..{float(torch.rad2deg(lim[j,1])):+.1f}" for j, n in enumerate(names)), flush=True)
    lo = r.data.joint_pos_limits[:, :nj, 0] + u._target_limit_margin_rad; hi = r.data.joint_pos_limits[:, :nj, 1] - u._target_limit_margin_rad
    def tl_pen(t):
        over = (torch.clamp(t - hi, min=0) + torch.clamp(lo - t, min=0)).clamp(max=math.radians(u.cfg.target_limit_penalty_max_overshoot_deg))
        return u.cfg.target_limit_penalty_weight * (over ** 2 + u.cfg.target_limit_penalty_linear_coef * over).sum(1)
    pen_ref = torch.zeros(u.num_envs, device=u.device); pen_act = torch.zeros_like(pen_ref); pen_zero = torch.zeros_like(pen_ref)
    with torch.inference_mode():
        for k in range(int(12.0 / u.step_dt)):
            u._cmd_target[:] = tgt; u._cmd_steps_left[:] = 10_000
            a = pol(obs["policy"]).clamp(-3, 3)
            res = u.cfg.action_scale * a.clamp(-1, 1)
            obs, rew, term, trunc, _ = env.step(a); fell |= term
            if k * u.step_dt >= 6.0:
                dref = u._gait_lib.joint_ref(u._cmd, u.motion_time) - u._gait_lib.joint_ref(zero, u.motion_time)
                num += -res * dref; den += dref * dref
                ref_c = u._gait_lib.joint_ref(u._cmd, u.motion_time)
                pen_ref += tl_pen(ref_c); pen_zero += tl_pen(u._gait_lib.joint_ref(zero, u.motion_time)); pen_act += tl_pen(ref_c + res)
                _, _, yaw = euler_xyz_from_quat(r.data.root_quat_w); c, s = torch.cos(yaw), torch.sin(yaw)
                vw = r.data.root_lin_vel_w[:, :2]; vel += c * vw[:, 0] + s * vw[:, 1]; cnt += 1
    for gi, (g, cmd) in enumerate(GROUPS.items()):
        sl = slice(gi * PER, (gi + 1) * PER); ok = ~fell[sl]
        canc = num[sl][ok].sum(0) / den[sl][ok].sum(0).clamp_min(1e-9)
        amp = torch.rad2deg((den[sl][ok].mean(0) / cnt).sqrt())
        print(f"[PROBE]    target_limit penalty/step: pure reference {float(pen_ref[sl].mean()) / cnt:.3f}  zero-cmd reference {float(pen_zero[sl].mean()) / cnt:.3f}  policy targets {float(pen_act[sl].mean()) / cnt:.3f}", flush=True)
        print(f"[PROBE] {g:7s} vy cmd {cmd[1]:+.3f} achieved {float(vel[sl][ok].mean()) / cnt:+.3f}  falls {int(fell[sl].sum())}/{PER}")
        print("[PROBE]    strafe-part rms (deg) / cancel: " + "  ".join(f"{n}={float(amp[j]):.1f}/{float(canc[j]):+.2f}" for j, n in enumerate(names) if float(amp[j]) > 0.3))
    sys.stdout.flush(); os._exit(0)
run()
