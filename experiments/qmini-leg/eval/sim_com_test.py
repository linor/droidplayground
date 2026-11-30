"""Lateral CoM shift test: groups of envs with the base_link centre of mass moved sideways (robot +X =
left) by --shifts cm, one fixed command, no calibration offsets, fixed friction. Per group: mean body
roll, whole-foot lift (lowest heel/toe point, p95 above its own minimum) L / R, share of envs where one
foot lifts < 60 % of the other, falls."""
import argparse, sys, os
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--task", required=True)
parser.add_argument("--cmd", default="0,0,0"); parser.add_argument("--friction", type=float, default=0.3)
parser.add_argument("--shifts", default="-3,-2,-1,0,1,2,3"); parser.add_argument("--per", type=int, default=16)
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
    shifts = [float(s) for s in args.shifts.split(",")]
    env_cfg.scene.num_envs = args.per * len(shifts); env_cfg.episode_length_s = 20.0
    env_cfg.seed = int(__import__("os").environ.get("SEED", "7"))   # fixed seed: repeatable comparisons
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_randomization_range = (args.friction, args.friction); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0); env_cfg.friction_shape_spread = 0.0
    env = gym.make(args.task, cfg=env_cfg); u = env.unwrapped; r = u.robot
    view = r.root_physx_view
    base = r.body_names.index("base_link") if "base_link" in r.body_names else 0
    m = view.get_masses(); print(f"[COM] base body {r.body_names[base]} mass {float(m[0, base]):.3f} kg, total {float(m[0].sum()):.3f} kg", flush=True)
    coms = view.get_coms().clone()
    sh = torch.tensor([s for s in shifts for _ in range(args.per)]) / 100.0
    coms[:, base, 0] += sh
    view.set_coms(coms, torch.arange(u.num_envs))
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    tgt = torch.tensor([float(v) for v in args.cmd.split(",")], device=u.device).expand(u.num_envs, 3)
    feet = [r.body_names.index(u.cfg.left_foot_body_name), r.body_names.index(u.cfg.right_foot_body_name)]
    def low(bi, a, b):
        p, q = r.data.body_pos_w[:, bi, :], r.data.body_quat_w[:, bi, :]
        return torch.minimum((p + quat_apply(q, a))[:, 2], (p + quat_apply(q, b))[:, 2])
    obs, _ = env.reset(); Z = []; RL = []; fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    with torch.inference_mode():
        for k in range(int(16.0 / u.step_dt)):
            u._cmd_target[:] = tgt; u._cmd_steps_left[:] = 10_000
            obs, _, term, trunc, _ = env.step(pol(obs["policy"]).clamp(-3, 3)); fell |= term
            if k * u.step_dt >= 4.0:
                Z.append(torch.stack((low(feet[0], u._left_heel_local_offset, u._left_toe_local_offset), low(feet[1], u._right_heel_local_offset, u._right_toe_local_offset)), 1).cpu())
                RL.append(torch.rad2deg(torch.asin(r.data.projected_gravity_b[:, 0].clamp(-1, 1))).cpu())
    Z = torch.stack(Z); lift = (torch.quantile(Z, 0.95, dim=0) - Z.min(0).values) * 100; roll = torch.stack(RL).mean(0); fell = fell.cpu()
    print(f"[COM] {args.task} cmd {args.cmd} friction {args.friction} (+ shift = CoM to the LEFT, + roll = leaning left)")
    for i, s in enumerate(shifts):
        g = slice(i * args.per, (i + 1) * args.per); ok = ~fell[g]
        L, R = lift[g, 0][ok], lift[g, 1][ok]
        print(f"[COM]  shift {s:+.1f} cm: roll mean {roll[g][ok].mean():+5.2f}  lift L {L.mean():4.1f} R {R.mean():4.1f}  L<0.6R {float((L < 0.6 * R).float().mean()):.0%}  R<0.6L {float((R < 0.6 * L).float().mean()):.0%}  falls {int(fell[g].sum())}/{args.per}")
    sys.stdout.flush(); os._exit(0)
run()
