"""Fixed-command evaluation of a walking policy (TorchScript): per command group, achieved
velocity/yaw rate (mean over the last 6 s), falls, max joint command step per control step."""
import argparse, sys, math
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--seconds", type=float, default=12.0); parser.add_argument("--range-scale", type=float, default=1.0); parser.add_argument("--library", default=None); parser.add_argument("--start-phase", type=float, default=0.0)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.utils.math import euler_xyz_from_quat
import droidplayground.tasks  # noqa
GROUPS = {"zero": (0, 0, 0), "fwd": (0.175, 0, 0), "fwd_half": (0.09, 0, 0), "back": (-0.175, 0, 0), "left": (0, 0.08, 0),
          "right": (0, -0.08, 0), "turnL": (0, 0, 0.3), "turnR": (0, 0, -0.3), "fwd+turnL": (0.12, 0, 0.2)}
PER = 8


@hydra_task_config(__import__("os").environ.get("TASK", "DroidPlayground-QMini-Walk"), "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = PER * len(GROUPS)
    env_cfg.seed = int(__import__("os").environ.get("SEED", "7"))   # fixed seed: repeatable comparisons
    if args.library: env_cfg.gait_library_path = args.library
    env_cfg.joint_zero_offset_range_deg = {k: 0.0 for k in env_cfg.joint_zero_offset_range_deg}
    env_cfg.friction_randomization_range = (0.3, 0.3); env_cfg.dynamic_friction_ratio_range = (1.0, 1.0); env_cfg.friction_shape_spread = 0.0 if hasattr(env_cfg, 'friction_shape_spread') else None
    env_cfg.episode_length_s = args.seconds + 2.0
    env = gym.make(__import__("os").environ.get("TASK", "DroidPlayground-QMini-Walk"), cfg=env_cfg); u = env.unwrapped; r = u.robot
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    tgt = torch.tensor([g for g in GROUPS.values() for _ in range(PER)], device=u.device, dtype=torch.float32) * args.range_scale
    obs, _ = env.reset()
    if args.start_phase:
        u.motion_time[:] = args.start_phase
        obs = {"policy": u._get_observations()["policy"]}
    n = int(args.seconds / u.step_dt); fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    acc = torch.zeros(u.num_envs, 3, device=u.device); cnt = 0
    sat = torch.zeros(u.num_envs, device=u.device)
    signed_bias = torch.zeros(u.num_envs, u.num_joints, device=u.device)
    resid_bias = torch.zeros(u.num_envs, u.num_joints, device=u.device)
    from isaaclab.utils.math import quat_apply
    foot_pitch = {"left": [], "right": []}
    track_err = torch.zeros(u.num_envs, u.num_joints, device=u.device); knee_flip = torch.zeros(u.num_envs, device=u.device); maxstep = torch.zeros(u.num_envs, device=u.device); prev = None
    with torch.inference_mode():
        for k in range(n):
            u._cmd_target[:] = tgt; u._cmd_steps_left[:] = 10_000
            a_raw = pol(obs["policy"]); a = a_raw.clamp(-3.0, 3.0)
            res_now = u.cfg.action_scale * a.clamp(-1.0, 1.0)            # the residual the env adds to the reference        # = rsl_rl clip_actions in training
            sat += (a_raw.abs() > 3.0).float().mean(1); obs, rew, term, trunc, _ = env.step(a)
            fell |= term
            t = u._last_position_targets.clone()
            if prev is not None:
                maxstep = torch.maximum(maxstep, torch.rad2deg((t - prev).abs().max(1).values) * (~fell))
            prev = t
            if k * u.step_dt >= args.seconds - 6.0:
                _, _, yaw = euler_xyz_from_quat(r.data.root_quat_w); c, s = torch.cos(yaw), torch.sin(yaw)
                vw = r.data.root_lin_vel_w[:, :2]
                v_left = c * vw[:, 0] + s * vw[:, 1]; v_rear = -s * vw[:, 0] + c * vw[:, 1]
                acc += torch.stack((-v_rear, v_left, r.data.root_ang_vel_w[:, 2]), 1) * (~fell).unsqueeze(1); cnt += 1
                ref = u.motion.sample(u.motion_time)
                track_err += torch.rad2deg((r.data.joint_pos[:, :u.num_joints] - ref).abs())
                signed_bias += torch.rad2deg(r.data.joint_pos[:, :u.num_joints] - ref)
                resid_bias += torch.rad2deg(res_now)
                for side, bi, ho, to in (("left", u._left_foot_body_idx, u._left_heel_local_offset, u._left_toe_local_offset),
                                         ("right", u._right_foot_body_idx, u._right_heel_local_offset, u._right_toe_local_offset)):
                    p, q = r.data.body_pos_w[:, bi], r.data.body_quat_w[:, bi]
                    hz = (p + quat_apply(q, ho.expand(p.shape[0], 3) if ho.dim() == 1 else ho))[:, 2]
                    tz = (p + quat_apply(q, to.expand(p.shape[0], 3) if to.dim() == 1 else to))[:, 2]
                    lo = torch.minimum(hz, tz)
                    stance = lo < 0.01                                     # foot (one end) on the ground
                    foot_pitch[side].append(torch.where(stance & ~fell, (hz - tz) * 100, torch.full_like(hz, float('nan'))))
                kn = [i for i, nm in enumerate(r.joint_names[:u.num_joints]) if "knee" in nm]
                knee_flip += ((r.data.joint_pos[:, kn] * ref[:, kn]) < 0).any(1).float()
    m = acc / cnt
    print(f"\n[{args.policy.split('/')[-2]}] fixed commands, {PER} envs each, mean of the last 6 s (cmd ramps first):")
    for i, (name, g) in enumerate(GROUPS.items()):
        sl = slice(i * PER, (i + 1) * PER); ok = ~fell[sl]
        mm = m[sl][ok].mean(0) if ok.any() else torch.full((3,), float('nan'))
        g = tuple(v * args.range_scale for v in g)
        print(f"  {name:10s} cmd ({g[0]:+.3f}, {g[1]:+.3f}, {g[2]:+.2f})  achieved vx {float(mm[0]):+.3f} vy {float(mm[1]):+.3f} wz {float(mm[2]):+.2f}"
              f"   falls {int(fell[sl].sum())}/{PER}   max cmd step p50 {float(maxstep[sl].median()):.1f} deg")
    print(f"  fraction of action outputs beyond the +-3 clip: {float((sat / n).mean()):.2f}")
    te = track_err / cnt
    names = [nm.removeprefix("Revolute_") for nm in r.joint_names[:u.num_joints]]
    print("  mean |joint - reference| (deg, all non-fallen envs): " + "  ".join(f"{nm} {float(te[~fell, i].mean()):.1f}" for i, nm in enumerate(names)))
    rb = resid_bias / cnt
    print("  SIGNED mean residual (target - reference) (deg): " + "  ".join(f"{nm} {float(rb[~fell, i].mean()):+.1f}" for i, nm in enumerate(names)))
    sb = signed_bias / cnt
    print("  SIGNED mean (joint - reference) (deg): " + "  ".join(f"{nm} {float(sb[~fell, i].mean()):+.1f}" for i, nm in enumerate(names)))
    for side in ("left", "right"):
        fp = torch.stack(foot_pitch[side]); v = fp[~torch.isnan(fp)]
        print(f"  {side} foot on the ground: heel height minus toe height (cm) median {float(v.median()):+.2f}, p10..p90 {float(v.quantile(0.1)):+.2f}..{float(v.quantile(0.9)):+.2f}  (+ = on its toes)")
    print(f"  fraction of time a knee is bent the OPPOSITE way to the reference: {float((knee_flip / cnt)[~fell].mean()):.2f}")
    env.close()


run()
app.close()
