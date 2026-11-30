"""Left/right foot lift under TRAINING conditions (task randomization + command sampling), deterministic
policy (or --noise for the training-video look). Per env: p95 height of each foot body above its own
minimum over the window. Also: correlation of the L-R difference with the env's sampled hip-roll /
hip-pitch / knee zero offsets (calibration randomization), and with zero command only."""
import argparse, sys, os
parser = argparse.ArgumentParser(); parser.add_argument("--policy", required=True); parser.add_argument("--task", required=True)
parser.add_argument("--seconds", type=float, default=30.0); parser.add_argument("--envs", type=int, default=256)
parser.add_argument("--zero-cmd", action="store_true"); parser.add_argument("--noise", type=float, default=0.0)
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args, hydra = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra
app = AppLauncher(args).app
import gymnasium as gym, torch
from isaaclab_tasks.utils.hydra import hydra_task_config
import droidplayground.tasks  # noqa
@hydra_task_config(args.task, "rsl_rl_cfg_entry_point")
def run(env_cfg, agent_cfg):
    env_cfg.scene.num_envs = args.envs; env_cfg.seed = 11; env_cfg.episode_length_s = args.seconds + 5
    if args.zero_cmd: env_cfg.command_zero_prob = 1.0
    env = gym.make(args.task, cfg=env_cfg); u = env.unwrapped; r = u.robot
    pol = torch.jit.load(args.policy, map_location=u.device).eval()
    feet = [r.body_names.index(u.cfg.left_foot_body_name), r.body_names.index(u.cfg.right_foot_body_name)]
    names = [n.removeprefix("Revolute_") for n in r.joint_names[:u.num_joints]]
    obs, _ = env.reset(); off = u._joint_zero_offset_rad[:, :u.num_joints].clone()
    from isaaclab.utils.math import quat_apply
    def hz(bi, off):
        return (r.data.body_pos_w[:, bi, :] + quat_apply(r.data.body_quat_w[:, bi, :], off))[:, 2]
    off_lh, off_lt = u._left_heel_local_offset, u._left_toe_local_offset
    off_rh, off_rt = u._right_heel_local_offset, u._right_toe_local_offset
    HT = []
    mat = u.robot.root_physx_view.get_material_properties()[:, :, 0].clone()     # (envs, shapes) static friction
    Z = []; fell = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
    with torch.inference_mode():
        for k in range(int(args.seconds / u.step_dt)):
            a = pol(obs["policy"])
            if args.noise: a = a + args.noise * torch.randn_like(a)
            obs, _, term, trunc, _ = env.step(a.clamp(-3, 3)); fell |= term | trunc
            if k * u.step_dt >= 3.0:
                Z.append(r.data.body_pos_w[:, feet, 2].clone())
                HT.append(torch.stack((hz(feet[0], off_lh), hz(feet[0], off_lt), hz(feet[1], off_rh), hz(feet[1], off_rt)), 1))
    Z = torch.stack(Z); ok = ~fell
    lift = (torch.quantile(Z, 0.95, dim=0) - Z.min(dim=0).values) * 100      # (envs, 2) cm
    L, R = lift[ok, 0], lift[ok, 1]; d = (L - R)
    print(f"[LIFT] {args.task} {'zero cmd' if args.zero_cmd else 'random cmds'} noise {args.noise}: {int(ok.sum())} envs without fall/reset", flush=True)
    print(f"[LIFT]   mean L {float(L.mean()):.1f} cm  R {float(R.mean()):.1f} cm   L/R ratio median {float((L / R).median()):.2f}   envs with L < 0.6 R: {100 * float((L < 0.6 * R).float().mean()):.0f}%   R < 0.6 L: {100 * float((R < 0.6 * L).float().mean()):.0f}%", flush=True)
    HT = torch.stack(HT)                                                          # (T, envs, 4)
    base = HT.min(dim=0).values
    hl = torch.minimum(HT[..., 0] - base[:, 0], HT[..., 1] - base[:, 1]); hr = torch.minimum(HT[..., 2] - base[:, 2], HT[..., 3] - base[:, 3])
    WL = torch.quantile(hl, 0.95, dim=0)[ok] * 100; WR = torch.quantile(hr, 0.95, dim=0)[ok] * 100; dw = WL - WR
    print(f"[LIFT]   whole-foot lift (min heel/toe) mean L {float(WL.mean()):.1f} R {float(WR.mean()):.1f} cm; envs with L < 0.6 R: {100 * float((WL < 0.6 * WR).float().mean()):.0f}%   R < 0.6 L: {100 * float((WR < 0.6 * WL).float().mean()):.0f}%", flush=True)
    m = mat[ok.cpu()].to(dw.device) if mat.device != dw.device else mat[ok]
    cs = [(float(torch.corrcoef(torch.stack([m[:, j], dw]))[0, 1]), j) for j in range(m.shape[1]) if m[:, j].std() > 0]
    cs.sort(key=lambda x: -abs(x[0]))
    print("[LIFT]   corr(whole-foot L-R, friction of shape j), top: " + "  ".join(f"shape {j}: {c:+.2f}" for c, j in cs[:4]), flush=True)
    d = dw
    HT = torch.stack(HT)                                                          # (T, envs, 4)
    base = HT.min(dim=0).values
    hl = torch.minimum(HT[..., 0] - base[:, 0], HT[..., 1] - base[:, 1]); hr = torch.minimum(HT[..., 2] - base[:, 2], HT[..., 3] - base[:, 3])
    WL = torch.quantile(hl, 0.95, dim=0)[ok] * 100; WR = torch.quantile(hr, 0.95, dim=0)[ok] * 100; dw = WL - WR
    print(f"[LIFT]   whole-foot lift (min heel/toe) mean L {float(WL.mean()):.1f} R {float(WR.mean()):.1f} cm; envs with L < 0.6 R: {100 * float((WL < 0.6 * WR).float().mean()):.0f}%   R < 0.6 L: {100 * float((WR < 0.6 * WL).float().mean()):.0f}%", flush=True)
    P95 = torch.quantile(HT - base.unsqueeze(0), 0.95, dim=0)[ok] * 100
    print("[LIFT]   per point p95 lift (cm): " + "  ".join(f"{n} {float(P95[:, i].mean()):.1f}" for i, n in enumerate(("L heel", "L toe", "R heel", "R toe"))), flush=True)
    m = mat.to(dw.device)[ok]
    cs = [(float(torch.corrcoef(torch.stack([m[:, j], dw]))[0, 1]), j) for j in range(m.shape[1]) if m[:, j].std() > 0]
    cs.sort(key=lambda x: -abs(x[0]))
    print("[LIFT]   corr(whole-foot L-R, friction of shape j), top: " + "  ".join(f"shape {j}: {c:+.2f}" for c, j in cs[:4]), flush=True)
    d = dw
    od = torch.rad2deg(off[ok])
    for j in ("left_roll", "right_roll", "left_pitch", "right_pitch", "left_knee", "right_knee", "left_yaw", "right_yaw", "left_ankle", "right_ankle"):
        x = od[:, names.index(j)]
        c = float(torch.corrcoef(torch.stack([x, d]))[0, 1]) if x.std() > 0 else 0.0
        print(f"[LIFT]   corr(L-R lift, zero offset {j:11s}) = {c:+.2f}", flush=True)
    sys.stdout.flush(); os._exit(0)
run()
